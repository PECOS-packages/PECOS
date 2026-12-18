// Copyright 2025 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License.You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

use crate::Engine;
use crate::byte_message::ByteMessage;
use crate::engine_system::{ClassicalControlEngine, ClassicalEngine, EngineSystem};
use crate::quantum_system::QuantumSystem;
use crate::shot_results::Shot;
use dyn_clone;
use log::debug;
use pecos_core::errors::PecosError;
use pecos_core::rng::rng_manageable::derive_seed;

/// Coordinates between classical control and quantum simulation components
///
/// Serves as the central coordination point in the quantum simulation pipeline,
/// managing communication between classical program flow and quantum execution.
///
/// # Noise Application Flow
///
/// ```text
/// HybridEngine
///   +- ClassicalEngine (program control)
///   +- QuantumSystem (quantum execution)
///       +- NoiseModel (transforms operations)
///       +- QuantumEngine (executes operations)
/// ```
///
/// When a classical engine generates quantum commands, they flow through the
/// `QuantumSystem` where noise is applied before execution, producing realistic
/// results that reflect the effects of quantum noise.
///
/// # Role in Monte Carlo Simulations
///
/// In the `MonteCarloEngine`, this engine is:
/// - Cloned for each worker thread
/// - Reseeded for each global shot index, independently of the worker count
/// - Reset after reseeding to ensure clean state
///
/// # Example
///
/// ```rust
/// use pecos_engines::hybrid::builder::HybridEngineBuilder;
/// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
/// use pecos_engines::quantum::StateVecEngine;
///
/// # fn main() -> Result<(), pecos_core::errors::PecosError> {
/// // Create sample engines
/// let classical_engine = Box::new(ExternalClassicalEngine::new());
/// let quantum_engine = Box::new(StateVecEngine::new(2));
///
/// let mut engine = HybridEngineBuilder::new()
///     .with_classical_engine(classical_engine)
///     .with_quantum_engine(quantum_engine)
///     .with_depolarizing_noise(0.01)?
///     .build();
///
/// // This would run a single shot but we won't actually run it in the doctest
/// # let _result = engine.run_shot()?;
/// # Ok(())
/// # }
/// ```
pub struct HybridEngine {
    /// The classical engine component responsible for program flow and measurement processing
    pub classical_engine: Box<dyn ClassicalControlEngine>,
    /// The quantum system component responsible for executing quantum operations
    pub quantum_system: QuantumSystem,
}

impl HybridEngine {
    /// Set a specific seed for all components of the `HybridEngine`
    ///
    /// This method sets different but deterministic seeds for each component:
    /// - Classical engine (if it implements a seed setting method)
    /// - Quantum system (which further sets seeds for both the quantum engine and noise model)
    ///
    /// # Arguments
    /// * `seed` - Base seed value for random number generators
    pub fn set_seed(&mut self, seed: u64) {
        // Derive seeds for each component
        let classical_seed = derive_seed(seed, "classical_engine");
        let quantum_seed = derive_seed(seed, "quantum_system");

        // Set seed for quantum system (this sets seeds for both quantum engine and noise model)
        self.quantum_system.set_seed(quantum_seed);

        // Set seed for classical engine
        self.classical_engine.set_seed(classical_seed);
    }

    /// Resets the state of the hybrid engine, including classical, quantum, and noise model components.
    ///
    /// This function ensures all components are returned to their initial states,
    /// allowing for reuse in subsequent operations.
    ///
    /// # Errors
    /// Returns a `PecosError` if:
    /// - Resetting the classical engine fails.
    /// - Resetting the engine fails.
    pub fn reset(&mut self) -> Result<(), PecosError> {
        debug!("HybridEngine::reset() being called!");
        self.quantum_system.block_host();
        ClassicalEngine::reset(&mut *self.classical_engine)?;
        self.quantum_system.reset()?;
        self.quantum_system.finish_host_reset();
        Ok(())
    }

    /// Executes a single quantum circuit shot and returns the result.
    ///
    /// # Errors
    /// This function returns a `PecosError` if:
    /// - Resetting the quantum or classical engine fails.
    /// - Generating commands through the classical engine fails.
    /// - Processing commands through the quantum engine fails.
    /// - Handling measurements through the classical engine fails.
    pub fn run_shot(&mut self) -> Result<Shot, PecosError> {
        if !self.quantum_system.uses_runtime_frames() {
            return self.run_shot_inner();
        }
        let context = crate::runtime_frame::ShotContext {
            run: crate::runtime_frame::next_run().inspect_err(|_| {
                self.quantum_system.block_host();
            })?,
            worker: 0,
            shot: 0,
        };
        self.run_shot_with_context(context)
    }

    /// Execute one shot with scheduler-provided identity. Reset before reuse.
    ///
    /// # Errors
    /// Propagates admission/execution errors; failures block reuse until reset.
    pub fn run_shot_with_context(
        &mut self,
        context: crate::runtime_frame::ShotContext,
    ) -> Result<Shot, PecosError> {
        struct Guard<'a> {
            engine: &'a mut HybridEngine,
            complete: bool,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if !self.complete {
                    self.engine.quantum_system.block_host();
                }
            }
        }
        let mut guard = Guard {
            engine: self,
            complete: false,
        };
        if guard.engine.quantum_system.uses_runtime_frames() {
            guard.engine.quantum_system.begin_shot(context)?;
        }
        let result = guard.engine.run_shot_inner();
        guard.complete = result.is_ok();
        result
    }

    fn run_shot_inner(&mut self) -> Result<Shot, PecosError> {
        enum Failure {
            Error(PecosError),
            Panic(Box<dyn std::any::Any + Send>),
        }
        debug!(
            "HybridEngine::run_shot() starting - Thread {:?}",
            std::thread::current().id()
        );
        // Keep the controlled engine on this worker, including its inner noise /
        // simulator exchanges. The callback cannot escape this invocation.
        let mut failure = None;
        let mut calls = 0;
        let quantum_system = &mut self.quantum_system;
        let result = self.classical_engine.run_with((), &mut |commands| {
            if failure.is_some() {
                return Err(PecosError::Processing(
                    "controlled engine already failed in this invocation".into(),
                ));
            }
            calls += 1;
            debug!("Processing quantum commands, invocation {calls}");
            // An override must not hide a backend failure or retry partially
            // executed work. Preserve the original error/panic for the caller;
            // no controlled-engine access is allowed after either failure.
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                quantum_system.process(commands)
            })) {
                Ok(Ok(reply)) => Ok(reply),
                Ok(Err(error)) => {
                    failure = Some(Failure::Error(error));
                    Err(PecosError::Processing("controlled engine failed".into()))
                }
                Err(payload) => {
                    failure = Some(Failure::Panic(payload));
                    Err(PecosError::Processing("controlled engine panicked".into()))
                }
            }
        });
        match failure {
            Some(Failure::Error(error)) => Err(error),
            Some(Failure::Panic(payload)) => std::panic::resume_unwind(payload),
            None => {
                // Preserve execution errors; validate replay only after a successful
                // full shot, including shots that issue no quantum commands.
                let shot = result?;
                // Read-only validation must preserve the runtime shot context.
                self.quantum_system
                    .noise_model()
                    .validate_replay_completion()?;
                Ok(shot)
            }
        }
    }
}

impl Engine for HybridEngine {
    type Input = ();
    type Output = Shot;

    fn process(&mut self, input: Self::Input) -> Result<Self::Output, PecosError> {
        let () = input;
        self.run_shot()
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        HybridEngine::reset(self)
    }
}

impl EngineSystem for HybridEngine {
    type Controller = Box<dyn ClassicalControlEngine>;
    type ControlledEngine = QuantumSystem;
    type EngineInput = ByteMessage;
    type EngineOutput = ByteMessage;

    fn process_as_system(&mut self, (): ()) -> Result<Shot, PecosError> {
        self.run_shot()
    }

    fn controller(&self) -> &Self::Controller {
        &self.classical_engine
    }

    fn controller_mut(&mut self) -> &mut Self::Controller {
        &mut self.classical_engine
    }

    fn engine(&self) -> &Self::ControlledEngine {
        &self.quantum_system
    }

    fn engine_mut(&mut self) -> &mut Self::ControlledEngine {
        &mut self.quantum_system
    }
}

impl Clone for HybridEngine {
    fn clone(&self) -> Self {
        Self {
            classical_engine: dyn_clone::clone_box(&*self.classical_engine),
            quantum_system: self.quantum_system.clone(),
        }
    }
}
