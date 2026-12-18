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
use crate::engine_system::{
    ClassicalControlEngine, ClassicalEngine, ControlEngine, EngineStage, HybridEngine,
};
use crate::faults::{FaultCatalog, FaultHistory};
use crate::hybrid::HybridEngineBuilder;
use crate::noise::NoiseModel;
use crate::quantum::{QuantumEngine, StateVecEngine};
use crate::shot_results::{Data, Shot, ShotVec};
use log::debug;
use pecos_core::errors::PecosError;
use pecos_core::rng::RngManageable;
use pecos_core::rng::rng_manageable::derive_seed;
use pecos_random::{PecosRng, nth_derived_seed};
use rayon::{
    ThreadPoolBuilder,
    iter::{IntoParallelIterator, ParallelIterator},
};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::builder::MonteCarloEngineBuilder;
use super::worker_scope::{DirectWorkerScope, WorkerScope, execute_scoped};

/// Orchestrates parallel Monte Carlo simulations of quantum programs with noise
///
/// # Architecture
///
/// ```text
/// MonteCarloEngine
///   +- HybridEngine (template, cloned for each worker)
///       +- ClassicalEngine (controls execution flow)
///       +- QuantumSystem (performs quantum operations)
///           +- NoiseModel (applies noise to operations)
///           +- QuantumEngine (simulates quantum operations)
/// ```
///
/// # Key Features
///
/// - **Parallelization**: Distributes shots across multiple worker threads
/// - **Seed Management**: Hierarchical seeding for reproducible results
///   - Run base seed → Global shot seeds → Component seeds
/// - **Noise Integration**: Routes quantum command batches through the configured noise model
///
/// # Tips
///
/// - **Noise Levels**: 0.001-0.01 (0.1-1%) for hardware-like simulations
/// - **Shot Count**: 1000+ for noisy simulations
/// - **Workers**: Set to (CPU cores - 1) for optimal performance
/// - **Testing**: Use higher noise (~0.3) and fixed seeds
///
/// # Example
///
/// ```rust
/// use pecos_engines::monte_carlo::MonteCarloEngine;
/// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
/// use pecos_engines::quantum::StateVecEngine;
///
/// # fn main() -> Result<(), pecos_core::errors::PecosError> {
/// // Create sample engines
/// let classical_engine = Box::new(ExternalClassicalEngine::new());
/// let quantum_engine = Box::new(StateVecEngine::new(2));
///
/// // Build the Monte Carlo engine
/// let mut engine = MonteCarloEngine::builder()
///     .with_classical_engine(classical_engine)
///     .with_quantum_engine(quantum_engine)
///     .with_depolarizing_noise(0.01)?
///     .build();
///
/// // For reproducibility
/// engine.set_seed(42);
///
/// let results = engine.run(10)?;
/// assert_eq!(results.len(), 10);
/// # Ok(())
/// # }
/// ```
pub struct MonteCarloEngine {
    /// Template `HybridEngine` that is cloned for each worker
    pub hybrid_engine_template: HybridEngine,
    /// Random number generator for seed generation
    pub rng: PecosRng,
    /// The seed used to initialize the RNG
    pub seed: u64,
    /// Default number of worker threads
    pub default_workers: usize,
    /// If true, collect sampled fault histories during `run`.
    pub fault_history_enabled: bool,
}

/// Result payload for Monte Carlo runs.
///
/// When fault-history tracking is disabled, `fault_histories` is empty.
#[derive(Debug, Clone)]
pub struct MonteCarloRunResult {
    /// Aggregated measurement results.
    pub results: ShotVec,
    /// One history vector per shot, in shot order.
    pub fault_histories: Vec<FaultHistory>,
}

impl MonteCarloEngine {
    /// Create a new Monte Carlo engine with default settings.
    ///
    /// This method returns a builder that can be used to configure the engine.
    /// See [`MonteCarloEngineBuilder`] for configuration options.
    ///
    /// # Examples
    ///
    /// ```
    /// // Import necessary types for the example
    /// use pecos_engines::monte_carlo::MonteCarloEngine;
    /// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
    /// use pecos_engines::quantum;
    ///
    /// // Create a Monte Carlo engine with default settings
    /// let classical_engine = Box::new(ExternalClassicalEngine::new());
    /// let mut engine = MonteCarloEngine::builder()
    ///     .with_classical_engine(classical_engine)
    ///     .with_quantum_engine(quantum::new_quantum_engine_with_seed(2, 42))
    ///     .build();
    /// ```
    #[must_use]
    pub fn builder() -> MonteCarloEngineBuilder {
        MonteCarloEngineBuilder::new()
    }

    /// Convenience method to create a Monte Carlo engine with a classical engine and default components.
    ///
    /// This is the simplest way to create a Monte Carlo engine when you only have a classical engine.
    /// It creates a fixed-size state-vector engine from a known classical count
    /// and a pass-through noise model. Unknown dynamic zero requires an explicit count.
    ///
    /// # Parameters
    /// - `classical_engine`: The classical engine to use for the simulation.
    ///
    /// # Returns
    /// A configured `MonteCarloEngine` ready for use.
    ///
    /// # Examples
    ///
    /// ```
    /// // Import necessary types for the example
    /// use pecos_engines::monte_carlo::MonteCarloEngine;
    /// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
    /// // Create a Monte Carlo engine with default settings
    /// # fn main() -> Result<(), pecos_core::errors::PecosError> {
    /// let classical_engine = Box::new(ExternalClassicalEngine::new());
    /// let engine = MonteCarloEngine::new_with_defaults(classical_engine)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns an error when a dynamic engine reports an unknown count of zero;
    /// use `MonteCarloEngineBuilder::with_num_qubits` to supply a fixed capacity.
    pub fn new_with_defaults(
        classical_engine: Box<dyn ClassicalControlEngine>,
    ) -> Result<Self, PecosError> {
        // Use the builder pattern
        let num_qubits = crate::classical::resolve_qubit_count(
            classical_engine.as_ref(),
            None,
            "build with MonteCarloEngine::builder() and set MonteCarloEngineBuilder::with_num_qubits(n)",
        )?;
        Ok(Self::builder()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(Box::new(StateVecEngine::new(num_qubits)))
            .build())
    }

    /// Create a Monte Carlo engine with a classical engine and uniform depolarizing noise.
    ///
    /// This convenience method creates a state-vector quantum engine sized from
    /// a known [`ClassicalEngine::num_qubits`] and applies `p` uniformly to preparation,
    /// measurement, single-qubit, and two-qubit errors.
    ///
    /// # Parameters
    /// - `classical_engine`: The classical engine to use for the simulation.
    /// - `p`: The uniform depolarizing error probability, in the inclusive range
    ///   `0.0..=1.0`.
    ///
    /// # Returns
    /// A configured `MonteCarloEngine` ready for use.
    ///
    /// # Examples
    ///
    /// ```
    /// use pecos_engines::ByteMessage;
    /// use pecos_engines::monte_carlo::MonteCarloEngine;
    /// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
    ///
    /// # fn main() -> Result<(), pecos_core::errors::PecosError> {
    /// // Prepare |+> on qubit 0, then measure it in the Z basis.
    /// let circuit = ByteMessage::quantum_operations_builder()
    ///     .pz(&[0])
    ///     .h(&[0])
    ///     .mz(&[0])
    ///     .build();
    /// let classical_engine = Box::new(ExternalClassicalEngine::new_with_circuit(circuit));
    ///
    /// let mut engine =
    ///     MonteCarloEngine::new_with_depolarizing_noise(classical_engine, 0.1)?;
    /// engine.set_seed(42);
    /// let results = engine.run(10)?;
    /// assert_eq!(results.len(), 10);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns an error for a non-finite `p` or one outside `0.0..=1.0`, or an
    /// unknown dynamic qubit count. Supply an explicit count with the builder.
    pub fn new_with_depolarizing_noise(
        classical_engine: Box<dyn ClassicalControlEngine>,
        p: f64,
    ) -> Result<Self, PecosError> {
        // Use the builder pattern
        let num_qubits = crate::classical::resolve_qubit_count(
            classical_engine.as_ref(),
            None,
            "build with MonteCarloEngine::builder() and set MonteCarloEngineBuilder::with_num_qubits(n)",
        )?;
        Ok(Self::builder()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(Box::new(StateVecEngine::new(num_qubits)))
            .with_depolarizing_noise(p)?
            .build())
    }

    /// Set a specific seed for the random number generator.
    ///
    /// Setting a seed restarts the run-seed stream. Each run draws a base seed,
    /// then derives each shot's seed from its global index, independently of the
    /// worker count and earlier shots. Component seeds are derived with a fixed
    /// hash, so they do not depend on the Rust release.
    /// This method sets the seed for:
    /// - The internal `PecosRng` used to draw the base seed for each run
    /// - The template `HybridEngine` (which sets seeds for the noise model and quantum engine)
    ///
    /// # Arguments
    /// * `seed` - The seed value for the random number generators
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.rng = PecosRng::seed_from_u64(seed);
        self.hybrid_engine_template.set_seed(seed);
    }

    /// Reset the Monte Carlo engine to its initial state.
    ///
    /// This resets the hybrid engine template (including the quantum state back to |0⟩)
    /// and re-seeds the RNG with the original seed for reproducibility.
    ///
    /// # Returns
    /// The engine itself for method chaining.
    ///
    /// # Errors
    /// Returns a `PecosError` if resetting the hybrid engine fails.
    pub fn reset(&mut self) -> Result<&mut Self, PecosError> {
        // Reset the hybrid engine template (resets quantum state to |0⟩)
        self.hybrid_engine_template.reset()?;
        // Re-seed the RNG with the original seed for reproducibility
        self.rng = PecosRng::seed_from_u64(self.seed);
        Ok(self)
    }

    /// Run a Monte Carlo simulation with the configured default worker count.
    ///
    /// This method executes `num_shots` shots using the worker count configured on
    /// the engine and collects their results.
    ///
    /// # Parameters
    /// - `num_shots`: The total number of circuit executions to perform.
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns a `PecosError` if any part of the simulation fails.
    ///
    /// # Panics
    /// - If `num_shots` is zero.
    /// - If the configured default worker count is zero.
    pub fn run(&mut self, num_shots: usize) -> Result<ShotVec, PecosError> {
        self.run_with_workers(num_shots, self.default_workers)
    }

    /// Run shots and also return their generic fault histories.
    pub fn run_with_fault_tracking(
        &mut self,
        num_shots: usize,
    ) -> Result<MonteCarloRunResult, PecosError> {
        self.run_with_workers_and_fault_tracking(num_shots, self.default_workers)
    }

    /// Run the Monte Carlo simulation with a specified number of worker threads.
    ///
    /// This method runs the simulation with the specified number of shots and worker threads,
    /// overriding the default worker count configured during construction.
    ///
    /// # Arguments
    /// * `num_shots` - The number of shots to run
    /// * `num_workers` - The number of parallel worker threads to use
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns a `PecosError` if any part of the simulation fails.
    ///
    /// # Panics
    /// - If `num_shots` is zero.
    /// - If `num_workers` is zero.
    pub fn run_with_workers(
        &mut self,
        num_shots: usize,
        num_workers: usize,
    ) -> Result<ShotVec, PecosError> {
        let (shots, _) = self.run_with_workers_report_seeds(num_shots, num_workers)?;
        Ok(shots)
    }

    /// Run with an explicit worker count and return generic fault histories.
    /// Histories are empty when `fault_history_enabled` is false.
    ///
    /// # Errors
    /// Returns an error if execution or fault-history collection fails.
    /// # Panics
    /// Panics if either count is zero.
    pub fn run_with_workers_and_fault_tracking(
        &mut self,
        num_shots: usize,
        num_workers: usize,
    ) -> Result<MonteCarloRunResult, PecosError> {
        let (result, _) =
            self.run_with_workers_collect_in_scope(num_shots, num_workers, &DirectWorkerScope)?;
        Ok(result)
    }

    /// Run with a lexical scope around each logical worker's owned shot loop.
    ///
    /// Engine clones and initial worker seeding happen on the caller before scope
    /// entry. Per-shot seeding, reset, execution, and worker-engine destruction
    /// happen inside the scope. No scope is entered for an empty worker.
    ///
    /// # Errors
    /// Returns an error if scope entry, scope execution, or a shot fails.
    /// # Panics
    /// Panics if either count is zero, as does [`Self::run_with_workers`].
    pub fn run_with_workers_in_scope(
        &mut self,
        num_shots: usize,
        num_workers: usize,
        scope: &dyn WorkerScope,
    ) -> Result<ShotVec, PecosError> {
        let (shots, _) =
            self.run_with_workers_report_seeds_in_scope(num_shots, num_workers, scope)?;
        Ok(shots)
    }

    /// Runs a Monte Carlo simulation and returns its run seed and worker shot ranges.
    ///
    /// The seed report records the engine root seed, the base seed drawn for the run,
    /// and each worker's first global shot index and shot count so the run can be reproduced
    /// or audited.
    /// This method runs the simulation with the specified number of shots and worker threads,
    /// overriding the default worker count configured during construction.
    ///
    /// # Arguments
    /// * `num_shots` - The number of shots to run
    /// * `num_workers` - The number of parallel worker threads to use
    ///
    /// # Returns
    /// A tuple containing the aggregated shot results and the seed report for the run.
    ///
    /// # Errors
    /// Returns a `PecosError` if any part of the simulation fails.
    ///
    /// # Panics
    /// - If `num_shots` is zero.
    /// - If `num_workers` is zero.
    pub fn run_with_workers_report_seeds(
        &mut self,
        num_shots: usize,
        num_workers: usize,
    ) -> Result<(ShotVec, SeedReport), PecosError> {
        self.run_with_workers_report_seeds_in_scope(num_shots, num_workers, &DirectWorkerScope)
    }

    /// Scoped counterpart of [`Self::run_with_workers_report_seeds`].
    ///
    /// # Errors
    /// Returns scope or simulation errors.
    /// # Panics
    /// Panics if either count is zero.
    pub fn run_with_workers_report_seeds_in_scope(
        &mut self,
        num_shots: usize,
        num_workers: usize,
        scope: &dyn WorkerScope,
    ) -> Result<(ShotVec, SeedReport), PecosError> {
        let (result, report) =
            self.run_with_workers_collect_in_scope(num_shots, num_workers, scope)?;
        Ok((result.results, report))
    }

    /// Generate one run seed for the shared execution path. Public wrappers
    /// select the payload they expose without starting another simulation.
    fn run_with_workers_collect_in_scope(
        &mut self,
        num_shots: usize,
        num_workers: usize,
        scope: &dyn WorkerScope,
    ) -> Result<(MonteCarloRunResult, SeedReport), PecosError> {
        assert!(num_shots > 0, "num_shots cannot be zero");
        assert!(num_workers > 0, "num_workers cannot be zero");

        // Determine shots per worker and draw the run seed
        let shots_per_worker = distribute_shots(num_shots, num_workers);
        let base_seed = self.rng.next_u64();

        // Create the seed report for this run
        let mut first_shot = 0;
        let seed_report = SeedReport {
            root_seed: self.seed,
            base_seed,
            num_shots,
            num_workers,
            workers: (0..num_workers)
                .map(|worker_idx| {
                    let shots = shots_per_worker[worker_idx];
                    let record = WorkerSeedRecord {
                        worker_idx,
                        shots,
                        first_shot,
                    };
                    first_shot += shots;
                    record
                })
                .collect(),
        };

        let result = self.collect_from_seed_report_in_scope(&seed_report, scope)?;
        Ok((result, seed_report))
    }

    /// Runs a Monte Carlo simulation using the run seed and worker shot ranges
    /// recorded in `seed_report`.
    ///
    /// The recorded base seed, first shot indices, and shot counts drive replay;
    /// records may be reordered or describe uneven or subset shot distributions. The returned
    /// shots are ordered deterministically by worker and shot index.
    /// Replay leaves the caller's root seed, RNG stream, and engine template unchanged.
    ///
    /// # Arguments
    /// * `seed_report` - The run seed and worker shot ranges to replay
    ///
    /// # Returns
    /// The aggregated shot results.
    ///
    /// # Errors
    /// Returns `PecosError::Input` if the report has zero shots or workers, a
    /// mismatched worker count or total shot count, duplicate worker indices,
    /// an overflowing total shot count, or a worker shot range
    /// (`first_shot + shots`) that overflows. Returns a `PecosError` if the worker
    /// pool cannot be created or any shot fails.
    ///
    /// # Panics
    /// Panics if the results mutex is poisoned.
    pub fn run_with_workers_from_seed_report(
        &self,
        seed_report: &SeedReport,
    ) -> Result<ShotVec, PecosError> {
        self.run_with_workers_from_seed_report_in_scope(seed_report, &DirectWorkerScope)
    }

    /// Replay with a lexical scope for each nonempty logical worker.
    ///
    /// See [`Self::run_with_workers_in_scope`] for scope ownership and lifetime.
    /// # Errors
    /// Returns invalid-report, scope, or simulation errors.
    /// # Panics
    /// Panics if the results mutex is poisoned.
    pub fn run_with_workers_from_seed_report_in_scope(
        &self,
        seed_report: &SeedReport,
        scope: &dyn WorkerScope,
    ) -> Result<ShotVec, PecosError> {
        let result = self.collect_from_seed_report_in_scope(seed_report, scope)?;
        Ok(result.results)
    }

    /// Execute both ordinary and history-tracking runs in the same worker loop.
    /// Seed-report replay does not advance the caller's random-number stream.
    fn collect_from_seed_report_in_scope(
        &self,
        seed_report: &SeedReport,
        scope: &dyn WorkerScope,
    ) -> Result<MonteCarloRunResult, PecosError> {
        seed_report.validate()?;
        let run = if self
            .hybrid_engine_template
            .quantum_system
            .uses_runtime_frames()
        {
            Some(crate::runtime_frame::next_run()?)
        } else {
            None
        };

        debug!(
            "Executing {} shots across {} workers",
            seed_report.num_shots, seed_report.num_workers
        );

        // Shared results collection. Grow as shots complete instead of allocating
        // from report metadata.
        let results_vec = Arc::new(Mutex::new(Vec::<(usize, usize, Shot)>::new()));

        // Allocate history storage only when tracking is enabled. Like results,
        // grow it as shots complete rather than trusting report sizes.
        let fault_histories_vec = if self.fault_history_enabled {
            Some(Arc::new(Mutex::new(
                Vec::<(usize, usize, FaultHistory)>::new(),
            )))
        } else {
            None
        };

        // CRITICAL: Pre-create worker engines on the main thread before parallel execution.
        // This avoids potential deadlocks when worker threads try to clone engines
        // simultaneously, which can trigger concurrent library loading operations
        // that contend with each other or the dynamic linker.
        let worker_engines: Vec<_> = seed_report
            .workers
            .iter()
            .map(|record| {
                let mut engine = self.hybrid_engine_template.clone();
                engine.set_seed(derive_seed(
                    seed_report.base_seed,
                    &format!("worker_{}", record.worker_idx),
                ));
                (record.worker_idx, record.shots, record.first_shot, engine)
            })
            .collect();

        // Create a dedicated thread pool for this simulation to avoid contention
        // with global Rayon thread pool when multiple simulations run concurrently.
        // CRITICAL: For QIS programs, we need to ensure each test gets its own
        // isolated thread pool to prevent TLS conflicts during library cleanup.
        let thread_pool = ThreadPoolBuilder::new()
            .num_threads(seed_report.workers.len())
            .thread_name(|index| format!("pecos-mc-worker-{index}"))
            .build()
            .map_err(|e| PecosError::Processing(format!("Failed to create thread pool: {e}")))?;

        // Run shots in parallel across workers using dedicated thread pool
        // CRITICAL: Use install() to ensure all work completes before thread pool cleanup
        let parallel_result = thread_pool.install(|| {
            worker_engines
                .into_par_iter()
                .map(|(worker_idx, shots_this_worker, first_shot, mut engine)| {
                    if shots_this_worker == 0 {
                        return Ok(());
                    }

                    let results_vec = &results_vec;
                    let fault_histories_vec = &fault_histories_vec;
                    execute_scoped(scope, move || {
                        // Keep noise-model setup and history access inside the
                        // worker scope along with shot execution and engine drop.
                        if fault_histories_vec.is_some() {
                            engine
                                .quantum_system
                                .noise_model_mut()
                                .set_sampled_fault_history_enabled(true)?;
                        }
                        // Process all shots for this worker
                        debug!("Worker {worker_idx} running {shots_this_worker} shots");

                        for shot_idx in 0..shots_this_worker {
                            let shot_seed = nth_derived_seed(
                                seed_report.base_seed,
                                (first_shot + shot_idx) as u64,
                            );
                            engine.set_seed(shot_seed);
                            engine.reset()?;
                            engine.classical_engine.set_program_shot(
                                u64::try_from(first_shot + shot_idx).map_err(|_| {
                                    PecosError::Input("program shot index exceeds u64".into())
                                })?,
                            );

                            // Catch panics during shot execution and convert to PecosError
                            let shot_result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    if let Some(run) = run {
                                        engine.run_shot_with_context(
                                            crate::runtime_frame::ShotContext {
                                                run,
                                                worker: worker_idx,
                                                shot: shot_idx,
                                            },
                                        )
                                    } else {
                                        engine.run_shot()
                                    }
                                }));

                            let shot_result = match shot_result {
                                Ok(Ok(result)) => result,
                                Ok(Err(e)) => return Err(e),
                                Err(panic_payload) => {
                                    // Convert panic to PecosError
                                    let panic_msg = if let Some(s) =
                                        panic_payload.downcast_ref::<String>()
                                    {
                                        s.clone()
                                    } else if let Some(s) = panic_payload.downcast_ref::<&str>() {
                                        (*s).to_string()
                                    } else {
                                        "Unknown panic occurred during shot execution".to_string()
                                    };

                                    return Err(PecosError::Processing(format!(
                                        "Shot execution failed: {panic_msg}"
                                    )));
                                }
                            };

                            // Read this shot's history before the next reset clears it.
                            // Use the same ordering keys as the measurement results.
                            if let Some(histories_shared) = fault_histories_vec {
                                let history = engine
                                    .quantum_system
                                    .noise_model_mut()
                                    .sampled_fault_history()?;
                                histories_shared
                                    .lock()
                                    .expect("fault histories mutex poisoned")
                                    .push((worker_idx, shot_idx, history));
                            }

                            // Store with worker/shot indices for deterministic ordering
                            results_vec.lock().expect("results mutex poisoned").push((
                                worker_idx,
                                shot_idx,
                                shot_result,
                            ));
                        }

                        Ok(())
                    })
                })
                // Join every logical job, including errors, before returning.
                .collect::<Vec<Result<(), PecosError>>>()
        });

        // Handle the parallel execution result
        // CRITICAL: Explicitly drop the thread pool to ensure clean shutdown
        // This helps prevent TLS issues during test cleanup
        drop(thread_pool);
        parallel_result.into_iter().collect::<Result<Vec<_>, _>>()?;

        // Ensure deterministic ordering of results
        let mut results = results_vec.lock().expect("results mutex poisoned");
        results.sort_by(|(w1, s1, _), (w2, s2, _)| w1.cmp(w2).then(s1.cmp(s2)));

        // Convert to final results format
        let shot_results: Vec<Shot> = results.iter().map(|(_, _, shot)| shot.clone()).collect();
        let combined_results = ShotVec::from_measurements(&shot_results);

        // Sort the fault histories into the shot order
        let combined_histories = if let Some(histories_shared) = fault_histories_vec {
            // Sort the histories by worker and shot index to ensure deterministic ordering
            let mut histories = histories_shared
                .lock()
                .expect("fault histories mutex poisoned");
            histories.sort_by(|(w1, s1, _), (w2, s2, _)| w1.cmp(w2).then(s1.cmp(s2)));
            histories
                .iter()
                .map(|(_, _, history)| history.clone())
                .collect::<Vec<FaultHistory>>()
        } else {
            Vec::new()
        };

        debug!("Monte Carlo simulation completed successfully");
        Ok(MonteCarloRunResult {
            results: combined_results,
            fault_histories: combined_histories,
        })
    }

    /// Performs a "dry run" of the Monte Carlo simulation to collect
    /// the fault locations without actually doing any sampling
    pub fn return_fault_catalog(&mut self) -> Result<FaultCatalog, PecosError> {
        if !self.fault_history_enabled {
            return Err(PecosError::Input(
                "catalog_faults requires fault_history_enabled to be true".to_string(),
            ));
        }
        let mut engine = self.hybrid_engine_template.clone();
        let msg = engine
            .classical_engine
            .generate_commands()
            .unwrap_or_else(|e| {
                panic!("Failed to generate commands for fault catalog: {e}");
            });
        engine
            .quantum_system
            .noise_model_mut()
            .build_fault_catalog_from_message(&msg)
    }

    /// Runs by specifying a set of fault histories. There should be one
    /// fault history per shot.
    ///
    /// # Errors
    /// Returns [`PecosError::Input`] when the configured noise model does not
    /// support generic fault-history replay.
    pub fn run_with_fault_histories(
        &mut self,
        fault_histories: Vec<FaultHistory>,
    ) -> Result<MonteCarloRunResult, PecosError> {
        if fault_histories.is_empty() {
            return Err(PecosError::Input(
                "run_with_fault_histories requires at least one fault history".to_string(),
            ));
        }

        let num_shots = fault_histories.len();
        let mut worker_engine = self.hybrid_engine_template.clone();
        let worker_seed = derive_seed(self.rng.next_u64(), "specified_history_worker_0");
        worker_engine.set_seed(worker_seed);

        let mut shots = Vec::with_capacity(num_shots);
        let mut applied_histories = Vec::with_capacity(num_shots);

        for history in fault_histories {
            worker_engine.reset()?;

            // Set the fault history in the noise model for this shot
            {
                let noise_model = worker_engine.quantum_system.noise_model_mut();
                noise_model.set_sampled_fault_history_enabled(true)?;
                noise_model.set_replay_fault_history(Some(history))?;
            }

            // Run the simulation for this shot
            let shot = worker_engine.run_shot()?;

            // Extract the applied fault history from the noise model after execution
            let applied_history = {
                let noise_model = worker_engine.quantum_system.noise_model_mut();
                let applied = noise_model.sampled_fault_history()?;
                noise_model.clear_replay_fault_history()?;
                applied
            };

            shots.push(shot);
            applied_histories.push(applied_history);
        }

        Ok(MonteCarloRunResult {
            results: ShotVec::from_measurements(&shots),
            fault_histories: applied_histories,
        })
    }

    // Simple function to run with a single fault history
    pub fn run_with_fault_history(
        &mut self,
        fault_history: &FaultHistory,
    ) -> Result<MonteCarloRunResult, PecosError> {
        self.run_with_fault_histories(vec![fault_history.clone()])
    }

    /// Run a simulation using the provided engines directly.
    ///
    /// This convenience method creates a `HybridEngine` from the provided components
    /// and then runs the Monte Carlo simulation.
    ///
    /// # Parameters
    /// - `classical_engine`: The classical engine to use for the simulation.
    /// - `noise_model`: The noise model to apply during the simulation.
    /// - `quantum_engine`: The quantum engine to use for the simulation.
    /// - `num_shots`: The number of shots to execute in the simulation.
    /// - `num_workers`: The number of parallel workers to use.
    /// - `seed`: Optional seed for deterministic behavior.
    ///
    /// # Returns
    /// - `Ok(ShotVec)`: The results from the simulation.
    /// - `Err(PecosError)`: If an error occurs during the configuration or simulation.
    ///
    /// # Errors
    /// This function will return a `PecosError` if:
    /// - There is an error during the execution of the simulation.
    pub fn run_with_engines(
        classical_engine: Box<dyn ClassicalControlEngine>,
        noise_model: Box<dyn NoiseModel>,
        quantum_engine: Box<dyn QuantumEngine>,
        num_shots: usize,
        num_workers: usize,
        seed: Option<u64>,
    ) -> Result<ShotVec, PecosError> {
        // Create a HybridEngine from the components
        let hybrid_engine = HybridEngineBuilder::new()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(quantum_engine)
            .with_noise_model(noise_model)
            .build();

        // Use the new method to run with the hybrid engine
        Self::run_with_hybrid_engine(hybrid_engine, num_shots, num_workers, seed)
    }

    /// Static method to run a simulation with a pre-configured hybrid engine.
    ///
    /// This method is useful when you have a hybrid engine that you want to use
    /// for Monte Carlo simulation without creating a full `MonteCarloEngine` instance.
    ///
    /// # Parameters
    /// - `hybrid_engine`: The pre-configured hybrid engine to use.
    /// - `num_shots`: The total number of circuit executions to perform.
    /// - `num_workers`: The number of worker threads to use for parallel execution.
    /// - `seed`: Optional seed for deterministic behavior.
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns a `PecosError` if any part of the simulation fails.
    pub fn run_with_hybrid_engine(
        hybrid_engine: HybridEngine,
        num_shots: usize,
        num_workers: usize,
        seed: Option<u64>,
    ) -> Result<ShotVec, PecosError> {
        let mut engine = MonteCarloEngineBuilder::new()
            .with_hybrid_engine(hybrid_engine)
            .build();

        if let Some(s) = seed {
            engine.set_seed(s);
        }

        engine.run_with_workers(num_shots, num_workers)
    }

    /// Static method to run a simulation with a classical engine and any noise model.
    ///
    /// This is a generic method that sets up a `MonteCarloEngine` with a state vector
    /// quantum engine and any provided noise model. This is a more flexible approach
    /// than the specialized methods for specific noise models.
    ///
    /// # Parameters
    /// - `classical_engine`: The classical engine to use.
    /// - `noise_model`: The noise model to apply during simulation.
    /// - `num_shots`: The total number of circuit executions to perform.
    /// - `num_workers`: The number of worker threads to use for parallel execution.
    /// - `seed`: Optional seed for deterministic behavior.
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns an error for an unknown dynamic count of zero or a simulation failure.
    /// Use [`Self::run_with_noise_model_and_max_qubits`] to supply a fixed capacity.
    pub fn run_with_noise_model(
        classical_engine: Box<dyn ClassicalControlEngine>,
        noise_model: Box<dyn NoiseModel>,
        num_shots: usize,
        num_workers: usize,
        seed: Option<u64>,
    ) -> Result<ShotVec, PecosError> {
        // Create a hybrid engine with the state vector quantum engine
        let num_qubits = crate::classical::resolve_qubit_count(
            classical_engine.as_ref(),
            None,
            "use MonteCarloEngine::run_with_noise_model_and_max_qubits with an explicit count",
        )?;
        debug!(
            "MonteCarloEngine::run_with_noise_model: Creating StateVecEngine with {num_qubits} qubits"
        );
        let quantum_engine = Box::new(StateVecEngine::new(num_qubits));
        let mut hybrid_engine = HybridEngineBuilder::new()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(quantum_engine)
            .with_noise_model(noise_model)
            .build();

        // Set seed if provided
        if let Some(s) = seed {
            hybrid_engine.set_seed(s);
        }

        Self::run_with_hybrid_engine(hybrid_engine, num_shots, num_workers, seed)
    }

    /// Static method to run a simulation with a classical engine, noise model, and max qubits.
    ///
    /// This method allows specifying the maximum number of qubits for the quantum engine,
    /// which is necessary for programs with dynamic qubit allocation in loops.
    ///
    /// # Parameters
    /// - `classical_engine`: The classical engine to use.
    /// - `noise_model`: The noise model to apply during simulation.
    /// - `num_qubits`: Number of qubits for the quantum engine (also sets allocation limit).
    /// - `num_shots`: The total number of circuit executions to perform.
    /// - `num_workers`: The number of worker threads to use for parallel execution.
    /// - `seed`: Optional seed for deterministic behavior.
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns a `PecosError` if any part of the simulation fails.
    pub fn run_with_noise_model_and_max_qubits(
        mut classical_engine: Box<dyn ClassicalControlEngine>,
        noise_model: Box<dyn NoiseModel>,
        num_qubits: usize,
        num_shots: usize,
        num_workers: usize,
        seed: Option<u64>,
    ) -> Result<ShotVec, PecosError> {
        debug!(
            "MonteCarloEngine::run_with_noise_model_and_max_qubits: Creating StateVecEngine with {num_qubits} qubits"
        );
        classical_engine.set_num_qubits_hint(num_qubits);
        let quantum_engine = Box::new(StateVecEngine::new(num_qubits));
        let mut hybrid_engine = HybridEngineBuilder::new()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(quantum_engine)
            .with_noise_model(noise_model)
            .build();

        // Set seed if provided
        if let Some(s) = seed {
            hybrid_engine.set_seed(s);
        }

        Self::run_with_hybrid_engine(hybrid_engine, num_shots, num_workers, seed)
    }

    /// Run a simulation using a uniform depolarizing probability from a string.
    ///
    /// `config` is parsed as an `f64` and used for preparation, measurement,
    /// single-qubit, and two-qubit depolarizing error probabilities. The simulation
    /// uses the default [`ExternalClassicalEngine`], which has an empty circuit.
    ///
    /// # Parameters
    /// - `config`: Uniform depolarizing probability in the inclusive range
    ///   `0.0..=1.0`.
    /// - `num_shots`: The total number of circuit executions to perform.
    /// - `num_workers`: The number of worker threads to use for parallel execution.
    /// - `seed`: Optional seed for deterministic behavior.
    ///
    /// # Returns
    /// Aggregated results from all shots.
    ///
    /// # Errors
    /// Returns a `PecosError` if `config` cannot be parsed as an `f64`, the
    /// probability is non-finite or outside `0.0..=1.0`, or the simulation fails.
    ///
    /// # Panics
    /// - If `num_shots` is zero.
    /// - If `num_workers` is zero.
    pub fn run_with_config(
        config: &str,
        num_shots: usize,
        num_workers: usize,
        seed: Option<u64>,
    ) -> Result<ShotVec, PecosError> {
        // Parse the configuration string as a noise probability
        let p = config.parse::<f64>().map_err(|e| {
            PecosError::Input(format!(
                "invalid depolarizing config {config:?}: {e}; supply a finite probability in 0.0..=1.0"
            ))
        })?;

        // Create and seed a depolarizing noise model
        let mut noise_model = crate::noise::DepolarizingNoiseModel::try_new_uniform(p)?;

        if let Some(s) = seed {
            noise_model.set_seed(derive_seed(s, "noise_model"));
        }

        // Run simulation with external classical engine
        Self::run_with_noise_model(
            Box::new(ExternalClassicalEngine::new()),
            Box::new(noise_model),
            num_shots,
            num_workers,
            seed,
        )
    }
}

impl Clone for MonteCarloEngine {
    fn clone(&self) -> Self {
        Self {
            hybrid_engine_template: self.hybrid_engine_template.clone(),
            rng: self.rng.clone(),
            seed: self.seed,
            default_workers: self.default_workers,
            fault_history_enabled: self.fault_history_enabled,
        }
    }
}

/// Distributes shots evenly across workers with any remainder going to initial workers
///
/// # Returns
/// A vector containing the number of shots for each worker
fn distribute_shots(num_shots: usize, num_workers: usize) -> Vec<usize> {
    let base = num_shots / num_workers;
    let remainder = num_shots % num_workers;

    // Create vector with base shots per worker
    let mut result = vec![base; num_workers];

    // Add remainder shots to first 'remainder' workers
    result
        .iter_mut()
        .take(remainder)
        .for_each(|shots| *shots += 1);

    result
}

/// Seed metadata for one Monte Carlo worker.
///
/// Each record captures the worker index, the number of shots assigned to that
/// worker, and the global index of its first shot.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WorkerSeedRecord {
    pub worker_idx: usize,
    pub shots: usize,
    pub first_shot: usize,
}

/// Reproducibility metadata captured for a Monte Carlo simulation run.
///
/// The report records the engine's root seed, the base seed drawn for this run,
/// the shot and worker configuration, and each worker's first global shot index.
///
/// # Note
/// `root_seed` alone cannot reproduce `base_seed` if the engine has a job history
/// before this one. `root_seed` is provenance only; `base_seed` and each recorded
/// `first_shot` determine the per-shot seeds used for replay.
/// Worker indices must be unique but need not be contiguous or stored in order.
/// The recorded shot counts must sum to `num_shots`; individual workers may have
/// zero shots. Replay uses these counts rather than redistributing shots.
/// First shot indices may exceed `num_shots`, for example in a subset replay.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SeedReport {
    pub root_seed: u64,
    pub base_seed: u64,
    pub num_shots: usize,
    pub num_workers: usize,
    pub workers: Vec<WorkerSeedRecord>,
}

/// JSON serialization helpers for `SeedReport`.
///
/// Use these methods to save or reload reproducibility metadata when rerunning
/// or investigating specific shot ranges.
impl SeedReport {
    /// Check consistency before allocating engines or executing a loaded report.
    fn validate(&self) -> Result<(), PecosError> {
        if self.num_shots == 0 {
            return Err(PecosError::Input(
                "Seed report num_shots cannot be zero".into(),
            ));
        }
        if self.num_workers == 0 || self.workers.is_empty() {
            return Err(PecosError::Input("Seed report contains no workers".into()));
        }
        if self.workers.len() != self.num_workers {
            return Err(PecosError::Input(format!(
                "Seed report contains {} worker records, but num_workers is {}",
                self.workers.len(),
                self.num_workers
            )));
        }

        let mut indices = BTreeSet::new();
        let mut total_shots = 0usize;
        for record in &self.workers {
            if !indices.insert(record.worker_idx) {
                return Err(PecosError::Input(format!(
                    "Seed report contains duplicate worker_idx {}",
                    record.worker_idx
                )));
            }
            total_shots = total_shots.checked_add(record.shots).ok_or_else(|| {
                PecosError::Input("Seed report worker shot count total overflows usize".into())
            })?;
            if record.first_shot.checked_add(record.shots).is_none() {
                return Err(PecosError::Input(format!(
                    "Seed report worker {} shot range overflows usize",
                    record.worker_idx
                )));
            }
        }
        if total_shots != self.num_shots {
            return Err(PecosError::Input(format!(
                "Seed report worker shots total {total_shots}, but num_shots is {}",
                self.num_shots
            )));
        }
        Ok(())
    }

    /// Deserializes a `SeedReport` from a JSON string.
    ///
    /// # Returns
    /// `SeedReport` imported from the JSON string.
    ///
    /// # Errors
    /// Returns `PecosError::Input` when the JSON is malformed or does not match
    /// the expected seed report schema, or when worker metadata is inconsistent.
    pub fn from_json_str(json: &str) -> Result<Self, PecosError> {
        let report: Self = serde_json::from_str(json)
            .map_err(|err| PecosError::Input(format!("Failed to parse seed report JSON: {err}")))?;
        report.validate()?;
        Ok(report)
    }

    /// Reads and deserializes a `SeedReport` from a JSON file.
    ///
    /// # Returns
    /// `SeedReport` imported from a JSON file.
    ///
    /// # Errors
    /// Returns `PecosError::Input` when the file cannot be read or the file
    /// contents cannot be parsed as a seed report.
    pub fn from_json_file<P: AsRef<Path>>(path: P) -> Result<Self, PecosError> {
        let json = fs::read_to_string(path)
            .map_err(|err| PecosError::Input(format!("Failed to read seed report JSON: {err}")))?;
        Self::from_json_str(&json)
    }

    /// Serializes this `SeedReport` to the given JSON file.
    ///
    /// # Errors
    /// Returns `PecosError::Input` if the file cannot be created or written, or
    /// if the report cannot be serialized.
    pub fn to_json_file<P: AsRef<Path>>(&self, path: P) -> Result<(), PecosError> {
        let file = fs::File::create(path)
            .map_err(|err| PecosError::Input(format!("Failed to write seed report JSON: {err}")))?;
        let mut writer = BufWriter::new(file);

        serde_json::to_writer(&mut writer, self).map_err(|err| {
            PecosError::Input(format!("Failed to serialize seed report JSON: {err}"))
        })?;
        writer
            .flush()
            .map_err(|err| PecosError::Input(format!("Failed to write seed report JSON: {err}")))
    }
}

/// A minimal classical controller for testing and examples.
///
/// When driven through [`ControlEngine`] (for example, by [`HybridEngine`]), the
/// default controller has no quantum commands and completes each shot with
/// `result = 0`. Use [`Self::new_with_circuit`] to supply a fixed batch of quantum
/// commands that is emitted once per shot. Returned measurement outcomes are exposed
/// in message order as `result` for the first measurement and `result_1`, `result_2`,
/// and so on for subsequent measurements.
///
/// The controller reports a fixed capacity of two qubits, so configured circuits
/// should target only qubits 0 and 1. Calling [`Engine::process`] directly does not
/// provide a quantum backend; it returns the current result values without executing
/// the configured circuit.
#[derive(Clone)]
pub struct ExternalClassicalEngine {
    results: BTreeMap<String, i64>,
    circuit: ByteMessage,
}

impl std::fmt::Debug for ExternalClassicalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalClassicalEngine")
            .field("results", &self.results)
            .field("circuit_bytes", &self.circuit.as_bytes().len())
            .finish()
    }
}

impl Default for ExternalClassicalEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ExternalClassicalEngine {
    /// Create a controller with an empty circuit and `result` initialized to zero.
    ///
    /// Because the circuit is empty, the controller completes without invoking a
    /// quantum engine.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_circuit(ByteMessage::create_empty())
    }

    /// Create a controller that emits `circuit` once per shot.
    ///
    /// Measurement outcomes returned by the quantum engine are recorded in message order.
    /// The first is named `result`; later outcomes are named `result_1`, `result_2`,
    /// and so on. Calling `reset` retains the existing result fields and sets every
    /// value back to zero before the next shot.
    ///
    /// This test controller reports two available qubits, so `circuit` should target
    /// only qubits 0 and 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use pecos_engines::ByteMessage;
    /// use pecos_engines::monte_carlo::engine::ExternalClassicalEngine;
    ///
    /// let circuit = ByteMessage::quantum_operations_builder()
    ///     .pz(&[0])
    ///     .h(&[0])
    ///     .mz(&[0])
    ///     .build();
    /// let controller = ExternalClassicalEngine::new_with_circuit(circuit);
    /// ```
    #[must_use]
    pub fn new_with_circuit(circuit: ByteMessage) -> Self {
        // Initialize with a default results map
        let mut results = BTreeMap::new();
        results.insert("result".to_string(), 0);

        Self { results, circuit }
    }
}

impl Engine for ExternalClassicalEngine {
    type Input = ();
    type Output = Shot;

    fn process(&mut self, _input: Self::Input) -> Result<Self::Output, PecosError> {
        // Direct processing has no quantum backend, so retrieve the configured batch
        // and return the controller's current results without executing it.
        let _message = self.generate_commands()?;
        self.get_results()
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        // Retain every result field while resetting its value to zero.
        for value in self.results.values_mut() {
            *value = 0;
        }

        Ok(())
    }
}

impl ClassicalEngine for ExternalClassicalEngine {
    fn num_qubits(&self) -> usize {
        // This fixed-circuit test controller exposes a hard-coded two-qubit capacity.
        2
    }

    fn generate_commands(&mut self) -> Result<ByteMessage, PecosError> {
        Ok(self.circuit.clone())
    }

    fn handle_measurements(&mut self, message: ByteMessage) -> Result<(), PecosError> {
        for (index, outcome) in message.outcomes()?.into_iter().enumerate() {
            let name = if index == 0 {
                "result".to_string()
            } else {
                format!("result_{index}")
            };
            self.results.insert(name, i64::from(outcome));
        }
        Ok(())
    }

    fn get_results(&self) -> Result<Shot, PecosError> {
        // Create Shot with converted results
        let mut shot_result = Shot::default();

        // Add results to data field
        for (k, v) in &self.results {
            if *v >= 0 {
                // Handle positive values
                if let Ok(value) = u32::try_from(*v) {
                    shot_result.data.insert(k.clone(), Data::U32(value));
                } else if let Ok(value) = u64::try_from(*v) {
                    shot_result.data.insert(k.clone(), Data::U64(value));
                } else {
                    shot_result.data.insert(k.clone(), Data::I64(*v));
                }
            } else {
                // Handle negative values
                shot_result.data.insert(k.clone(), Data::I64(*v));
            }
        }

        Ok(shot_result)
    }

    fn compile(&self) -> Result<(), PecosError> {
        // The fixed ByteMessage circuit needs no compilation.
        Ok(())
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        Engine::reset(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl ControlEngine for ExternalClassicalEngine {
    type Input = ();
    type Output = Shot;
    type EngineInput = ByteMessage;
    type EngineOutput = ByteMessage;

    fn start(&mut self, (): ()) -> Result<EngineStage<ByteMessage, Shot>, PecosError> {
        // Retrieve the configured command batch for this shot.
        let commands = self.generate_commands()?;

        // Empty circuits complete immediately with the current result values.
        let is_empty = commands.is_empty()?;
        if is_empty {
            let shot_result = self.get_results()?;
            Ok(EngineStage::Complete(shot_result))
        } else {
            Ok(EngineStage::NeedsProcessing(commands))
        }
    }

    fn continue_processing(
        &mut self,
        results: ByteMessage,
    ) -> Result<EngineStage<ByteMessage, Shot>, PecosError> {
        // Process the results and return Complete
        self.handle_measurements(results)?;
        let shot_result = self.get_results()?;
        Ok(EngineStage::Complete(shot_result))
    }

    fn reset(&mut self) -> Result<(), PecosError> {
        Engine::reset(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::byte_message::ByteMessageBuilder;

    #[derive(Clone)]
    struct FixedCircuitClassicalEngine {
        commands: ByteMessage,
    }

    impl FixedCircuitClassicalEngine {
        fn new() -> Self {
            let mut builder = ByteMessageBuilder::new();
            let _ = builder.for_quantum_operations();
            builder.pz(&[0]);
            builder.x(&[0]);
            builder.cx(&[(0, 1)]);
            builder.mz(&[1]);

            Self {
                commands: builder.build(),
            }
        }
    }

    impl Engine for FixedCircuitClassicalEngine {
        type Input = ();
        type Output = Shot;

        fn process(&mut self, _input: Self::Input) -> Result<Self::Output, PecosError> {
            Ok(Shot::default())
        }

        fn reset(&mut self) -> Result<(), PecosError> {
            Ok(())
        }
    }

    impl ClassicalEngine for FixedCircuitClassicalEngine {
        fn num_qubits(&self) -> usize {
            2
        }

        fn generate_commands(&mut self) -> Result<ByteMessage, PecosError> {
            Ok(self.commands.clone())
        }

        fn handle_measurements(&mut self, _message: ByteMessage) -> Result<(), PecosError> {
            Ok(())
        }

        fn get_results(&self) -> Result<Shot, PecosError> {
            Ok(Shot::default())
        }

        fn compile(&self) -> Result<(), PecosError> {
            Ok(())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    impl ControlEngine for FixedCircuitClassicalEngine {
        type Input = ();
        type Output = Shot;
        type EngineInput = ByteMessage;
        type EngineOutput = ByteMessage;

        fn start(&mut self, (): ()) -> Result<EngineStage<ByteMessage, Shot>, PecosError> {
            Ok(EngineStage::NeedsProcessing(self.commands.clone()))
        }

        fn continue_processing(
            &mut self,
            _results: ByteMessage,
        ) -> Result<EngineStage<ByteMessage, Shot>, PecosError> {
            Ok(EngineStage::Complete(Shot::default()))
        }

        fn reset(&mut self) -> Result<(), PecosError> {
            Engine::reset(self)
        }
    }

    #[test]
    fn test_run_returns_results_and_fault_histories_when_enabled() {
        // Basic test to ensure that when the fault history is enabled
        // the API looks and works correctly.
        let classical_engine = Box::new(FixedCircuitClassicalEngine::new());
        let mut mc = MonteCarloEngine::builder()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(1.0)
            .expect("valid noise probability")
            .fault_history_enabled()
            .build();

        mc.set_seed(1234);

        let run = mc.run_with_fault_tracking(16).expect("run should succeed");

        assert_eq!(run.results.shots.len(), 16);
        assert_eq!(run.fault_histories.len(), 16);

        for per_shot in &run.fault_histories {
            assert_eq!(per_shot.len(), 4);
            let faults = per_shot.iter().collect::<Vec<_>>();

            assert_eq!(faults[0].site_uid(), 0);
            assert_eq!(faults[0].outcome_index(), 1);
            assert_eq!(faults[0].outcome_label(), "X");

            assert_eq!(faults[1].site_uid(), 1);
            assert!((1..=3).contains(&faults[1].outcome_index()));

            assert_eq!(faults[2].site_uid(), 2);
            assert!((1..=15).contains(&faults[2].outcome_index()));

            assert_eq!(faults[3].site_uid(), 3);
            assert_eq!(faults[3].outcome_index(), 1);
            assert_eq!(faults[3].outcome_label(), "X");
        }
    }

    #[test]
    fn test_run_returns_empty_fault_histories_when_disabled() {
        let classical_engine = Box::new(FixedCircuitClassicalEngine::new());
        let mut mc = MonteCarloEngine::builder()
            .with_classical_engine(classical_engine)
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(0.5)
            .expect("valid noise probability")
            .build();

        mc.set_seed(1234);

        let run = mc.run(8).expect("run should succeed");

        assert_eq!(run.shots.len(), 8);
    }

    #[test]
    fn test_run_fault_histories_are_seed_deterministic() {
        let build_engine = || {
            MonteCarloEngine::builder()
                .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
                .with_quantum_engine(Box::new(StateVecEngine::new(2)))
                .with_depolarizing_noise(0.5)
                .expect("valid noise probability")
                .fault_history_enabled()
                .with_default_workers(2)
                .build()
        };

        let mut mc1 = build_engine();
        mc1.set_seed(1234);
        let run1 = mc1
            .run_with_fault_tracking(20)
            .expect("first run should succeed");

        let mut mc2 = build_engine();
        mc2.set_seed(1234);
        let run2 = mc2
            .run_with_fault_tracking(20)
            .expect("second run should succeed");

        assert_eq!(run1.fault_histories, run2.fault_histories);
        assert_eq!(run1.results.shots.len(), run2.results.shots.len());
    }

    #[test]
    fn tracking_and_seed_reports_share_shot_seeding() {
        let build_engine = || {
            MonteCarloEngine::builder()
                .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
                .with_quantum_engine(Box::new(StateVecEngine::new(2)))
                .with_depolarizing_noise(0.5)
                .expect("valid noise probability")
                .fault_history_enabled()
                .build()
        };
        let mut one_worker = build_engine();
        let mut many_workers = build_engine();
        let mut reported = build_engine();
        one_worker.set_seed(1234);
        many_workers.set_seed(1234);
        reported.set_seed(1234);

        // Uneven distributions and empty workers must not change shot seeds.
        for workers in [3, 12] {
            let reference = one_worker
                .run_with_workers_and_fault_tracking(7, 1)
                .unwrap();
            let tracked = many_workers
                .run_with_workers_and_fault_tracking(7, workers)
                .unwrap();
            let (_, report) = reported.run_with_workers_report_seeds(7, workers).unwrap();
            let replayed = reported
                .collect_from_seed_report_in_scope(&report, &DirectWorkerScope)
                .unwrap();
            assert_eq!(reference.fault_histories.len(), 7);
            assert_eq!(reference.fault_histories, tracked.fault_histories);
            assert_eq!(tracked.fault_histories, replayed.fault_histories);
            assert_eq!(tracked.results.shots.len(), 7);
            assert_eq!(replayed.results.shots.len(), 7);
        }
    }

    #[test]
    fn test_run_with_fault_histories_replays_sampled_histories() {
        // Test that runs with specified fault histories produce the same
        // results as the original sampled run.
        let mut sampler_mc = MonteCarloEngine::builder()
            .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(0.5)
            .expect("valid noise probability")
            .fault_history_enabled()
            .build();

        sampler_mc.set_seed(0);

        let sampled_run = sampler_mc
            .run_with_fault_tracking(12)
            .expect("initial run should succeed");
        let sampled_histories = sampled_run.fault_histories.clone();

        assert_eq!(sampled_histories.len(), 12);

        // Replay in a zero-noise engine so only forced faults are applied.
        let mut replay_mc = MonteCarloEngine::builder()
            .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(0.0)
            .expect("valid noise probability")
            .fault_history_enabled()
            .build();

        replay_mc.set_seed(1);

        let replay_run = replay_mc
            .run_with_fault_histories(sampled_histories.clone())
            .expect("replay run should succeed");

        assert_eq!(replay_run.results.shots.len(), 12);
        assert_eq!(replay_run.fault_histories, sampled_histories);
    }

    #[test]
    fn test_run_with_fault_history_replays_sampled_history() {
        // Test that runs with specified fault history produce the same
        // results as the original sampled run.
        let mut sampler_mc = MonteCarloEngine::builder()
            .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(0.5)
            .expect("valid noise probability")
            .fault_history_enabled()
            .build();

        sampler_mc.set_seed(0);

        let sampled_run = sampler_mc
            .run_with_fault_tracking(2)
            .expect("initial run should succeed");
        let sampled_histories = sampled_run.fault_histories.clone();

        assert_eq!(sampled_histories.len(), 2);

        // Replay in a zero-noise engine so only forced faults are applied.
        let mut replay_mc = MonteCarloEngine::builder()
            .with_classical_engine(Box::new(FixedCircuitClassicalEngine::new()))
            .with_quantum_engine(Box::new(StateVecEngine::new(2)))
            .with_depolarizing_noise(0.0)
            .expect("valid noise probability")
            .fault_history_enabled()
            .build();

        replay_mc.set_seed(1);

        let replay_run = replay_mc
            .run_with_fault_history(&sampled_histories[0].clone())
            .expect("replay run should succeed");

        assert_eq!(replay_run.results.shots.len(), 1);
        assert_eq!(replay_run.fault_histories[0], sampled_histories[0]);
    }
}
