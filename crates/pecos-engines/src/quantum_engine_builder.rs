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

//! Quantum Engine Builder traits and implementations
//!
//! This module provides traits and builders for creating quantum engines
//! in a flexible, extensible way that allows different crates to implement
//! their own quantum simulators.

use crate::quantum::{
    CoinTossEngine, DenseStateVecEngine, QuantumEngine, SparseStabEngine, StateVecEngine,
};
use pecos_core::errors::PecosError;
use pecos_simulators::qubit_validation::{
    MAX_DENSITY_MATRIX_QUBITS, MAX_STATE_VECTOR_QUBITS, try_register_size,
};

/// Trait for types that can build or configure a quantum engine
///
/// This trait enables lazy evaluation and flexible configuration of quantum engines.
/// Different crates can implement this trait to provide their own quantum simulators.
///
/// # Example
/// ```rust
/// use pecos_engines::quantum_engine_builder::{state_vector, sparse_stab, QuantumEngineBuilder};
///
/// // Using built-in engines
/// let mut state_vec = state_vector();
/// state_vec.set_qubits_if_needed(10);
///
/// let mut sparse = sparse_stab();
/// sparse.set_qubits_if_needed(5);
///
/// // You can build engines from these builders
/// let engine1 = state_vec.build().unwrap();
/// let engine2 = sparse.build().unwrap();
///
/// // Engines are successfully created and ready to use
/// // They implement the QuantumEngine trait for processing quantum operations
/// ```
pub trait QuantumEngineBuilder: Send + Sync {
    /// Build the quantum engine, consuming the builder
    ///
    /// # Errors
    /// Returns an error if the engine cannot be built (e.g., missing required configuration)
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError>;

    /// Return the explicitly configured capacity, if any.
    fn num_qubits(&self) -> Option<usize>;

    /// Set the number of qubits if not already set
    /// This allows `SimBuilder` to provide qubits at build time if needed
    fn set_qubits_if_needed(&mut self, num_qubits: usize);
}

/// Trait for types that can be converted into a quantum engine builder
///
/// This enables the sim builder to accept various types that can produce
/// quantum engine builders for lazy evaluation.
pub trait IntoQuantumEngineBuilder: Send + Sync {
    /// The concrete builder type
    type Builder: QuantumEngineBuilder;

    /// Convert into a quantum engine builder
    fn into_quantum_engine_builder(self) -> Self::Builder;
}

/// Builder for state vector quantum engine
#[derive(Debug, Clone, Default)]
pub struct StateVectorEngineBuilder {
    /// Number of qubits (if explicitly set)
    num_qubits: Option<usize>,
    /// Whether parallel execution is enabled for large states
    parallel: bool,
    /// Number of threads for parallel execution (None = use Rayon's default)
    num_threads: Option<usize>,
}

impl StateVectorEngineBuilder {
    /// Create a new state vector engine builder
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of qubits
    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }

    /// Enable or disable parallel execution for large states.
    ///
    /// When enabled, gate operations will use multi-threaded execution
    /// for states with >= 2^18 elements (~18+ qubits).
    ///
    /// **When to enable:**
    /// - Single-shot workloads (amplitude calculation, state tomography)
    /// - Individual large circuits where gate execution is the bottleneck
    ///
    /// **When to disable (default):**
    /// - Multi-shot workloads where shots run in parallel at orchestration level
    /// - Running many independent circuits simultaneously
    #[must_use]
    pub fn parallel(mut self, enabled: bool) -> Self {
        self.parallel = enabled;
        self
    }

    /// Set the number of threads for parallel execution.
    ///
    /// When set, parallel operations will use a thread pool limited to this
    /// many threads instead of Rayon's default (typically all CPU cores).
    ///
    /// **Use cases:**
    /// - Limit parallelism when running alongside other parallel workloads
    /// - Fine-tune performance for specific hardware configurations
    ///
    /// Note: This only has effect when the `parallel` feature is enabled
    /// on `pecos-simulators` and `.parallel(true)` is set on this builder.
    #[must_use]
    pub fn num_threads(mut self, num_threads: usize) -> Self {
        self.num_threads = Some(num_threads);
        self
    }
}

impl QuantumEngineBuilder for StateVectorEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        // Require qubits to be set
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input("Number of qubits not specified for quantum engine".to_string())
        })?;
        try_register_size(num_qubits, MAX_STATE_VECTOR_QUBITS, "state vector engine")
            .map_err(PecosError::Input)?;
        if self.parallel || self.num_threads.is_some() {
            // Parallel execution requires the dense StateVecSoA backend
            Ok(Box::new(DenseStateVecEngine::with_parallel(
                num_qubits,
                self.parallel,
                self.num_threads,
            )))
        } else {
            Ok(Box::new(StateVecEngine::new(num_qubits)))
        }
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for StateVectorEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

/// Builder for sparse stabilizer quantum engine
#[derive(Debug, Clone, Default)]
pub struct SparseStabEngineBuilder {
    /// Number of qubits (if explicitly set)
    num_qubits: Option<usize>,
    // Future: Could add configuration options here
    // e.g., tableau_size_hint, optimization_flags, etc.
}

impl SparseStabEngineBuilder {
    /// Create a new sparse stabilizer engine builder
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of qubits
    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }
}

impl QuantumEngineBuilder for SparseStabEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        // Require qubits to be set
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input("Number of qubits not specified for quantum engine".to_string())
        })?;
        Ok(Box::new(SparseStabEngine::new(num_qubits)))
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for SparseStabEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

/// Builder for coin toss quantum engine
#[derive(Debug, Clone, Default)]
pub struct CoinTossEngineBuilder {
    /// Number of qubits (if explicitly set)
    num_qubits: Option<usize>,
    /// Probability of measuring |1⟩ (default 0.5)
    prob: Option<f64>,
}

impl CoinTossEngineBuilder {
    /// Create a new coin toss engine builder
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of qubits
    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }

    /// Set the probability of measuring |1⟩
    #[must_use]
    pub fn prob(mut self, prob: f64) -> Self {
        self.prob = Some(prob);
        self
    }
}

impl QuantumEngineBuilder for CoinTossEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input("Number of qubits not specified for quantum engine".to_string())
        })?;
        let engine = if let Some(prob) = self.prob {
            CoinTossEngine::with_prob(num_qubits, prob)
        } else {
            CoinTossEngine::new(num_qubits)
        };
        Ok(Box::new(engine))
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for CoinTossEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

// Removed IntoQuantumEngine implementation for enum - using builders only

/// Create a state vector quantum engine builder
#[must_use]
pub fn state_vector() -> StateVectorEngineBuilder {
    StateVectorEngineBuilder::new()
}

/// Create a sparse stabilizer quantum engine builder
#[must_use]
pub fn sparse_stab() -> SparseStabEngineBuilder {
    SparseStabEngineBuilder::new()
}

/// Builder for the recommended stabilizer quantum engine.
///
/// Uses [`StabilizerEngine`] which wraps the [`Stabilizer`] type.
/// When `Stabilizer` changes its internal implementation, this builder
/// automatically picks up the change.
#[derive(Debug, Clone, Default)]
pub struct StabilizerEngineBuilder {
    num_qubits: Option<usize>,
}

impl StabilizerEngineBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }
}

impl QuantumEngineBuilder for StabilizerEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input("Number of qubits not specified for stabilizer engine".to_string())
        })?;
        Ok(Box::new(crate::quantum::StabilizerEngine::new(num_qubits)))
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for StabilizerEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

/// Create a stabilizer quantum engine builder (recommended).
///
/// Uses the [`Stabilizer`] type which auto-selects the best implementation.
#[must_use]
pub fn stabilizer() -> StabilizerEngineBuilder {
    StabilizerEngineBuilder::new()
}

/// Builder for Clifford+RZ quantum engine
#[derive(Debug, Clone, Default)]
pub struct StabVecEngineBuilder {
    num_qubits: Option<usize>,
}

impl StabVecEngineBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }
}

impl QuantumEngineBuilder for StabVecEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input("Number of qubits not specified for Clifford+RZ engine".to_string())
        })?;
        Ok(Box::new(crate::quantum::StabVecEngine::new(num_qubits)))
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for StabVecEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

/// Create a Clifford+RZ quantum engine builder
#[must_use]
pub fn stab_vec() -> StabVecEngineBuilder {
    StabVecEngineBuilder::new()
}

/// Builder for density matrix quantum engine
#[derive(Debug, Clone, Default)]
pub struct DensityMatrixEngineBuilder {
    num_qubits: Option<usize>,
}

impl DensityMatrixEngineBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn qubits(mut self, num_qubits: usize) -> Self {
        self.num_qubits = Some(num_qubits);
        self
    }
}

impl QuantumEngineBuilder for DensityMatrixEngineBuilder {
    fn build(&mut self) -> Result<Box<dyn QuantumEngine>, PecosError> {
        let num_qubits = self.num_qubits.ok_or_else(|| {
            PecosError::Input(
                "Number of qubits not specified for density matrix engine".to_string(),
            )
        })?;
        try_register_size(
            num_qubits,
            MAX_DENSITY_MATRIX_QUBITS,
            "density matrix engine",
        )
        .map_err(PecosError::Input)?;
        Ok(Box::new(crate::quantum::DensityMatrixEngine::new(
            num_qubits,
        )))
    }

    fn num_qubits(&self) -> Option<usize> {
        self.num_qubits
    }

    fn set_qubits_if_needed(&mut self, num_qubits: usize) {
        if self.num_qubits.is_none() {
            self.num_qubits = Some(num_qubits);
        }
    }
}

impl IntoQuantumEngineBuilder for DensityMatrixEngineBuilder {
    type Builder = Self;

    fn into_quantum_engine_builder(self) -> Self::Builder {
        self
    }
}

/// Create a density matrix quantum engine builder
#[must_use]
pub fn density_matrix() -> DensityMatrixEngineBuilder {
    DensityMatrixEngineBuilder::new()
}

/// Create a coin toss quantum engine builder
///
/// Returns random measurement results with 50% probability, ignoring all gates.
/// Useful for testing classical control logic without quantum overhead.
#[must_use]
pub fn coin_toss() -> CoinTossEngineBuilder {
    CoinTossEngineBuilder::new()
}

/// Closed pre-allocation admission corresponding to `ScheduledBackend::inspect`.
pub(crate) fn scheduled_backend(
    builder: &dyn std::any::Any,
    capacity: usize,
) -> Result<crate::quantum::ScheduledBackend, PecosError> {
    let clifford = if let Some(state_vector) = builder.downcast_ref::<StateVectorEngineBuilder>() {
        if state_vector.parallel || state_vector.num_threads.is_some() {
            return Err(PecosError::Input(
                "scheduled execution does not admit the parallel/dense state-vector backend".into(),
            ));
        }
        false
    } else if builder.is::<StabilizerEngineBuilder>() {
        true
    } else {
        return Err(PecosError::Input(
            "scheduled execution requires state_vector() or stabilizer()".into(),
        ));
    };
    Ok(crate::quantum::ScheduledBackend { capacity, clifford })
}
