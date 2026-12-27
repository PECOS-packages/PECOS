// Copyright 2024 The PECOS Developers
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

pub mod arbitrary_rotation_gateable;
#[doc(hidden)]
pub mod bitmask_pauli_prop;
pub mod circuit_executor;
pub mod clifford_frame;
pub mod clifford_gateable;
#[cfg(test)]
mod clifford_matrix_oracle;
pub mod clifford_rotation;
pub mod clifford_test_utils;
pub mod coin_toss;
pub mod dense_stab;
pub mod dense_stab_variants;
pub mod density_matrix;
pub mod density_matrix_test_utils;
pub mod gens;
pub mod gpu_stab;
pub mod gpu_stab_opt;
pub mod gpu_stab_parallel;
pub mod graph_state;
pub mod graph_state_repr;
pub mod measurement_sampler;
pub mod measurement_stress_test_utils;
pub mod pauli_prop;
pub mod stab_tn;
pub mod stab_vec;
// pub mod paulis;
pub mod prelude;
pub mod quantum_simulator;
pub mod qubit_validation;
pub mod qudit;
pub mod rotation_test_utils;
pub mod sign_algebra;
pub mod sparse_stab;
pub mod sparse_stab_y;
pub mod stabilizer;
pub mod stabilizer_tableau;
pub mod stabilizer_test_utils;
pub mod state_access;
pub mod state_vec;
pub mod state_vec_aos;
pub mod state_vec_soa;
pub mod state_vec_soa32;
pub mod state_vec_sparse_aos;
pub mod state_vec_sparse_soa;
pub mod state_vector_test_utils;
pub mod symbolic_gens;
pub mod symbolic_sparse_stab;
pub mod symbolic_sparse_stab_bitset;

pub use arbitrary_rotation_gateable::ArbitraryRotationGateable;
#[doc(hidden)]
pub use bitmask_pauli_prop::BitmaskPauliProp;
pub use circuit_executor::{
    AdaptiveResult, CircuitExecutor, GateSystem, GateSystemRegistry, run_adaptive,
    run_adaptive_deferred, try_apply_any_gate, try_apply_gate,
};
pub use clifford_gateable::{CliffordGateable, MeasurementResult};
pub use coin_toss::CoinToss;
/// Sparse index representation of stabilizer/destabilizer generators.
///
/// Returns `(col_x, col_z, row_x, row_z)` where each is a `Vec<Vec<usize>>`.
pub type GensData = (
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
);

pub use dense_stab::{DenseStab, SyndromeEffect, SyndromeFaults};
pub use dense_stab_variants::{DenseStabColOnly, DenseStabRowOnly, SparseColOnly, SparseRowOnly};
pub use density_matrix::DensityMatrix;
pub use gens::{
    Gens, GensBitSet, GensGeneric, GensHybrid, GensVecSet, PauliClassification, PauliConvention,
};
pub use gpu_stab::GpuStab;
pub use gpu_stab_opt::GpuStabOpt;
pub use gpu_stab_parallel::GpuStabParallel;
pub use graph_state::GraphStateSim;
pub use graph_state_repr::{GraphState, GraphStateRenderer};
pub use stab_tn::stab_mps::StabMps;
pub use stab_tn::stab_mps::mast::{Mast, MastInjectionCounter};
pub use stab_vec::ch_form::{CHForm, CHFormGeneric};
pub use stab_vec::exact_scalar::ExactScalar;
pub use stab_vec::sparse_binary_matrix::SparseBinaryMatrix;
pub use stab_vec::{InvalidPruningThreshold, StabVec, StabVecBuilder, StabVecGeneric};
// pub use paulis::Paulis;
pub use measurement_sampler::{
    MeasurementKind, MeasurementSampler, MeasurementValidationError, SampleResult,
    SequentialMeasurementSampler,
};
pub use pauli_prop::PauliProp;
pub use pecos_core::{QubitId, VecSet, qid, qid2, qids, qids2};
pub use quantum_simulator::QuantumSimulator;
pub use qudit::{
    DensityMatrixDiagnostics, InstrumentSample, KrausSample, MeasurementSample, QuditDensityMatrix,
    QuditError, QuditStateVec, QutritDensityMatrix, QutritStateVec, basis_swap,
    embedded_qubit_unitary, qutrit_leakage_channel, qutrit_seepage_channel,
};
pub use sign_algebra::{PhaseSign, SignAlgebra, SymbolicSign};
pub use sparse_stab::{
    MeasurementBatchOrder, MeasurementRule, MeasurementWork, SparseStab, SparseStabBitSet,
    SparseStabGeneric, SparseStabHybrid, SparseStabSet, SparseStabSortedVecSet,
    SparseStabUnsortedVecSet, SparseStabVecSet,
};
pub use sparse_stab_y::{
    SparseStabY, SparseStabYBitSet, SparseStabYGeneric, SparseStabYUnsortedVecSet,
    SparseStabYVecSet,
};
pub use stabilizer::Stabilizer;
pub use stabilizer_tableau::StabilizerTableauSimulator;
pub use state_access::{
    DensityMatrixAccess, PauliExpectationAccess, StabilizerStateVectorConversion, StateAccessError,
    StateInfo, StateSampling, StateVectorAccess, random_statevector,
};
// StateVec uses the sparse SoA implementation optimized for QEC workloads.
// The dense implementation is available as DenseStateVec / StateVecSoA.
pub use state_vec_aos::StateVecAoS;
pub use state_vec_soa::StateVecSoA as DenseStateVec;
pub use state_vec_soa::StateVecSoA;
pub use state_vec_soa32::StateVecSoA32;
pub use state_vec_sparse_aos::SparseStateVecAoS;
pub use state_vec_sparse_soa::SparseStateVecSoA as StateVec;
pub use state_vec_sparse_soa::SparseStateVecSoA;
// Alias for backwards compatibility and common usage
pub use state_vec_sparse_aos::SparseStateVecAoS as SparseStateVec;
pub use symbolic_gens::{
    SymbolicGens, SymbolicGensBitSet, SymbolicGensGeneric, SymbolicGensVecSet,
};
pub use symbolic_sparse_stab::{
    MeasurementHistory, SymbolicMeasurementResult, SymbolicSparseStabVecSet,
};
pub use symbolic_sparse_stab_bitset::SymbolicSparseStab;

// Re-export stabilizer testing utilities
pub use stabilizer_test_utils::{ForcedMeasurement, StabilizerSimulator};

// Re-export state vector testing utilities
pub use state_vector_test_utils::StateVectorSimulator;

// Re-export density matrix testing utilities
pub use density_matrix_test_utils::DensityMatrixSimulator;
