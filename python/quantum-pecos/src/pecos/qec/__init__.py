# Copyright 2024 The PECOS Developers
# Licensed under the Apache License, Version 2.0

"""Pure QEC geometry and abstractions.

This module provides code-agnostic QEC geometry and data structures
with no SLR or runtime dependencies.

Submodules:
    analysis: Result analysis and post-processing utilities
    circuit_steps: Circuit step vocabulary shared by code-family gadget builders
    generic: Generic stabilizer check framework
    protocols: Protocol geometry (MSD, etc.)
    surface: Surface code geometry (square and rotated lattices)
    color: Color code geometry (4.8.8 triangular layout)

Example:
    >>> from pecos.qec.surface import compute_x_stabilizer_supports
    >>> stabs = compute_x_stabilizer_supports(d=3)
    >>> print(f"X stabilizers: {len(stabs)}")

    >>> from pecos.qec.color import ColorCode488
    >>> code = ColorCode488.create(distance=3)
    >>> print(f"Data qubits: {code.num_data}")
"""

from pecos_rslib.qec import (
    # Pauli constants
    PAULI_I,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    BivariateBicycleCode,
    BoundedEnumerationDistance,
    CertifiedDistance,
    CircuitDistanceResult,
    CircuitFaultAnalyzer,
    CircuitFaultLocation,
    ClassicalDistanceSearchResult,
    DagFaultAnalyzer,
    DagFaultInfluenceMap,
    DemBuilder,
    DemInferenceSettings,
    DemSampler,
    DemSamplerBuilder,
    DetectorSectorReduction,
    DiscoveredDetectors,
    DistanceProblem,
    DistanceResult,
    EquivalenceResult,
    FaultDistanceResult,
    FaultDistanceUpperBoundConfig,
    FaultDistanceUpperBoundResult,
    FaultLocation,
    FlagFaultToleranceReport,
    FlagViolation,
    HookError,
    HookErrorReport,
    HypergraphProductCode,
    InfluenceBuilder,
    ParsedDem,
    PauliFrameLookup,
    SampleBatch,
    StabilizerDistanceSearchResult,
    assert_dems_equivalent,
    bb_memory_circuit,
    block_cyclic_translation,
    bounded_enumeration_code_distance,
    bounded_enumeration_stabilizer_distance,
    bounded_enumeration_x_distance,
    bounded_enumeration_z_distance,
    certified_classical_distance,
    certified_coset_weight,
    certified_distance,
    certified_stabilizer_coset_weight,
    coloration_memory_circuit,
    compare_dems_exact,
    compare_dems_statistical,
    connected_cluster_code_distance,
    connected_cluster_code_distance_with_symmetry,
    discover_detectors,
    logical_generator_coset_weights,
    randomized_code_distance_upper_bound,
    stabilizer_code_distance,
    subsystem_dressed_distance,
    verify_dem_equivalence,
    x_distance,
    z_distance,
)

from pecos.qec import analysis, color, protocols, surface
from pecos.qec.analysis import (
    build_adaptive_dem,
    compare_flip_matrices,
    compare_k_body_rates,
    detector_flip_matrices_by_round,
    detector_flip_matrix,
    detector_k_body_rates,
    detector_k_body_rates_by_round,
    empirical_correlation_table,
    fit_dem_from_simulation,
    logical_error_rate,
    logical_fidelity,
    logical_from_data,
    logical_x_from_data,
    logical_z_from_data,
    lower_bound_fidelity,
    syndrome_difference,
    syndrome_to_detection_events,
)
from pecos.qec.circuit_steps import CircuitStep, OpType
from pecos.qec.color import (
    ColorCode488,
    ColorCode488Builder,
    ColorCode488Geometry,
    ColorCodeStabilizer,
    generate_488_layout,
)

# DetectorErrorModel is re-exported from pecos.qec.dem: the Rust class with a
# Python from_guppy convenience constructor attached. The Guppy/Selene trace
# pipeline is Python-only, so it cannot live in the Rust extension without a
# dependency cycle.
from pecos.qec.dem import DetectorErrorModel, GuppyDemBuilder, build_dem_from_guppy
from pecos.qec.dem_spec import (
    Detector,
    GuppyDemBuild,
    Observable,
    rec,
    result_ref,
    surface_memory_dem_spec,
)
from pecos.qec.generic import (
    CheckSchedule,
    PauliOperator,
    PauliType,
    StabilizerCheck,
)
from pecos.qec.guppy_output_dem import (
    InferredGuppyDemAnnotations,
    infer_guppy_dem_annotations,
)
from pecos.qec.protocols import (
    InnerCodeGeometry,
    MSDProtocol,
    OuterCodeGeometry,
    create_msd_protocol,
)
from pecos.qec.runtime_control import (
    RuntimeControlEvent,
    RuntimeControlLoop,
    RuntimeControlManifest,
    RuntimeControlSite,
    RuntimeControlSnapshot,
)
from pecos.qec.runtime_decode_context import (
    RuntimeBranchRecord,
    RuntimeClassicalInput,
    RuntimeDecodeBinding,
    RuntimeDecodeContext,
    RuntimeDecodeSchema,
    RuntimeDetectorBinding,
    RuntimeInputDependency,
    RuntimeLoopRecord,
    RuntimeRecordRef,
)
from pecos.qec.runtime_decode_qis import RuntimeDecodeQisSite
from pecos.qec.runtime_decoder import (
    RuntimeDecodeBatchRequest,
    RuntimeDecodeControlRequest,
    RuntimeDecoder,
    RuntimeDecodeRequest,
    RuntimeDecodeWindow,
)
from pecos.qec.runtime_decoder_batches import RuntimeDecodeBatch, RuntimeDecodeBatchPrefix, RuntimeDecodeOperation
from pecos.qec.runtime_observed_reads import RuntimeReadSource
from pecos.qec.surface import (
    LogicalOperator,
    PatchGeometry,
    PatchOrientation,
    Stabilizer,
    StabilizerSupport,
    SurfacePatch,
    SurfacePatchBuilder,
    build_memory_circuit,
    compute_x_stabilizer_supports,
    compute_z_stabilizer_supports,
    generate_nonrotated_surface_layout,
    generate_surface_layout,
    parity_matrix_x,
    parity_matrix_z,
    surface_code_memory,
)
from pecos.qec.surface._detection_events import MissingObservableReferenceError

__all__ = [
    "RuntimeRecordRef",
    "RuntimeReadSource",
    "RuntimeDetectorBinding",
    "RuntimeDecodeSchema",
    "RuntimeDecodeBinding",
    "RuntimeDecodeQisSite",
    "RuntimeBranchRecord",
    "RuntimeLoopRecord",
    "RuntimeInputDependency",
    "RuntimeClassicalInput",
    "RuntimeDecodeContext",
    "RuntimeDecodeRequest",
    "RuntimeDecodeBatchRequest",
    "RuntimeDecodeControlRequest",
    "RuntimeControlSnapshot",
    "RuntimeControlManifest",
    "RuntimeControlSite",
    "RuntimeControlEvent",
    "RuntimeControlLoop",
    "RuntimeDecodeBatch",
    "RuntimeDecodeBatchPrefix",
    "RuntimeDecodeOperation",
    "RuntimeDecodeWindow",
    "RuntimeDecoder",
    "CircuitStep",
    "OpType",
    "MissingObservableReferenceError",
    # Submodules
    "analysis",
    "circuit_steps",
    "color",
    "protocols",
    "surface",
    # DEM generation and analysis
    "DagFaultAnalyzer",
    "DagFaultInfluenceMap",
    "CertifiedDistance",
    "ClassicalDistanceSearchResult",
    "CircuitDistanceResult",
    "CircuitFaultAnalyzer",
    "CircuitFaultLocation",
    "DemBuilder",
    "DemInferenceSettings",
    "DemSampler",
    "DemSamplerBuilder",
    "SampleBatch",
    "DetectorErrorModel",
    "BivariateBicycleCode",
    "HypergraphProductCode",
    "BoundedEnumerationDistance",
    "Detector",
    "DistanceProblem",
    "EquivalenceResult",
    "DetectorSectorReduction",
    "FaultDistanceResult",
    "FaultDistanceUpperBoundConfig",
    "FaultDistanceUpperBoundResult",
    "FaultLocation",
    "FlagFaultToleranceReport",
    "FlagViolation",
    "HookError",
    "HookErrorReport",
    "InfluenceBuilder",
    "PauliFrameLookup",
    "ParsedDem",
    "StabilizerDistanceSearchResult",
    "GuppyDemBuild",
    "GuppyDemBuilder",
    "InferredGuppyDemAnnotations",
    "Observable",
    "assert_dems_equivalent",
    "DiscoveredDetectors",
    "discover_detectors",
    "bb_memory_circuit",
    "block_cyclic_translation",
    "bounded_enumeration_code_distance",
    "bounded_enumeration_stabilizer_distance",
    "bounded_enumeration_x_distance",
    "bounded_enumeration_z_distance",
    "certified_distance",
    "certified_classical_distance",
    "certified_coset_weight",
    "certified_stabilizer_coset_weight",
    "logical_generator_coset_weights",
    "randomized_code_distance_upper_bound",
    "coloration_memory_circuit",
    "connected_cluster_code_distance",
    "connected_cluster_code_distance_with_symmetry",
    "compare_dems_exact",
    "compare_dems_statistical",
    "DistanceResult",
    "stabilizer_code_distance",
    "subsystem_dressed_distance",
    "verify_dem_equivalence",
    "x_distance",
    "z_distance",
    "build_dem_from_guppy",
    "infer_guppy_dem_annotations",
    "rec",
    "result_ref",
    "surface_memory_dem_spec",
    # Pauli constants
    "PAULI_I",
    "PAULI_X",
    "PAULI_Y",
    "PAULI_Z",
    # Analysis utilities
    "build_adaptive_dem",
    "compare_flip_matrices",
    "compare_k_body_rates",
    "detector_flip_matrices_by_round",
    "detector_flip_matrix",
    "detector_k_body_rates",
    "detector_k_body_rates_by_round",
    "empirical_correlation_table",
    "fit_dem_from_simulation",
    "logical_error_rate",
    "logical_fidelity",
    "logical_from_data",
    "logical_x_from_data",
    "logical_z_from_data",
    "lower_bound_fidelity",
    "syndrome_difference",
    "syndrome_to_detection_events",
    # Generic
    "CheckSchedule",
    "PauliOperator",
    "PauliType",
    "StabilizerCheck",
    # Protocols - MSD
    "InnerCodeGeometry",
    "MSDProtocol",
    "OuterCodeGeometry",
    "create_msd_protocol",
    # Surface code - rotated (most common, default)
    "generate_surface_layout",
    # Surface code - non-rotated
    "compute_x_stabilizer_supports",
    "compute_z_stabilizer_supports",
    "generate_nonrotated_surface_layout",
    "parity_matrix_x",
    "parity_matrix_z",
    # Surface code - patch classes
    "LogicalOperator",
    "PatchGeometry",
    "PatchOrientation",
    "Stabilizer",
    "StabilizerSupport",
    "SurfacePatch",
    "SurfacePatchBuilder",
    "build_memory_circuit",
    "surface_code_memory",
    # Color code
    "ColorCode488",
    "ColorCode488Builder",
    "ColorCode488Geometry",
    "ColorCodeStabilizer",
    "generate_488_layout",
]
