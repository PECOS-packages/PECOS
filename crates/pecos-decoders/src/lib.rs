//! Unified decoder library for PECOS
//!
//! This is a meta-crate that provides a unified interface to all PECOS decoders.
//! Enable the appropriate features to include specific decoder families.
//!
//! ## Features
//!
//! - `ldpc` - LDPC decoders (BP-OSD, BP-LSD, Union-Find, etc.)
//! - `fusion-blossom` - Fusion Blossom MWPM decoder (pure Rust)
//! - `pymatching` - `PyMatching` MWPM decoder (C++ FFI)
//! - `tesseract` - Tesseract search-based decoder (C++ FFI)
//! - `chromobius` - Chromobius color code decoder (C++ FFI)
//! - `guided-frontier` - BP-guided frontier decoder for CSS detector error models (pure Rust)
//! - `relay-bp` - Relay BP decoder for qLDPC codes (pure Rust)
//! - `uf` - Syndrome-graph Union-Find decoder (pure Rust)
//! - `all` - Enable all decoders
//!
//! ## Batch decoding
//!
//! [`batch::SampleBatch`] holds detector-event shots and their true observable
//! flips; [`batch::SampleBatch::decode_with`] decodes and scores them with any
//! [`batch::DecoderFactory`] (for example a [`DecoderSpec`]) across sequential,
//! parallel, or native-batch execution and returns a [`batch::DecodeResult`].

pub mod batch;
pub mod spec;

pub use spec::{DecodeModel, DecoderSpec, ExecutionTraits};

// Re-export core traits
pub use pecos_decoder_core::{
    BatchDecoder, CssDecoder, Decoder, DecoderError, DecodingResultTrait, ObservableDecoder,
    SoftDecoder,
};
// Wide observable masks appear in `batch::SampleBatch` and `batch::DecodeResult`.
pub use pecos_decoder_core::obs_mask::ObsMask;

/// Re-export native belief-propagation primitives.
pub use pecos_bp::{BpGraph, BpScratch, min_sum_bp_into};

// Re-export observable subgraph decoder (for transversal gates)
pub use pecos_decoder_core::logical_subgraph::{
    DetectorGroup, LogicalSubgraph, LogicalSubgraphDecoder, ParallelLogicalSubgraphDecoder,
    QubitStabCoords, StabCoords, StabType, partition_dem_by_logical,
};

// Re-export LDPC decoders when feature is enabled
#[cfg(feature = "ldpc")]
pub use pecos_ldpc_decoders::{
    // Builders
    BeliefFindBuilder,
    // Decoders
    BeliefFindDecoder,
    BpLsdBuilder,
    BpLsdDecoder,
    // Types
    BpMethod,
    BpOsdBuilder,
    BpOsdDecoder,
    BpSchedule,
    ClusterStatistics,
    CssCode,
    DecodingResult as LdpcDecodingResult,
    FlipBuilder,
    FlipDecoder,
    InputVectorType,
    // Errors
    LdpcError,
    LsdStatistics,
    MbpDecoder,
    OsdMethod,
    SoftInfoBpBuilder,
    SoftInfoBpDecoder,
    SparseMatrix,
    UfMethod,
    UnionFindBuilder,
    UnionFindDecoder,
    WeightedUnionFindDecoder,
    bp_lsd_defaults,
};

// Re-export MWPF decoder when feature is enabled
#[cfg(feature = "mwpf")]
pub use pecos_mwpf::{MwpfConfig, MwpfDecoder, MwpfDecodingResult, MwpfError, MwpfSolverType};

// Re-export Fusion Blossom decoder when feature is enabled
#[cfg(feature = "fusion-blossom")]
pub use pecos_fusion_blossom::{
    DecodingOptions as FusionBlossomDecodingOptions, DecodingResult as FusionBlossomDecodingResult,
    FusionBlossomBuilder, FusionBlossomConfig, FusionBlossomDecoder, FusionBlossomError,
    ParsedCorrelatedDem, PerfectMatchingInfo, SolverType, StandardCode, SyndromeData,
};
#[cfg(feature = "fusion-blossom")]
pub use pecos_fusion_blossom::{PartitionConfig, VertexRange};

// Re-export PyMatching decoder when feature is enabled
#[cfg(feature = "pymatching")]
pub use pecos_pymatching::{
    BatchConfig, BatchDecodingResult, BoundaryIterator, CheckMatrix, CheckMatrixConfig,
    CheckMatrixError, DecodeBuffer, DecodingResult as PyMatchingDecodingResult, EdgeConfig,
    EdgeData, EdgeIterator, MatchedPair, MatchedPairsDict, MergeStrategy, NoiseResult,
    PyMatchingBuilder, PyMatchingConfig, PyMatchingDecoder, PyMatchingEdge, PyMatchingError,
    PyMatchingNode,
};

#[cfg(feature = "guided-frontier")]
pub use pecos_guided_frontier::GuidedFrontierDecoder;

// Re-export Tesseract decoder when feature is enabled
#[cfg(feature = "tesseract")]
pub use pecos_tesseract::{
    DecodingResult as TesseractDecodingResult, TesseractConfig, TesseractDecoder, TesseractError,
    TesseractTrellisConfig, TesseractTrellisDecoder, TesseractTrellisRankingMode,
    TesseractTrellisResult,
};

// Re-export Chromobius decoder when feature is enabled
#[cfg(feature = "chromobius")]
pub use pecos_chromobius::{
    ChromobiusConfig, ChromobiusDecoder, ChromobiusError,
    DecodingResult as ChromobiusDecodingResult,
};

// Re-export UF decoder when feature is enabled
#[cfg(feature = "uf")]
pub use pecos_uf_decoder::{
    AStarConfig, AStarDecoder, BeamSearchConfig, BeamSearchWindowedDecoder, BeamWindowConfig,
    BpSchedule as UfBpSchedule, BpUfConfig, BpUfDecoder, CssUfDecoder, QubitEdgeMapping,
    StreamingWindowedDecoder, UfDecoder, UfDecoderConfig, WindowedConfig,
    WindowedLogicalSubgraphDecoder,
};

// Re-export Relay BP decoder when feature is enabled
#[cfg(feature = "relay-bp")]
pub use pecos_relay_bp::{
    DEFAULT_GAMMA0 as RELAY_BP_DEFAULT_GAMMA0, DecodingResult as RelayBpDecodingResult,
    MinSumBpBuilder, MinSumBpDecoder, MinSumConfig, RelayBpBuilder, RelayBpDecoder, RelayBpError,
    RelayConfig, StoppingCriterion,
};
