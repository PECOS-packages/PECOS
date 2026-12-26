//! Core traits and utilities for PECOS decoders
//!
//! This crate defines the common traits and types that all decoder implementations
//! should use, enabling interoperability between different decoder types.
//!
//! # Structure
//!
//! - `errors` - Unified error types using thiserror
//! - `results` - Common result types and builders
//! - `config` - Configuration traits and validation utilities
//! - `matrix` - Common matrix types and check matrix traits
//! - `dem` - Detector error model traits and utilities

// Decoder prototypes expose public traits while the API is still stabilizing,
// and their metrics/index conversions intentionally cross integer and floating
// domains. Keep this list narrow: mechanical style lints are fixed in code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value
)]

pub mod adaptive;
pub mod advanced;
pub mod bp_matching;
pub mod clifford_frame;
pub mod config;
pub mod correlated_decoder;
pub mod correlated_reweighting;
pub mod correlation_table;
pub mod decode_budget;
pub mod dem;
pub mod dem_views;
pub mod ensemble;
pub mod erasure;
pub mod errors;
pub mod feasibility;
pub mod ghost_protocol;
pub mod graphlike_projection;
pub mod k_mwpm;
pub mod logical_algorithm;
pub mod logical_subgraph;
pub mod matrix;
pub mod multi_decoder;
pub mod obs_mask;
pub mod outcome;
pub mod pauli_frame;
pub mod perturbed;
pub mod preprocessor;
pub mod results;
pub mod streaming;
pub mod telemetry;
pub mod two_pass_decoder;
pub mod window;

use ndarray::ArrayView1;

// Re-export commonly used types
pub use advanced::{
    AdvancedDecoder, AdvancedDecodingResult, DecodingOptions, DecodingStats, DetailedDecoder,
    DynamicWeightDecoder, ErasureDecoder, MatchedEdge, MatchedPair,
};
pub use config::{
    BatchConfig, ConfigBuilder, DecoderConfig, DecodingMethod, PerformanceConfig, SolverType,
};
pub use dem::{
    CheckMatrixObservableDecoder, DemCheckMatrix, DemConfig, DemConfigBuilder, DemDecoder, DemInfo,
    DemMatchingGraph, DemSupport, DetectorCoord, MatchingEdge, parse_detector_coords,
};
pub use errors::{
    ConfigError, DecoderError, ErrorConvert, GraphError, MatrixError, check_syndrome_length,
};
pub use matrix::{CheckMatrixConfig, CheckMatrixDecoder, SparseCheckMatrix};
pub use results::{
    BatchDecodingResult, DecodingResultTrait, ResultBuilder, StandardDecodingResult,
};

/// Core trait that all decoders must implement
pub trait Decoder {
    /// The result type for this decoder
    type Result: DecodingResultTrait;

    /// The error type for this decoder
    type Error: std::error::Error + Send + Sync + 'static;

    /// Decode a syndrome or received vector
    ///
    /// The exact interpretation of the input depends on the decoder type
    /// and configuration. For LDPC decoders, this is typically a syndrome
    /// vector when using syndrome-based decoding.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The input dimensions don't match the decoder's expectations
    /// - The decoding process fails to converge
    /// - Internal decoder errors occur
    fn decode(&mut self, input: &ArrayView1<u8>) -> Result<Self::Result, Self::Error>;

    /// Prepared rules that `decode` checks syndrome inputs against. Both
    /// `check` and `first_violated_rule` report the same first violated rule
    /// that `decode` rejects the syndrome on.
    /// Support-reducing wrappers consult them only to explain a rejection.
    fn parity_rules(&self) -> Option<&feasibility::ParityRules> {
        None
    }

    /// Get the number of checks (rows in parity check matrix)
    fn check_count(&self) -> usize;

    /// Get the number of bits (columns in parity check matrix)
    fn bit_count(&self) -> usize;
}

/// Trait for decoders that support soft information (log-likelihood ratios)
pub trait SoftDecoder: Decoder {
    /// Decode using soft information (log-likelihood ratios)
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The LLR array dimensions don't match the decoder's expectations
    /// - The LLR values are invalid (e.g., NaN or Inf)
    /// - The soft decoding process fails
    fn decode_soft(&mut self, llrs: &ArrayView1<f64>) -> Result<Self::Result, Self::Error>;
}

/// Trait for quantum CSS code decoders
pub trait CssDecoder {
    /// The result type for this decoder
    type Result: DecodingResultTrait;

    /// The error type for this decoder
    type Error: std::error::Error + Send + Sync + 'static;

    /// Decode both X and Z syndromes for a CSS code
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Either syndrome has incorrect dimensions
    /// - The X or Z decoding fails
    /// - The decoder doesn't support CSS decoding
    fn decode_css(
        &mut self,
        x_syndrome: &ArrayView1<u8>,
        z_syndrome: &ArrayView1<u8>,
    ) -> Result<Self::Result, Self::Error>;

    /// Get the number of X checks
    fn x_check_count(&self) -> usize;

    /// Get the number of Z checks
    fn z_check_count(&self) -> usize;

    /// Get the number of qubits
    fn qubit_count(&self) -> usize;
}

/// Trait for decoders that support batch decoding
pub trait BatchDecoder: Decoder {
    /// Decode multiple inputs in a batch
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Any input has incorrect dimensions
    /// - Any individual decoding fails
    /// - The batch is too large for the decoder to handle
    fn decode_batch(&mut self, inputs: &[ArrayView1<u8>])
    -> Result<Vec<Self::Result>, Self::Error>;
}

// ============================================================================
// Observable Decoder Trait (for sample+decode loops)
// ============================================================================

/// Minimal trait for decoders used in threshold estimation loops.
///
/// Takes a detection event syndrome (dense `&[u8]`), returns the predicted
/// observable flip mask. This is the only interface the sample+decode
/// orchestrator needs -- it doesn't care about decoder internals, weights,
/// convergence, or matched edges.
pub trait ObservableDecoder {
    /// Detector-syndrome width expected by this decoder, when known.
    ///
    /// Specification builders attach this metadata uniformly so execution
    /// layers can reject a mismatched batch before the first decode call.
    #[must_use]
    fn num_detectors(&self) -> Option<usize> {
        None
    }

    /// Decode a dense syndrome and return predicted observable flips as a wide
    /// [`ObsMask`](crate::obs_mask::ObsMask).
    ///
    /// Bit `i` of the mask is set if observable `i` is predicted to flip. This is
    /// the primitive every decoder implements; it carries one inline stack word
    /// for the common `<= 64`-observable case and spills to the heap only beyond,
    /// so more than 64 observables are supported with no truncation.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if decoding fails.
    fn decode_obs(&mut self, syndrome: &[u8]) -> Result<crate::obs_mask::ObsMask, DecoderError>;

    /// Decode with explicit recovery metadata. The default wraps `decode_obs`.
    ///
    /// # Errors
    /// Propagates decoder failures. Opt-in reporting may instead return no prediction.
    fn decode_outcome(
        &mut self,
        syndrome: &[u8],
    ) -> Result<crate::outcome::ObservableDecodeOutcome, DecoderError> {
        self.decode_obs(syndrome)
            .map(crate::outcome::ObservableDecodeOutcome::decoded)
    }

    /// Narrowing convenience over [`Self::decode_obs`]: the predicted observable
    /// flips packed into a `u64` (bit `i` = observable `i`).
    ///
    /// Errors (rather than truncating) if the decoder has more than 64
    /// observables; callers that may exceed 64 should use [`Self::decode_obs`].
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if decoding fails or the mask exceeds 64 observables.
    fn decode_to_observables(&mut self, syndrome: &[u8]) -> Result<u64, DecoderError> {
        self.decode_obs(syndrome)?.to_u64().ok_or_else(|| {
            DecoderError::InvalidConfiguration(
                "decoder has more than 64 observables; use decode_obs() for the wide mask".into(),
            )
        })
    }

    /// Batch decode: flat buffer of `num_shots × num_detectors` bytes.
    /// Returns one wide observable mask per shot.
    ///
    /// Default: loops over shots calling [`Self::decode_obs`].
    /// Override for decoders with native batch support (e.g. `PyMatching`).
    ///
    /// # Errors
    /// Returns [`DecoderError::Shot`] with the first failing shot and its source error.
    fn decode_batch_to_observables(
        &mut self,
        shots: &[u8],
        num_shots: usize,
        num_detectors: usize,
    ) -> Result<Vec<crate::obs_mask::ObsMask>, DecoderError> {
        let mut results = Vec::with_capacity(num_shots);
        for i in 0..num_shots {
            let syn = &shots[i * num_detectors..(i + 1) * num_detectors];
            results.push(self.decode_obs(syn).map_err(|source| DecoderError::Shot {
                shot: i,
                source: Box::new(source),
            })?);
        }
        Ok(results)
    }
}

/// Complete correction in the edge order established by a commit-window builder.
pub trait EdgeDecoder {
    /// Return every selected window-local edge, including any preprocessing.
    ///
    /// # Errors
    ///
    /// Returns an error when the syndrome cannot be decoded.
    fn decode_to_edges(&mut self, syndrome: &[u8]) -> Result<Vec<usize>, DecoderError>;
}

impl<D: EdgeDecoder + ?Sized> EdgeDecoder for Box<D> {
    fn decode_to_edges(&mut self, syndrome: &[u8]) -> Result<Vec<usize>, DecoderError> {
        (**self).decode_to_edges(syndrome)
    }
}

// ============================================================================
// Re-exports
// ============================================================================

/// Re-export common types
pub use ndarray;
pub use thiserror;
