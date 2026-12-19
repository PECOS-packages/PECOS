//! Error types for Fusion Blossom decoder

use thiserror::Error;

/// Error type for Fusion Blossom operations
#[derive(Error, Debug)]
pub enum FusionBlossomError {
    /// Malformed DEM text, preserving the shared grammar error.
    #[error("{0}")]
    DemSyntax(#[source] pecos_decoder_core::DecoderError),
    /// Configuration error
    #[error("Configuration error: {0}")]
    Configuration(String),

    /// Invalid graph structure
    #[error("Invalid graph: {0}")]
    InvalidGraph(String),

    /// Decoding failed
    #[error("Decoding failed: {0}")]
    DecodingFailed(String),

    /// Invalid syndrome pattern
    #[error("Invalid syndrome pattern: {0}")]
    InvalidSyndrome(String),

    /// An odd number of defects in a boundaryless component prevents matching.
    #[error("Invalid syndrome pattern: {}", no_matching_message(.detectors))]
    NoMatching {
        /// All fired detectors in the failing component, sorted in ascending order.
        detectors: Vec<usize>,
    },

    /// Syndrome length differs from the decoder's node count
    #[error("Invalid input dimensions: expected {expected}, got {actual}")]
    InvalidDimensions { expected: usize, actual: usize },

    /// Invalid check matrix
    #[error("Invalid check matrix: {0}")]
    InvalidCheckMatrix(String),

    /// Internal failure in shared decoder machinery, not caused by caller input
    #[error("Internal error: {0}")]
    Internal(String),
}

/// Result type for Fusion Blossom operations
pub type Result<T> = std::result::Result<T, FusionBlossomError>;

/// Render a sorted detector list for an error message, keeping the first 10 entries.
pub(crate) fn format_detector_list(detectors: &[usize]) -> String {
    if detectors.len() > 10 {
        format!(
            "{:?} (first 10 of {} total)",
            &detectors[..10],
            detectors.len()
        )
    } else {
        format!("{detectors:?}")
    }
}

/// Explain why no matching exists for the fired detectors of one boundaryless component.
fn no_matching_message(detectors: &[usize]) -> String {
    format!(
        "syndrome has an odd number of detection events in a connected part of the \
         matching graph with no boundary edge, so no matching exists; fired detectors: \
         {}. Either the syndrome does not match the decoding graph, or the \
         graph is missing boundary edges",
        format_detector_list(detectors)
    )
}

impl From<pecos_decoder_core::DecoderError> for FusionBlossomError {
    fn from(error: pecos_decoder_core::DecoderError) -> Self {
        use pecos_decoder_core::DecoderError;
        match error {
            DecoderError::Shot { source, .. } => Self::from(*source),
            DecoderError::InvalidDemSyntax(_) => Self::DemSyntax(error),
            // Keep the message as is: converting back adds the category prefix again.
            DecoderError::InvalidConfiguration(message) => Self::Configuration(message),
            DecoderError::BackendUnavailable { .. } => Self::Configuration(error.to_string()),
            DecoderError::InvalidGraph(_)
            | DecoderError::InvalidNodeIndex { .. }
            | DecoderError::InvalidEdge(_) => Self::InvalidGraph(error.to_string()),
            DecoderError::InvalidDimensions { expected, actual } => {
                Self::InvalidDimensions { expected, actual }
            }
            DecoderError::BatchSizeMismatch { .. } | DecoderError::InvalidSyndrome(_) => {
                Self::InvalidSyndrome(error.to_string())
            }
            DecoderError::MatrixError(_) => Self::InvalidCheckMatrix(error.to_string()),
            DecoderError::DecodingFailed(_) | DecoderError::ConvergenceFailure { .. } => {
                Self::DecodingFailed(error.to_string())
            }
            DecoderError::InternalError(_)
            | DecoderError::FfiError(_)
            | DecoderError::NotImplemented(_)
            | DecoderError::IoError(_)
            | DecoderError::Other(_) => Self::Internal(error.to_string()),
        }
    }
}

/// Convert `FusionBlossomError` to `DecoderError`
impl From<FusionBlossomError> for pecos_decoder_core::DecoderError {
    fn from(e: FusionBlossomError) -> Self {
        match e {
            FusionBlossomError::DemSyntax(error) => error,
            FusionBlossomError::Configuration(msg) => {
                pecos_decoder_core::DecoderError::InvalidConfiguration(msg)
            }
            FusionBlossomError::InvalidGraph(msg) => {
                pecos_decoder_core::DecoderError::InvalidGraph(msg)
            }
            FusionBlossomError::DecodingFailed(msg) => {
                pecos_decoder_core::DecoderError::DecodingFailed(msg)
            }
            FusionBlossomError::InvalidSyndrome(msg) => {
                pecos_decoder_core::DecoderError::InvalidSyndrome(msg)
            }
            FusionBlossomError::NoMatching { detectors } => {
                pecos_decoder_core::DecoderError::InvalidSyndrome(no_matching_message(&detectors))
            }
            FusionBlossomError::InvalidDimensions { expected, actual } => {
                pecos_decoder_core::DecoderError::InvalidDimensions { expected, actual }
            }
            FusionBlossomError::InvalidCheckMatrix(msg) => {
                pecos_decoder_core::DecoderError::MatrixError(msg)
            }
            FusionBlossomError::Internal(msg) => {
                pecos_decoder_core::DecoderError::InternalError(msg)
            }
        }
    }
}
