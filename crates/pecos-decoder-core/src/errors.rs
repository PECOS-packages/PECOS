//! Unified error types for PECOS decoders
//!
//! This module provides common error types that all decoder implementations
//! can use, ensuring consistent error handling across the ecosystem.

use thiserror::Error;

/// Common error type for all decoder operations
#[derive(Error, Debug)]
pub enum DecoderError {
    /// A batch error retaining the failing shot and original error category.
    #[error("shot {shot}: {source}")]
    Shot {
        shot: usize,
        source: Box<DecoderError>,
    },

    /// Invalid input dimensions
    #[error("Invalid input dimensions: expected {expected}, got {actual}")]
    InvalidDimensions { expected: usize, actual: usize },

    /// Decoder failed to converge
    #[error("Decoder failed to converge after {iterations} iterations")]
    ConvergenceFailure { iterations: usize },

    /// Malformed detector-error-model text
    #[error("Invalid DEM syntax: {0}")]
    InvalidDemSyntax(String),

    /// Invalid configuration
    #[error("Invalid configuration: {0}")]
    InvalidConfiguration(String),

    /// Requested decoder backend was not compiled into this build
    #[error(
        "Decoder backend '{family}' is unavailable; enable the '{required_feature}' cargo feature"
    )]
    BackendUnavailable {
        family: &'static str,
        required_feature: &'static str,
    },

    /// Internal decoder error
    #[error("Internal decoder error: {0}")]
    InternalError(String),

    /// Invalid graph structure
    #[error("Invalid graph structure: {0}")]
    InvalidGraph(String),

    /// FFI error from C++ bindings
    #[error("FFI error: {0}")]
    FfiError(String),

    /// Matrix-related errors
    #[error("Matrix error: {0}")]
    MatrixError(String),

    /// Flat batch buffer holds the wrong number of bytes
    #[error("Batch buffer size mismatch: expected {expected} bytes, got {actual}")]
    BatchSizeMismatch { expected: usize, actual: usize },

    /// Invalid syndrome
    #[error("Invalid syndrome: {0}")]
    InvalidSyndrome(String),

    /// Invalid node index
    #[error("Invalid node index {index}: must be < {max}")]
    InvalidNodeIndex { index: usize, max: usize },

    /// Invalid edge
    #[error("Invalid edge: {0}")]
    InvalidEdge(String),

    /// Decoding failure
    #[error("Decoding failed: {0}")]
    DecodingFailed(String),

    /// Not implemented
    #[error("Feature not implemented: {0}")]
    NotImplemented(String),

    /// I/O error
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    /// Other errors (for compatibility)
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl DecoderError {
    /// Translate a batch-local shot index into the caller's shot space.
    ///
    /// Errors without shot context are unchanged, and the source error is always
    /// kept. Callers that accept an offset check the last shot index up front;
    /// the index saturates rather than wrapping if one does not.
    #[must_use]
    pub fn rebase_shot(self, first_shot: usize) -> Self {
        match self {
            Self::Shot { shot, source } => Self::Shot {
                shot: first_shot.saturating_add(shot),
                source,
            },
            other => other,
        }
    }
}

/// Reject a dense syndrome whose length differs from the decoder's detector count.
///
/// # Errors
///
/// Returns [`DecoderError::InvalidDimensions`] if `actual != expected`.
pub fn check_syndrome_length(expected: usize, actual: usize) -> Result<()> {
    if actual != expected {
        return Err(DecoderError::InvalidDimensions { expected, actual });
    }
    Ok(())
}

/// Specialized error for matrix operations
#[derive(Error, Debug)]
pub enum MatrixError {
    /// Invalid dimensions
    #[error("Invalid matrix dimensions: {rows}x{cols}")]
    InvalidDimensions { rows: usize, cols: usize },

    /// Dimension mismatch
    #[error(
        "Matrix dimension mismatch: expected {expected_rows}x{expected_cols}, got {actual_rows}x{actual_cols}"
    )]
    DimensionMismatch {
        expected_rows: usize,
        expected_cols: usize,
        actual_rows: usize,
        actual_cols: usize,
    },

    /// Empty matrix
    #[error("Matrix cannot be empty")]
    EmptyMatrix,

    /// Invalid index
    #[error("Matrix index out of bounds: ({row}, {col}) for matrix of size {rows}x{cols}")]
    IndexOutOfBounds {
        row: usize,
        col: usize,
        rows: usize,
        cols: usize,
    },

    /// Singular matrix
    #[error("Matrix is singular or near-singular")]
    SingularMatrix,

    /// Invalid format
    #[error("Invalid matrix format: {0}")]
    InvalidFormat(String),
}

/// Specialized error for graph operations
#[derive(Error, Debug)]
pub enum GraphError {
    /// Invalid node
    #[error("Invalid node {node}: must be < {num_nodes}")]
    InvalidNode { node: usize, num_nodes: usize },

    /// Invalid edge
    #[error("Invalid edge from {from} to {to}")]
    InvalidEdge { from: usize, to: usize },

    /// Disconnected graph
    #[error("Graph is disconnected")]
    DisconnectedGraph,

    /// No path exists
    #[error("No path exists from node {from} to node {to}")]
    NoPath { from: usize, to: usize },

    /// Duplicate edge
    #[error("Duplicate edge from {from} to {to}")]
    DuplicateEdge { from: usize, to: usize },

    /// Invalid weight
    #[error("Invalid edge weight: {weight}")]
    InvalidWeight { weight: f64 },
}

/// Specialized error for configuration
#[derive(Error, Debug)]
pub enum ConfigError {
    /// Missing required field
    #[error("Missing required configuration field: {0}")]
    MissingField(String),

    /// Invalid value
    #[error("Invalid value for {field}: {value}")]
    InvalidValue { field: String, value: String },

    /// Out of range
    #[error("Value {value} for {field} is out of range [{min}, {max}]")]
    OutOfRange {
        field: String,
        value: String,
        min: String,
        max: String,
    },

    /// Incompatible options
    #[error("Incompatible configuration options: {0}")]
    IncompatibleOptions(String),
}

/// Result type alias using `DecoderError`
pub type Result<T> = std::result::Result<T, DecoderError>;

/// Convert specialized errors to general `DecoderError`
impl From<MatrixError> for DecoderError {
    fn from(err: MatrixError) -> Self {
        DecoderError::MatrixError(err.to_string())
    }
}

impl From<GraphError> for DecoderError {
    fn from(err: GraphError) -> Self {
        DecoderError::InvalidGraph(err.to_string())
    }
}

impl From<ConfigError> for DecoderError {
    fn from(err: ConfigError) -> Self {
        DecoderError::InvalidConfiguration(err.to_string())
    }
}

/// Extension trait for converting between error types
pub trait ErrorConvert {
    /// Convert to `DecoderError`
    fn to_decoder_error(self) -> DecoderError;
}

impl<E: std::error::Error + Send + Sync + 'static> ErrorConvert for E {
    fn to_decoder_error(self) -> DecoderError {
        DecoderError::Other(anyhow::Error::new(self))
    }
}

/// Reject fired detectors with no incident mechanism in the decoder's search structure.
///
/// `unflippable` must be sorted by detector index. Missing syndrome bytes are
/// ignored; nonzero bytes are fired.
///
/// # Errors
/// Returns [`DecoderError::InvalidSyndrome`] naming the first unflippable
/// detector that fired and the total number of such fired detectors.
pub fn check_unflippable_detectors(unflippable: &[usize], syndrome: &[u8]) -> Result<()> {
    match unflippable_detector_message(unflippable, |d| syndrome.get(d).is_some_and(|&v| v != 0)) {
        Some(message) => Err(DecoderError::InvalidSyndrome(message)),
        None => Ok(()),
    }
}

/// Describe fired detectors with no incident mechanism in the decoder's model.
///
/// Returns `None` when none fired. `unflippable` must be sorted by detector
/// index; `is_fired` reads the caller's dense or packed syndrome at that index.
#[must_use]
pub fn unflippable_detector_message(
    unflippable: &[usize],
    is_fired: impl Fn(usize) -> bool,
) -> Option<String> {
    let mut fired = unflippable
        .iter()
        .copied()
        .filter(|&detector| is_fired(detector));
    if let Some(detector) = fired.next() {
        let count = 1 + fired.count();
        let noun = if count == 1 { "detector" } else { "detectors" };
        return Some(format!(
            "detector {detector} fired but no error mechanism in the decoder's model can flip it \
             ({count} unflippable {noun} fired); the shot came from a different model, or a projection (such as irreducible=drop or a logical-subgraph projection) removed every mechanism that flips it"
        ));
    }
    None
}

/// Describe a parity violation using the received syndrome's detector indices.
#[must_use]
pub fn parity_rule_message(set_detectors: &[usize], rule_size: usize) -> String {
    let mut detectors = set_detectors.to_vec();
    detectors.sort_unstable();
    let mut shown = detectors
        .iter()
        .take(10)
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if detectors.len() > 10 {
        shown.push_str(", ...");
    }
    let (noun, verb) = if detectors.len() == 1 {
        ("detector", "is")
    } else {
        ("detectors", "are")
    };
    format!(
        "no combination of error mechanisms in the decoder's model produces this syndrome: {noun} {shown} {verb} set in the syndrome the decoder received, inside a set of {rule_size} detectors that must have even parity; the shot came from a different model, or a projection (such as irreducible=drop or a logical-subgraph projection) removed the mechanisms that would explain it"
    )
}
