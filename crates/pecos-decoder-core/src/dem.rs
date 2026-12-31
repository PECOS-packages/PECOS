//! Common traits and types for Detector Error Model (DEM) based decoders
//!
//! This module provides standardized interfaces for decoders that work
//! with Stim's detector error model format.

pub mod grammar;

use crate::errors::{DecoderError, check_syndrome_length};
use crate::feasibility::ParityRules;
use grammar::{Kind, Target, index_u32, parse_line, target_indices, xor_indices};

pub(crate) fn dimension_count(max_index: Option<u32>, kind: &str) -> Result<usize, DecoderError> {
    max_index.map_or(Ok(0), |index| {
        let count = u64::from(index) + 1;
        usize::try_from(count).map_err(|_| {
            DecoderError::InvalidConfiguration(format!(
                "{kind} count for index {index} does not fit usize on this platform"
            ))
        })
    })
}

/// Reject a DEM error mechanism whose own prior is above 0.5.
///
/// A matching edge's weight `ln((1 - p) / p)` is negative above 0.5, so a
/// mechanism that becomes a matching edge must have a prior of at most 0.5, as
/// upstream `PyMatching` requires of each instruction. Matching graphs and commit
/// windows check every mechanism with a one- or two-detector component;
/// logical-subgraph extraction checks every mechanism with a positive prior and a
/// detector, before projection, so the result does not depend on the membership.
/// The check runs per mechanism, before parallel mechanisms are merged or
/// correlated components cancel, so it also rejects parallel mechanisms whose
/// independent combination falls back below 0.5.
pub(crate) fn check_matching_prior(probability: f64) -> Result<(), DecoderError> {
    if probability > 0.5 {
        return Err(DecoderError::InvalidConfiguration(format!(
            "DEM error probability {probability} is above 0.5, which gives a negative matching \
             weight; matching decoders accept only non-negative weights, so keep each error \
             mechanism's probability at most 0.5"
        )));
    }
    Ok(())
}

/// Trait for decoders that can be constructed from detector error models
pub trait DemDecoder: super::Decoder {
    /// Configuration type for DEM construction
    type DemConfig: Default;

    /// Create decoder from a DEM string
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if:
    /// - The DEM string is malformed or invalid
    /// - The detector/observable indices are out of bounds
    /// - The decoder cannot be constructed from the given DEM
    fn from_dem(dem: &str) -> Result<Self, DecoderError>
    where
        Self: Sized,
    {
        Self::from_dem_with_config(dem, Default::default())
    }

    /// Create decoder from a DEM string with configuration
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if:
    /// - The DEM string is malformed or invalid
    /// - The configuration is invalid
    /// - The decoder cannot be constructed with the given parameters
    fn from_dem_with_config(dem: &str, config: Self::DemConfig) -> Result<Self, DecoderError>
    where
        Self: Sized;

    /// Create decoder from a DEM file
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if:
    /// - The file cannot be read (I/O error)
    /// - The file contents are not valid DEM format
    /// - The decoder cannot be constructed from the DEM
    fn from_dem_file(path: &str) -> Result<Self, DecoderError>
    where
        Self: Sized,
    {
        let dem = std::fs::read_to_string(path).map_err(DecoderError::IoError)?;
        Self::from_dem(&dem)
    }

    /// Create decoder from a DEM file with configuration
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if:
    /// - The file cannot be read (I/O error)
    /// - The file contents are not valid DEM format
    /// - The configuration is invalid
    /// - The decoder cannot be constructed with the given parameters
    fn from_dem_file_with_config(path: &str, config: Self::DemConfig) -> Result<Self, DecoderError>
    where
        Self: Sized,
    {
        let dem = std::fs::read_to_string(path).map_err(DecoderError::IoError)?;
        Self::from_dem_with_config(&dem, config)
    }

    /// Get the number of detectors in the model
    fn detector_count(&self) -> usize;

    /// Get the number of observables in the model
    fn observable_count(&self) -> usize;
}

/// Common configuration for DEM-based decoders
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DemConfig {
    /// Random seed for deterministic behavior
    pub seed: Option<u64>,
    /// Whether to use a compressed representation
    pub compressed: bool,
    /// Custom detector coordinates (if any)
    pub detector_coordinates: Option<Vec<Vec<f64>>>,
    /// Maximum number of errors to consider per detector
    pub max_errors_per_detector: Option<usize>,
}

/// Utilities for working with detector error models
pub mod utils {
    use super::DecoderError;

    /// Parse basic DEM metadata without full parsing
    ///
    /// Returns (`detector_count`, `observable_count`)
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if the DEM format is invalid
    pub fn parse_dem_metadata(dem: &str) -> Result<(usize, usize), DecoderError> {
        let mut num_detectors = 0usize;
        let mut num_observables = 0usize;
        for line in dem.lines() {
            let Some(instruction) = super::parse_line(line)? else {
                continue;
            };
            instruction.require_flat("parse_dem_metadata")?;
            for target in instruction.targets {
                let (index, maximum, kind) = match target {
                    super::Target::Detector(id) => (id, &mut num_detectors, "detector"),
                    super::Target::Observable(id) => (id, &mut num_observables, "observable"),
                    _ => continue,
                };
                let count = usize::try_from(index)
                    .ok()
                    .and_then(|id| id.checked_add(1))
                    .ok_or_else(|| {
                        super::grammar::index_overflow(index, kind, (usize::MAX - 1) as u64)
                    })?;
                *maximum = (*maximum).max(count);
            }
        }
        Ok((num_detectors, num_observables))
    }

    /// Validate DEM format
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if:
    /// - The DEM contains invalid commands or syntax
    /// - Detector/observable indices are invalid
    pub fn validate_dem(dem: &str) -> Result<(), DecoderError> {
        for line in dem.lines() {
            if let Some(instruction) = super::parse_line(line)? {
                instruction.require_flat("validate_dem")?;
            }
        }

        Ok(())
    }
}

/// Sparse parse of a DEM: the error mechanisms plus detector coordinates,
/// without the dense matrices of [`DemCheckMatrix`].
///
/// Each `error(p) ...` line becomes one `(probability, detector_ids,
/// observable_ids)` entry. Targets are XOR-combined across all components and
/// sorted ascending. `detector(x, y, t) D_i` declarations are collected into
/// `detector_coords`.
///
/// Parsing runs once at decoder construction (never in a decode hot loop), so
/// this is plain line-based parsing — a byte-level variant was profiled and
/// gave no measurable speedup over this.
///
/// # Example
///
/// ```
/// use pecos_decoder_core::dem::SparseDem;
///
/// let dem = "detector(1, 0, 0) D0\nerror(0.01) D0 D1 L0\nerror(0.02) D1";
/// let sdem = SparseDem::from_dem_str(dem).unwrap();
/// assert_eq!(sdem.num_detectors, 2);
/// assert_eq!(sdem.num_observables, 1);
/// assert_eq!(sdem.mechanisms.len(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct SparseDem {
    /// Per-mechanism: `(probability, detector_ids, observable_ids)`, with sorted effects.
    pub mechanisms: Vec<(f64, Vec<u32>, Vec<u32>)>,
    /// Detector id → coordinates (spatial + time), from `detector(...)` lines.
    pub detector_coords: std::collections::BTreeMap<usize, Vec<f64>>,
    /// Number of detectors: max detector id + 1, across both mechanisms and
    /// `detector(...)` declarations (0 if none).
    pub num_detectors: usize,
    /// Number of observables: max observable id + 1 (0 if none).
    pub num_observables: usize,
}

impl SparseDem {
    /// Convert an already validated structured model without a text round trip.
    #[must_use]
    pub fn from_structured_dem(dem: &crate::window::StructuredDem) -> Self {
        let mechanisms = dem
            .errors
            .iter()
            .map(|error| {
                (
                    error.probability,
                    xor_indices(
                        error
                            .components
                            .iter()
                            .flat_map(|part| part.detectors.iter().copied()),
                    ),
                    xor_indices(
                        error
                            .components
                            .iter()
                            .flat_map(|part| part.observables.iter().copied()),
                    ),
                )
            })
            .collect();
        let detector_coords = dem
            .detector_coords
            .iter()
            .enumerate()
            .filter_map(|(detector, coords)| {
                coords.as_ref().map(|coords| (detector, coords.clone()))
            })
            .collect();
        Self {
            mechanisms,
            detector_coords,
            num_detectors: dem.num_detectors,
            num_observables: dem.num_observables,
        }
    }

    /// Parse a DEM string into its sparse mechanism + coordinate form.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if an `error(...)` line is malformed.
    pub fn from_dem_str(dem: &str) -> Result<Self, DecoderError> {
        let mut mechanisms: Vec<(f64, Vec<u32>, Vec<u32>)> = Vec::new();
        let mut detector_coords = std::collections::BTreeMap::new();
        let mut max_detector: Option<u32> = None;
        let mut max_observable: Option<u32> = None;

        for line in dem.lines() {
            let Some(instruction) = parse_line(line)? else {
                continue;
            };
            instruction.require_flat("SparseDem")?;
            let (written_detectors, written_observables) = target_indices(&instruction.targets)?;
            for &id in &written_detectors {
                max_detector = Some(max_detector.map_or(id, |old| old.max(id)));
            }
            for &id in &written_observables {
                max_observable = Some(max_observable.map_or(id, |old| old.max(id)));
            }
            match instruction.kind {
                Kind::Error => {
                    let (detectors, observables) = instruction.effect()?;
                    mechanisms.push((instruction.args[0], detectors, observables));
                }
                Kind::Detector if !instruction.args.is_empty() => {
                    detector_coords.insert(written_detectors[0] as usize, instruction.args);
                }
                _ => {}
            }
        }

        Ok(Self {
            mechanisms,
            detector_coords,
            num_detectors: dimension_count(max_detector, "detector")?,
            num_observables: dimension_count(max_observable, "observable")?,
        })
    }
}

/// Check matrix representation extracted from a Detector Error Model.
///
/// Converts a DEM string into the matrices needed by check-matrix-based
/// decoders (BP+OSD, `UnionFind`, `RelayBP`, etc.):
///
/// - **`check_matrix`** `H[d][m]`: 1 if error mechanism `m` flips detector `d`
/// - **`observable_matrix`** `L[o][m]`: 1 if mechanism `m` flips observable `o`
/// - **`error_priors`** `p[m]`: probability of mechanism `m`
///
/// # Example
///
/// ```
/// use pecos_decoder_core::dem::DemCheckMatrix;
///
/// let dem = "error(0.01) D0 D1 L0\nerror(0.02) D1 D2";
/// let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();
/// assert_eq!(dcm.num_detectors, 3);
/// assert_eq!(dcm.num_observables, 1);
/// assert_eq!(dcm.num_mechanisms, 2);
/// assert_eq!(dcm.error_priors, vec![0.01, 0.02]);
/// ```
#[derive(Debug, Clone)]
pub struct DemCheckMatrix {
    /// Check matrix: rows = detectors, columns = error mechanisms.
    pub check_matrix: ndarray::Array2<u8>,
    /// Observable matrix: rows = observables, columns = error mechanisms.
    pub observable_matrix: ndarray::Array2<u8>,
    /// Error probability per mechanism.
    pub error_priors: Vec<f64>,
    /// Number of detectors (rows of `check_matrix`).
    pub num_detectors: usize,
    /// Number of observables (rows of `observable_matrix`).
    pub num_observables: usize,
    /// Number of error mechanisms (columns of both matrices).
    pub num_mechanisms: usize,
}

/// Exact affine offset and impossible detector rows after DEM support reduction.
///
/// The default is empty and does not infer any constraints from a matrix.
#[derive(Debug, Clone, Default)]
pub struct DemSupport {
    /// One binary entry per detector when a certain column was folded; otherwise empty.
    syndrome_bias: Vec<u8>,
    /// XOR of the observable columns of certain mechanisms.
    observable_bias: crate::obs_mask::ObsMask,
    /// Sorted indices of detector rows with no uncertain error mechanism.
    dead_detectors: Vec<usize>,
}

impl DemSupport {
    /// Fixed detector flips, or an empty slice when no certain column was folded.
    #[must_use]
    pub fn syndrome_bias(&self) -> &[u8] {
        &self.syndrome_bias
    }

    /// Fixed observable flips from certain mechanisms.
    #[must_use]
    pub fn observable_bias(&self) -> &crate::obs_mask::ObsMask {
        &self.observable_bias
    }

    /// Sorted detector indices with no uncertain error mechanism.
    #[must_use]
    pub fn dead_detectors(&self) -> &[usize] {
        &self.dead_detectors
    }

    /// Validate bias length and dead-detector indices against the matrix width.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for inconsistent dimensions.
    pub fn validate_dimensions(&self, num_detectors: usize) -> Result<(), DecoderError> {
        if !self.syndrome_bias.is_empty() && self.syndrome_bias.len() != num_detectors {
            return Err(DecoderError::InvalidConfiguration(format!(
                "support bias length {} does not match matrix detector count {num_detectors}; attach the support returned by `reduce_support` for this matrix",
                self.syndrome_bias.len()
            )));
        }
        if let Some(&index) = self
            .dead_detectors
            .iter()
            .find(|&&index| index >= num_detectors)
        {
            return Err(DecoderError::InvalidConfiguration(format!(
                "support dead detector index {index} must be below matrix detector count {num_detectors}; attach the support returned by `reduce_support` for this matrix"
            )));
        }
        Ok(())
    }

    const BIAS_EXPLANATION: &str = ". The checked syndrome is the shot XOR the detector flips of the model's \
         certain (p=1) mechanisms. The shot may be inconsistent with mechanisms the \
         model marks certain. Check the DEM's p=1 lines.";

    /// Explain a reduced decoder's parity rejection when the bias caused it.
    /// Call only after `bias_syndrome` has validated and transformed the shot.
    ///
    /// # Panics
    /// Panics if `rules` index a detector beyond `syndrome`, which cannot happen
    /// when `rules` belong to the decoder that rejected this `syndrome`.
    #[must_use]
    pub fn explain_rejection(
        &self,
        mut error: DecoderError,
        syndrome: ndarray::ArrayView1<'_, u8>,
        rules: Option<&ParityRules>,
    ) -> DecoderError {
        if let DecoderError::InvalidSyndrome(message) = &mut error {
            self.append_bias_explanation(message, syndrome, rules);
        }
        error
    }

    /// Append an explanation to `message` only if the bias changed the parity
    /// of the first violated rule. Call only after `bias_syndrome` has transformed
    /// the shot, using the checked syndrome and the rejecting decoder's rules.
    ///
    /// # Panics
    /// Panics if `rules` index a detector beyond `syndrome`, which cannot happen
    /// when `rules` belong to the decoder that rejected this `syndrome`.
    pub fn append_bias_explanation(
        &self,
        message: &mut String,
        syndrome: ndarray::ArrayView1<'_, u8>,
        rules: Option<&ParityRules>,
    ) {
        // Inner decoders check untouched rows before checking parity. With a
        // matching support, `bias_syndrome` has already rejected any fired
        // untouched row, so this guard is defensive.
        if !self.syndrome_bias.is_empty()
            && let Some(rules) = rules
            && !rules.untouched().iter().any(|&d| syndrome[d] != 0)
            && let Some((_, members)) = rules.first_violated_rule(|d| syndrome[d] != 0)
            && members.fold(0, |parity, d| parity ^ self.syndrome_bias[d]) != 0
        {
            message.push_str(Self::BIAS_EXPLANATION);
        }
    }

    /// Validate caller input, apply the fixed syndrome bias, and reject dead rows.
    ///
    /// # Errors
    /// Returns `InvalidDimensions` for a wrong length and `InvalidSyndrome` for
    /// non-binary bytes or fired dead detectors (after applying the bias).
    /// Returns `InvalidConfiguration` for mismatched support dimensions, before
    /// indexing the syndrome.
    pub fn bias_syndrome(
        &self,
        syndrome: &mut [u8],
        num_detectors: usize,
    ) -> Result<(), DecoderError> {
        check_syndrome_length(num_detectors, syndrome.len())?;
        self.validate_dimensions(num_detectors)?;
        if let Some((index, value)) = syndrome.iter().enumerate().find(|(_, value)| **value > 1) {
            return Err(DecoderError::InvalidSyndrome(format!(
                "syndrome index {index} must be 0 or 1, got {value}"
            )));
        }
        for (value, bias) in syndrome.iter_mut().zip(&self.syndrome_bias) {
            *value ^= bias;
        }
        let mut fired = self
            .dead_detectors
            .iter()
            .copied()
            .filter(|&index| syndrome[index] != 0);
        if let Some(index) = fired.next() {
            let mut count = 1_usize;
            let mut bias_involved = self.syndrome_bias.get(index) == Some(&1);
            for d in fired {
                count += 1;
                bias_involved |= self.syndrome_bias.get(d) == Some(&1);
            }
            let noun = if count == 1 { "detector" } else { "detectors" };
            let mut message = format!(
                "detector {index} fired but no uncertain error mechanism can flip it ({count} dead {noun} fired)"
            );
            if bias_involved {
                message.push_str(Self::BIAS_EXPLANATION);
            }
            return Err(DecoderError::InvalidSyndrome(message));
        }
        Ok(())
    }
}

impl DemCheckMatrix {
    /// Merge mechanisms with identical detector AND observable columns.
    ///
    /// Probabilities are combined as independent XOR events, folded in input
    /// order. Columns remain in first-occurrence order, and singleton probabilities
    /// are preserved bit for bit. Lookup keys store only nonzero row indices;
    /// the input matrices are consumed, selecting only the surviving columns.
    #[must_use]
    pub fn merge_duplicate_symptoms(mut self) -> Self {
        let mut positions = std::collections::HashMap::new();
        let mut representatives = Vec::new();
        let mut priors = Vec::new();
        for (column, &probability) in self.error_priors.iter().enumerate() {
            // Row iteration gives sorted sparse supports without narrowing indices.
            let detectors: Vec<usize> = self
                .check_matrix
                .column(column)
                .indexed_iter()
                .filter_map(|(row, &value)| (value != 0).then_some(row))
                .collect();
            let observables: Vec<usize> = self
                .observable_matrix
                .column(column)
                .indexed_iter()
                .filter_map(|(row, &value)| (value != 0).then_some(row))
                .collect();
            let key = (detectors, observables);
            match positions.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let position = *entry.get();
                    priors[position] =
                        crate::correlation_table::bernoulli_xor(priors[position], probability);
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(representatives.len());
                    representatives.push(column);
                    priors.push(probability);
                }
            }
        }
        // Release lookup storage before allocating a selected matrix. Replacing
        // each matrix immediately also releases its original dense allocation.
        drop(positions);
        if representatives.len() != self.num_mechanisms {
            self.check_matrix = self.check_matrix.select(ndarray::Axis(1), &representatives);
            self.observable_matrix = self
                .observable_matrix
                .select(ndarray::Axis(1), &representatives);
            self.error_priors = priors;
            self.num_mechanisms = representatives.len();
        }
        self
    }

    /// Remove probability-zero and probability-one columns exactly.
    ///
    /// Consumes the matrix without changing detector or observable row indices.
    /// Certain columns contribute to both biases; impossible columns (including
    /// negative zero) contribute to neither. Call after any override and merging.
    /// Priors must already be validated to [0, 1]; this method uses `<= 0.0`
    /// and `>= 1.0` to identify impossible and certain mechanisms.
    #[must_use]
    pub fn reduce_support(mut self) -> (Self, DemSupport) {
        let mut support = DemSupport::default();
        let mut retained = Vec::new();
        for (column, &probability) in self.error_priors.iter().enumerate() {
            if probability <= 0.0 {
                continue;
            }
            if probability >= 1.0 {
                if support.syndrome_bias.is_empty() {
                    support.syndrome_bias.resize(self.num_detectors, 0);
                }
                for (row, &value) in self.check_matrix.column(column).indexed_iter() {
                    // Entries are 0/1 in DEM-built matrices; treat any nonzero entry as 1.
                    support.syndrome_bias[row] ^= u8::from(value != 0);
                }
                for (row, &value) in self.observable_matrix.column(column).indexed_iter() {
                    if value != 0 {
                        support.observable_bias.toggle(row);
                    }
                }
            } else {
                retained.push(column);
            }
        }
        if retained.len() != self.num_mechanisms {
            self.check_matrix = self.check_matrix.select(ndarray::Axis(1), &retained);
            self.observable_matrix = self.observable_matrix.select(ndarray::Axis(1), &retained);
            self.error_priors = retained
                .iter()
                .map(|&column| self.error_priors[column])
                .collect();
            self.num_mechanisms = retained.len();
        }
        support.dead_detectors = self
            .check_matrix
            .outer_iter()
            .enumerate()
            .filter_map(|(row, values)| values.iter().all(|&value| value == 0).then_some(row))
            .collect();
        (self, support)
    }

    /// Require at least one mechanism before constructing a reduced decoder kernel.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` when support reduction removed every column
    /// or the original DEM contained no mechanisms.
    pub fn ensure_nonempty_support(&self) -> Result<(), DecoderError> {
        if self.num_mechanisms == 0 {
            return Err(DecoderError::InvalidConfiguration(
                "no uncertain error mechanism remains after support reduction. The model has no \
                 mechanisms or all effective probabilities are 0 or 1. Provide at least one \
                 mechanism with 0 < p < 1 after any error_rate override."
                    .into(),
            ));
        }
        Ok(())
    }

    /// Parse a DEM string into check matrix form.
    ///
    /// Each `error(p) D_i D_j ... L_k ...` line becomes one column in the
    /// check matrix (for the D entries) and one column in the observable
    /// matrix (for the L entries). Targets across all components are combined
    /// by XOR.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if the DEM string is malformed.
    pub fn from_dem_str(dem: &str) -> Result<Self, DecoderError> {
        let sparse = SparseDem::from_dem_str(dem)?;
        let num_detectors = sparse.num_detectors;
        let num_observables = sparse.num_observables;
        let mechanisms = sparse.mechanisms;
        let num_mechanisms = mechanisms.len();

        // Build matrices.
        let mut check_matrix = ndarray::Array2::<u8>::zeros((num_detectors, num_mechanisms));
        let mut observable_matrix = ndarray::Array2::<u8>::zeros((num_observables, num_mechanisms));
        let mut error_priors = Vec::with_capacity(num_mechanisms);

        for (col, (prob, detectors, observables)) in mechanisms.iter().enumerate() {
            error_priors.push(*prob);
            for &d in detectors {
                check_matrix[[d as usize, col]] = 1;
            }
            for &o in observables {
                observable_matrix[[o as usize, col]] = 1;
            }
        }

        Ok(Self {
            check_matrix,
            observable_matrix,
            error_priors,
            num_detectors,
            num_observables,
            num_mechanisms,
        })
    }

    /// Hyperedge matching decoders (MWPF, A* on the full DEM) pack observable
    /// flips into a `u64` (`1 << observable`), so they support at most 64
    /// observables. Returns an error (rather than letting construction
    /// overflow-panic on `1 << o` for `o >= 64`) if this DEM exceeds that,
    /// directing callers to a wide decoder.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidConfiguration`] if `num_observables > 64`.
    pub fn ensure_observables_fit_u64(&self) -> Result<(), DecoderError> {
        if self.num_observables > 64 {
            return Err(DecoderError::InvalidConfiguration(format!(
                "this matching decoder packs observables into a u64 and supports at most 64 \
                 observables, but the DEM has {}; use the 'pymatching' decoder or \
                 LogicalSubgraphDecoder for wider observable sets",
                self.num_observables
            )));
        }
        Ok(())
    }

    /// Compute the observable prediction from a correction vector.
    ///
    /// Given a binary correction vector (one entry per mechanism, from a
    /// check-matrix decoder), returns the observable mask as
    /// `observable_matrix @ correction (mod 2)`.
    #[must_use]
    pub fn observables_from_correction(&self, correction: &[u8]) -> Vec<u8> {
        let mut obs = vec![0u8; self.num_observables];
        for (o, row) in self.observable_matrix.rows().into_iter().enumerate() {
            let mut sum = 0u8;
            for (m, &val) in row.iter().enumerate() {
                if val != 0 && m < correction.len() && correction[m] != 0 {
                    sum ^= 1;
                }
            }
            obs[o] = sum;
        }
        obs
    }

    /// Pack observable predictions into a bitmask (u64).
    ///
    /// Bit `i` is set if observable `i` is predicted to flip.
    #[must_use]
    pub fn observables_mask_from_correction(&self, correction: &[u8]) -> u64 {
        let obs = self.observables_from_correction(correction);
        let mut mask = 0u64;
        for (i, &v) in obs.iter().enumerate() {
            if v != 0 {
                mask |= 1 << i;
            }
        }
        mask
    }

    /// Pack observable predictions into an [`ObsMask`](crate::obs_mask::ObsMask).
    ///
    /// Bit `i` is set if observable `i` is predicted to flip. Unlike
    /// [`Self::observables_mask_from_correction`], this supports more than 64
    /// observables without truncation or overflow.
    #[must_use]
    pub fn observables_obsmask_from_correction(
        &self,
        correction: &[u8],
    ) -> crate::obs_mask::ObsMask {
        let obs = self.observables_from_correction(correction);
        let mut mask = crate::obs_mask::ObsMask::new();
        for (i, &v) in obs.iter().enumerate() {
            if v != 0 {
                mask.set(i);
            }
        }
        mask
    }
}

/// An edge in a matching graph extracted from a DEM.
#[derive(Debug, Clone)]
pub struct MatchingEdge {
    /// First detector node (always present).
    pub node1: u32,
    /// Second detector node, or `None` for a boundary edge.
    pub node2: Option<u32>,
    /// Weight for MWPM: `ln((1-p) / p)`.
    pub weight: f64,
    /// Observable indices flipped by this error.
    pub observables: Vec<u32>,
    /// Original error probability.
    pub probability: f64,
    /// Fault mechanism ID (DEM line number). Components from the same
    /// decomposed mechanism share the same `fault_id`.
    pub fault_id: usize,
}

/// Matching graph representation extracted from a Detector Error Model.
///
/// Parses a DEM into edges suitable for MWPM decoders (`PyMatching`, Fusion
/// Blossom). Each graphlike error mechanism (1-2 detectors) becomes one edge.
/// Decomposed mechanisms (`D0 ^ D1`) are split into their components.
/// Shared detector endpoints cancel by parity within each mechanism.
/// Hyperedges (3+ detectors after resolution) are silently skipped and only
/// counted in `skipped_hyperedges`; callers that cannot represent them must
/// check that count and reject the model.
///
/// # Example
///
/// ```
/// use pecos_decoder_core::dem::DemMatchingGraph;
///
/// let dem = "error(0.01) D0 D1 L0\nerror(0.02) D1";
/// let graph = DemMatchingGraph::from_dem_str(dem).unwrap();
/// assert_eq!(graph.edges.len(), 2);
/// assert_eq!(graph.num_detectors, 2);
/// ```
#[derive(Debug, Clone)]
pub struct DemMatchingGraph {
    /// Edges in the matching graph.
    pub edges: Vec<MatchingEdge>,
    /// Number of detectors (max detector ID + 1).
    pub num_detectors: usize,
    /// Number of observables (max observable ID + 1).
    pub num_observables: usize,
    /// Number of hyperedges skipped (3+ detectors).
    pub skipped_hyperedges: usize,
    /// Detector coordinates (from `detector(x,y,t) D_i` declarations).
    /// Indexed by detector ID. Empty if no detector declarations in DEM.
    pub detector_coords: Vec<Option<Vec<f64>>>,
}

impl DemMatchingGraph {
    /// Parse a DEM string into a matching graph.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError`] if the DEM string is malformed, or
    /// [`DecoderError::InvalidConfiguration`] if a mechanism with a one- or
    /// two-detector component has a prior above 0.5. Each mechanism's own prior
    /// is checked, before parallel mechanisms are merged or components cancel.
    pub fn from_dem_str(dem: &str) -> Result<Self, DecoderError> {
        let mut edges = Vec::new();
        let mut max_detector: Option<u32> = None;
        let mut max_observable: Option<u32> = None;
        let mut skipped = 0usize;
        let mut coords = Vec::new();
        let mut fault_id = 0usize;

        for line in dem.lines() {
            let Some(instruction) = parse_line(line)? else {
                continue;
            };
            instruction.require_flat("DemMatchingGraph")?;
            let (detectors, observables) = target_indices(&instruction.targets)?;
            for &id in &detectors {
                max_detector = Some(max_detector.map_or(id, |old| old.max(id)));
            }
            for id in observables {
                max_observable = Some(max_observable.map_or(id, |old| old.max(id)));
            }
            if instruction.kind == Kind::Detector && !instruction.args.is_empty() {
                coords.push(DetectorCoord {
                    id: detectors[0],
                    coords: instruction.args,
                });
                continue;
            }
            if instruction.kind != Kind::Error {
                continue;
            }
            let current_fault_id = fault_id;
            fault_id += 1;
            let probability = instruction.args[0];
            if probability <= 0.0 {
                continue;
            }
            // The instruction-level check keeps cancelled hyperedges out of skipped_hyperedges.
            if xor_indices(detectors).is_empty() {
                continue;
            }
            let weight = if probability < 1.0 {
                ((1.0 - probability) / probability).ln()
            } else {
                0.0
            };
            // Written targets determine dimensions; components determine graph edges.
            for component in instruction.components() {
                let (mut detectors, mut observables) = target_indices(component)?;
                detectors.sort_unstable();
                observables.sort_unstable();

                match detectors.len() {
                    0 => {} // Pure observable error, skip
                    1 | 2 => {
                        check_matching_prior(probability)?;
                        edges.push(MatchingEdge {
                            node1: detectors[0],
                            node2: detectors.get(1).copied(), // None for a boundary edge
                            weight,
                            observables,
                            probability,
                            fault_id: current_fault_id,
                        });
                    }
                    _ => {
                        skipped += 1;
                    }
                }
            }
        }

        let num_detectors = dimension_count(max_detector, "detector")?;
        let num_observables = dimension_count(max_observable, "observable")?;

        let edges = Self::merge_parallel_edges(edges);

        let mut detector_coords = vec![None; num_detectors];
        for dc in coords {
            if (dc.id as usize) < num_detectors {
                detector_coords[dc.id as usize] = Some(dc.coords);
            }
        }

        Ok(Self {
            edges,
            num_detectors,
            num_observables,
            skipped_hyperedges: skipped,
            detector_coords,
        })
    }

    /// Matching decoders pack observable flips into a `u64` (`1 << observable`),
    /// so they support at most 64 observables. Returns an error (rather than
    /// letting construction overflow-panic on `1 << o` for `o >= 64`) if this
    /// graph exceeds that, directing callers to a wide decoder.
    ///
    /// Call this at the start of any matching-decoder construction that enters
    /// the `1 << o` packing loop, on untrusted DEM input.
    ///
    /// # Errors
    ///
    /// Returns [`DecoderError::InvalidConfiguration`] if `num_observables > 64`.
    pub fn ensure_observables_fit_u64(&self) -> Result<(), DecoderError> {
        if self.num_observables > 64 {
            return Err(DecoderError::InvalidConfiguration(format!(
                "this matching decoder packs observables into a u64 and supports at most 64 \
                 observables, but the DEM has {}; use the 'pymatching' decoder or \
                 LogicalSubgraphDecoder for wider observable sets",
                self.num_observables
            )));
        }
        Ok(())
    }

    /// Merge edges with independent fault-ID-aware probability combination.
    ///
    /// Components from the same fault mechanism (same `fault_id`) that land on
    /// the same edge pair cancel in pairs as part of one correlated event.
    /// Components from different fault mechanisms (different `fault_id`) are
    /// combined using: `p_combined = p_a*(1-p_b) + p_b*(1-p_a)`.
    ///
    /// This matches `PyMatching`'s "independent" merge strategy with fault ID tracking.
    pub(crate) fn merge_parallel_edges(edges: Vec<MatchingEdge>) -> Vec<MatchingEdge> {
        Self::merge_independent_edges(Self::fold_correlated_edges(edges))
    }

    /// Cancel correlated edges before independent faults are merged.
    pub(crate) fn fold_correlated_edges(edges: Vec<MatchingEdge>) -> Vec<MatchingEdge> {
        use std::collections::BTreeMap;

        type EdgeKey = (u32, Option<u32>);

        // Distinct components can share endpoints while differing in observables.
        // Projection can also give distinct global components the same local endpoints.
        let mut per_fault: BTreeMap<(EdgeKey, usize), (bool, MatchingEdge)> = BTreeMap::new();
        let mut fault_detectors: BTreeMap<usize, Vec<u32>> = BTreeMap::new();

        for edge in edges {
            let detectors = fault_detectors.entry(edge.fault_id).or_default();
            detectors.push(edge.node1);
            detectors.extend(edge.node2);
            let key = match edge.node2 {
                Some(n2) if edge.node1 > n2 => (n2, Some(edge.node1)),
                _ => (edge.node1, edge.node2),
            };
            let fault_key = (key, edge.fault_id);
            match per_fault.entry(fault_key) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let (parity, existing) = entry.get_mut();
                    *parity = !*parity;
                    existing.observables = xor_indices(
                        existing
                            .observables
                            .iter()
                            .chain(&edge.observables)
                            .copied(),
                    );
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert((
                        true,
                        MatchingEdge {
                            node1: key.0,
                            node2: key.1,
                            ..edge
                        },
                    ));
                }
            }
        }

        // commit_window needs this check after projecting components onto local detectors.
        let empty_faults: std::collections::BTreeSet<_> = fault_detectors
            .into_iter()
            .filter_map(|(fault_id, detectors)| {
                xor_indices(detectors).is_empty().then_some(fault_id)
            })
            .collect();

        per_fault
            .into_iter()
            .filter_map(|((_, fault_id), (parity, edge))| {
                (parity && !empty_faults.contains(&fault_id)).then_some(edge)
            })
            .collect()
    }

    /// Combine surviving edges from independent faults by endpoint pair.
    pub(crate) fn merge_independent_edges(edges: Vec<MatchingEdge>) -> Vec<MatchingEdge> {
        let mut merged: std::collections::BTreeMap<(u32, Option<u32>), MatchingEdge> =
            std::collections::BTreeMap::new();
        for edge in edges {
            let edge_key = (edge.node1, edge.node2);
            if let Some(existing) = merged.get_mut(&edge_key) {
                // Independent combination: p_ab = p_a*(1-p_b) + p_b*(1-p_a)
                let p_a = existing.probability;
                let p_b = edge.probability;
                let p_combined = p_a * (1.0 - p_b) + p_b * (1.0 - p_a);
                existing.probability = p_combined;
                existing.weight = if p_combined > 0.0 && p_combined < 1.0 {
                    ((1.0 - p_combined) / p_combined).ln()
                } else if p_combined >= 1.0 {
                    0.0
                } else {
                    1e6
                };

                // Keep the first edge's observables (matching PyMatching's
                // INDEPENDENT strategy). If observables differ between parallel
                // edges on the same node pair, the code has distance 2.
            } else {
                merged.insert(edge_key, edge);
            }
        }

        merged.into_values().collect()
    }
}

/// Generic wrapper that combines any [`Decoder`] with a [`DemCheckMatrix`]
/// to implement [`ObservableDecoder`], preserving errors convertible to [`DecoderError`].
///
/// This is the proper way to use check-matrix decoders (BP+OSD, `UnionFind`,
/// `RelayBP`, etc.) in a sample+decode loop. The wrapper:
/// 1. Validates syndrome length and binary values.
/// 2. Applies an explicitly attached syndrome bias and rejects fired dead detectors.
/// 3. Decodes and projects the correction through the observable matrix.
/// 4. Applies the explicitly attached observable bias.
///
/// `new` uses empty support state; only `with_support` attaches reduction state.
/// Single-shot, outcome and batch methods all use this validation and bias path.
///
/// # Example
///
/// ```
/// use ndarray::ArrayView1;
///
/// use pecos_decoder_core::{
///     CheckMatrixObservableDecoder, Decoder, DecoderError, DecodingResultTrait, DemCheckMatrix,
///     ObservableDecoder,
/// };
///
/// struct CorrectionResult {
///     correction: Vec<u8>,
/// }
///
/// impl DecodingResultTrait for CorrectionResult {
///     fn is_successful(&self) -> bool {
///         true
///     }
///
///     fn correction(&self) -> &[u8] {
///         &self.correction
///     }
/// }
///
/// struct FirstMechanismDecoder {
///     checks: usize,
///     bits: usize,
/// }
///
/// impl Decoder for FirstMechanismDecoder {
///     type Result = CorrectionResult;
///     type Error = DecoderError;
///
///     fn decode(&mut self, input: &ArrayView1<u8>) -> Result<Self::Result, Self::Error> {
///         assert_eq!(input.len(), self.checks);
///         let mut correction = vec![0; self.bits];
///         correction[0] = 1;
///         Ok(CorrectionResult { correction })
///     }
///
///     fn check_count(&self) -> usize {
///         self.checks
///     }
///
///     fn bit_count(&self) -> usize {
///         self.bits
///     }
/// }
///
/// let dem_str = "error(0.01) D0 L0\nerror(0.02) D0";
/// let dcm = DemCheckMatrix::from_dem_str(dem_str).unwrap();
/// let inner_decoder = FirstMechanismDecoder {
///     checks: dcm.num_detectors,
///     bits: dcm.num_mechanisms,
/// };
/// let mut decoder = CheckMatrixObservableDecoder::new(inner_decoder, dcm);
///
/// let mask = decoder.decode_to_observables(&[1]).unwrap();
/// assert_eq!(mask, 0b1);
/// ```
pub struct CheckMatrixObservableDecoder<D> {
    /// The inner check-matrix decoder.
    pub decoder: D,
    /// The DEM check matrix (holds observable matrix for prediction).
    pub dem: DemCheckMatrix,
    /// Reusable syndrome buffer (avoids per-shot ndarray allocation).
    syndrome_arr: ndarray::Array1<u8>,
    support: DemSupport,
}

impl<D> CheckMatrixObservableDecoder<D> {
    /// Create a wrapper without support biases or dead-detector constraints.
    /// All wrappers validate syndrome dimensions and binary values before decoding.
    pub fn new(decoder: D, dem: DemCheckMatrix) -> Self {
        let len = dem.num_detectors;
        Self {
            decoder,
            dem,
            syndrome_arr: ndarray::Array1::zeros(len),
            support: DemSupport::default(),
        }
    }

    /// Attach the explicit state returned by `DemCheckMatrix::reduce_support`.
    /// Single, outcome and batch decoding all apply these biases in `decode_obs`.
    ///
    /// # Errors
    /// Returns `InvalidConfiguration` for a non-empty bias of the wrong length
    /// or a dead detector outside the matrix's row count.
    pub fn with_support(mut self, support: DemSupport) -> Result<Self, DecoderError> {
        support.validate_dimensions(self.dem.num_detectors)?;
        self.support = support;
        Ok(self)
    }
}

impl<D> super::ObservableDecoder for CheckMatrixObservableDecoder<D>
where
    D: super::Decoder,
    D::Error: Into<DecoderError>,
{
    fn decode_obs(&mut self, syndrome: &[u8]) -> Result<crate::obs_mask::ObsMask, DecoderError> {
        use super::DecodingResultTrait;

        // Validate before XOR, including for wrappers constructed without reduction.
        check_syndrome_length(self.dem.num_detectors, syndrome.len())?;
        if self.syndrome_arr.len() != self.dem.num_detectors {
            self.syndrome_arr = ndarray::Array1::zeros(self.dem.num_detectors);
        }
        let buffer = self
            .syndrome_arr
            .as_slice_mut()
            .expect("the syndrome buffer is a freshly allocated or resized contiguous Array1");
        buffer.copy_from_slice(syndrome);
        self.support.bias_syndrome(buffer, self.dem.num_detectors)?;
        let result = self
            .decoder
            .decode(&self.syndrome_arr.view())
            .map_err(|error| {
                self.support.explain_rejection(
                    error.into(),
                    self.syndrome_arr.view(),
                    self.decoder.parity_rules(),
                )
            })?;

        let correction = result.correction();
        let mut observables = self.dem.observables_obsmask_from_correction(correction);
        observables ^= &self.support.observable_bias;
        Ok(observables)
    }
}

/// Detector coordinate parsed from a DEM `detector(x, y, t) D_i` line.
#[derive(Debug, Clone)]
pub struct DetectorCoord {
    /// Detector ID.
    pub id: u32,
    /// Coordinates (typically x, y, t for surface codes).
    pub coords: Vec<f64>,
}

/// Parse detector coordinates from a DEM string.
///
/// Returns a list of `DetectorCoord` for each `detector(...)` declaration.
///
/// # Errors
/// Returns an error for malformed instructions, unsupported loops, or index overflow.
pub fn parse_detector_coords(dem: &str) -> Result<Vec<DetectorCoord>, DecoderError> {
    let mut result = Vec::new();
    for line in dem.lines() {
        let Some(instruction) = parse_line(line)? else {
            continue;
        };
        instruction.require_flat("parse_detector_coords")?;
        if instruction.kind == Kind::Detector
            && !instruction.args.is_empty()
            && let Target::Detector(id) = instruction.targets[0]
        {
            result.push(DetectorCoord {
                id: index_u32(id, "detector")?,
                coords: instruction.args,
            });
        }
    }
    Ok(result)
}

/// Information about a detector error model
#[derive(Debug, Clone, PartialEq)]
pub struct DemInfo {
    /// Number of detectors
    pub detector_count: usize,
    /// Number of logical observables
    pub observable_count: usize,
    /// Number of error mechanisms
    pub error_count: usize,
    /// Detector coordinates (if specified)
    pub detector_coordinates: Option<Vec<Vec<f64>>>,
}

/// Builder pattern for DEM configuration
pub struct DemConfigBuilder {
    config: DemConfig,
}

impl DemConfigBuilder {
    /// Create a new builder
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: DemConfig::default(),
        }
    }

    /// Set the random seed
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        self.config.seed = Some(seed);
        self
    }

    /// Enable compression
    #[must_use]
    pub fn compressed(mut self, compressed: bool) -> Self {
        self.config.compressed = compressed;
        self
    }

    /// Set detector coordinates
    #[must_use]
    pub fn detector_coordinates(mut self, coords: Vec<Vec<f64>>) -> Self {
        self.config.detector_coordinates = Some(coords);
        self
    }

    /// Set maximum errors per detector
    #[must_use]
    pub fn max_errors_per_detector(mut self, max: usize) -> Self {
        self.config.max_errors_per_detector = Some(max);
        self
    }

    /// Build the configuration
    #[must_use]
    pub fn build(self) -> DemConfig {
        self.config
    }
}

impl Default for DemConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Red/green: merge only full symptoms, preserving first occurrence and XOR order.
    #[test]
    fn merge_duplicate_symptoms_groups_and_priors() {
        let dem = "error(0.1) D2 L1\nerror(0.2) D0\nerror(0.3) D2 L1\n\
                   error(0.4) D2 L0\nerror(0.2) D0\nerror(0.7) D2 L1";
        let original = DemCheckMatrix::from_dem_str(dem).unwrap();
        let merged = original.clone().merge_duplicate_symptoms();
        let representatives = [0, 1, 3];
        assert_eq!(merged.num_mechanisms, 3);
        assert_eq!(merged.num_detectors, 3);
        assert_eq!(merged.num_observables, 2);
        let pair = 0.1_f64 * (1.0 - 0.3) + 0.3 * (1.0 - 0.1);
        let triple = pair * (1.0 - 0.7) + 0.7 * (1.0 - pair);
        let equal = 0.2_f64 * (1.0 - 0.2) + 0.2 * (1.0 - 0.2);
        assert_eq!(
            merged
                .error_priors
                .iter()
                .map(|p| p.to_bits())
                .collect::<Vec<_>>(),
            [triple.to_bits(), equal.to_bits(), 0.4_f64.to_bits()]
        );
        for (column, &representative) in representatives.iter().enumerate() {
            assert_eq!(
                merged.check_matrix.column(column),
                original.check_matrix.column(representative)
            );
            assert_eq!(
                merged.observable_matrix.column(column),
                original.observable_matrix.column(representative)
            );
        }
    }

    // Compatibility: singleton priors are copied without floating-point arithmetic.
    #[test]
    fn merge_duplicate_symptoms_identity() {
        for dem in [
            "",
            "detector D2\nlogical_observable L3",
            "error(0) D0\nerror(1) D1 L0\nerror(0.123456789) D0 L0\nerror(0.5) L1",
        ] {
            let mut original = DemCheckMatrix::from_dem_str(dem).unwrap();
            if let Some(first) = original.error_priors.first_mut() {
                *first = -0.0;
            }
            let merged = original.clone().merge_duplicate_symptoms();
            assert_eq!(merged.check_matrix, original.check_matrix);
            assert_eq!(merged.observable_matrix, original.observable_matrix);
            assert_eq!(merged.num_detectors, original.num_detectors);
            assert_eq!(merged.num_observables, original.num_observables);
            assert_eq!(merged.num_mechanisms, original.num_mechanisms);
            assert_eq!(
                merged
                    .error_priors
                    .iter()
                    .map(|p| p.to_bits())
                    .collect::<Vec<_>>(),
                original
                    .error_priors
                    .iter()
                    .map(|p| p.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }

    // Red/green: zero-row matrices and detector-silent mechanisms still have symptoms.
    #[test]
    fn merge_duplicate_symptoms_empty_supports() {
        for dem in [
            "error(0.1)\nerror(0.2)",
            "error(0.1) L2\nerror(0.2) L2",
            "error(0.1) D2\nerror(0.2) D2",
        ] {
            let original = DemCheckMatrix::from_dem_str(dem).unwrap();
            let merged = original.merge_duplicate_symptoms();
            assert_eq!(merged.num_mechanisms, 1);
            assert_eq!(
                merged.error_priors[0].to_bits(),
                (0.1_f64 * 0.8 + 0.2 * 0.9).to_bits()
            );
        }
    }

    #[test]
    fn merged_graph_discards_detector_free_faults() {
        let edges = [
            (0, Some(1), 0),
            (1, Some(2), 0),
            (2, Some(0), 0),
            (0, None, 1),
        ]
        .into_iter()
        .map(|(node1, node2, fault_id)| MatchingEdge {
            node1,
            node2,
            weight: 0.0,
            observables: vec![],
            probability: 0.5,
            fault_id,
        })
        .collect();
        let edges = DemMatchingGraph::merge_parallel_edges(edges);
        assert_eq!(edges.len(), 1);
        assert_eq!(
            (edges[0].node1, edges[0].node2, edges[0].fault_id),
            (0, None, 1)
        );
    }

    #[test]
    fn test_dem_validation() {
        let valid_dem = r"
            error(0.01) D0
            error(0.01) D1 D2
            error(0.01) D0 L0
        ";
        assert!(utils::validate_dem(valid_dem).is_ok());

        let invalid_dem = r"
            invalid_command D0
        ";
        assert!(utils::validate_dem(invalid_dem).is_err());
    }

    #[test]
    fn test_dem_metadata_parsing() {
        let dem = r"
            error(0.01) D0
            error(0.01) D1 D2
            error(0.01) D3 L0
            error(0.01) D4 L1
        ";

        let (detectors, observables) = utils::parse_dem_metadata(dem).unwrap();
        assert_eq!(detectors, 5); // D0 through D4
        assert_eq!(observables, 2); // L0 and L1
    }

    #[test]
    fn test_logical_observable_declaration_counts() {
        // L1 has no flipping mechanism; Stim emits `logical_observable L1`.
        // All parsers must still count it so the trailing observable is not
        // silently dropped.
        let dem = "error(0.01) D0 L0\ndetector(0, 0, 0) D0\nlogical_observable L1\n";

        let sdem = SparseDem::from_dem_str(dem).unwrap();
        assert_eq!(sdem.num_observables, 2, "SparseDem must count L1");

        let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();
        assert_eq!(dcm.num_observables, 2, "DemCheckMatrix must count L1");

        let graph = DemMatchingGraph::from_dem_str(dem).unwrap();
        assert_eq!(graph.num_observables, 2, "DemMatchingGraph must count L1");

        let (_dets, obs) = utils::parse_dem_metadata(dem).unwrap();
        assert_eq!(obs, 2, "parse_dem_metadata must count L1");
    }

    #[test]
    fn test_parsers_count_declared_but_unreferenced_detectors() {
        // A detector declared via `detector(coords) Dk` but never referenced by
        // an error mechanism must still count (max declared id + 1). All four
        // parsers must agree; index-addressed buffers depend on it.
        let dem = "detector(0, 0, 0) D2\nlogical_observable L0\n";
        assert_eq!(SparseDem::from_dem_str(dem).unwrap().num_detectors, 3);
        assert_eq!(DemCheckMatrix::from_dem_str(dem).unwrap().num_detectors, 3);
        assert_eq!(
            DemMatchingGraph::from_dem_str(dem).unwrap().num_detectors,
            3
        );
        let (dets, _obs) = utils::parse_dem_metadata(dem).unwrap();
        assert_eq!(
            dets, 3,
            "parse_dem_metadata must count declared detector D2"
        );
    }

    #[test]
    fn test_parsers_count_bare_detector_declarations() {
        // Stim emits coordinate-less declarations as bare `detector Dk` (no
        // parentheses). All four parsers must count it like the parenthesized
        // form; three of them previously gated on `detector(` and dropped it.
        let dem = "error(0.01) D0 L0\ndetector D7\n";
        assert_eq!(SparseDem::from_dem_str(dem).unwrap().num_detectors, 8);
        assert_eq!(DemCheckMatrix::from_dem_str(dem).unwrap().num_detectors, 8);
        assert_eq!(
            DemMatchingGraph::from_dem_str(dem).unwrap().num_detectors,
            8
        );
        let (dets, _obs) = utils::parse_dem_metadata(dem).unwrap();
        assert_eq!(dets, 8, "parse_dem_metadata must count bare detector D7");
    }

    #[test]
    fn sparse_dem_max_u32_detector_index_is_platform_checked() {
        let dem = "error(0.01) D4294967295\n";
        let parsed = SparseDem::from_dem_str(dem);

        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(parsed.unwrap().num_detectors, 4_294_967_296);
            assert_eq!(utils::parse_dem_metadata(dem).unwrap().0, 4_294_967_296);
        }

        #[cfg(target_pointer_width = "32")]
        {
            // On 32-bit targets, the promoted u64 count reaches the fallible
            // usize::try_from branch instead of wrapping or panicking.
            let error = parsed.unwrap_err();
            assert!(matches!(error, DecoderError::InvalidConfiguration(_)));
            assert!(error.to_string().contains("4294967295"));

            let metadata_error = utils::parse_dem_metadata(dem).unwrap_err();
            assert!(metadata_error.to_string().contains("4294967295"));
        }
    }

    #[test]
    fn test_parsers_reject_malformed_detector_token() {
        // A `D<bad>` / `L<bad>` token in an error line is malformed. All three
        // error-line parsers must reject it (not silently drop it) so they agree
        // on what a valid DEM is. SparseDem previously skipped these silently.
        let bad_det = "error(0.01) Dfoo L0\n";
        assert!(SparseDem::from_dem_str(bad_det).is_err());
        assert!(DemCheckMatrix::from_dem_str(bad_det).is_err());
        assert!(DemMatchingGraph::from_dem_str(bad_det).is_err());

        let bad_obs = "error(0.01) D0 Lbar\n";
        assert!(SparseDem::from_dem_str(bad_obs).is_err());
        assert!(DemCheckMatrix::from_dem_str(bad_obs).is_err());
        assert!(DemMatchingGraph::from_dem_str(bad_obs).is_err());

        // A well-formed line still parses.
        assert!(SparseDem::from_dem_str("error(0.01) D0 D1 L0\n").is_ok());
    }

    #[test]
    fn test_parser_observable_count_is_max_plus_one_for_noncontiguous_ids() {
        // Only L2 present: index-addressed buffers need 3 slots, not 1. All
        // parsers must agree on `max + 1`, not distinct-id count.
        let dem = "error(0.01) D0 L2\ndetector(0,0,0) D0\n";
        assert_eq!(
            DemMatchingGraph::from_dem_str(dem).unwrap().num_observables,
            3
        );
        assert_eq!(
            DemCheckMatrix::from_dem_str(dem).unwrap().num_observables,
            3
        );
        let (_d, obs) = utils::parse_dem_metadata(dem).unwrap();
        assert_eq!(
            obs, 3,
            "parse_dem_metadata must agree (max+1, not distinct count)"
        );
    }

    #[test]
    fn test_metadata_rejects_targets_joined_by_an_unspaced_separator() {
        let dem = "error(0.1) D0 L0^D3 L5\nerror(0.2) D1 L0\n";
        assert!(SparseDem::from_dem_str(dem).is_err());
        assert!(utils::parse_dem_metadata(dem).is_err());
    }

    #[test]
    fn test_non_flattened_dem_rejected() {
        // repeat blocks and shift_detectors would corrupt detector ids if parsed
        // line-by-line; all parsers must refuse rather than silently mis-parse.
        let repeat_dem = "repeat 3 {\n    error(0.01) D0 L0\n    shift_detectors 1\n}\n";
        assert!(SparseDem::from_dem_str(repeat_dem).is_err());
        assert!(DemCheckMatrix::from_dem_str(repeat_dem).is_err());
        assert!(DemMatchingGraph::from_dem_str(repeat_dem).is_err());
        assert!(utils::parse_dem_metadata(repeat_dem).is_err());

        let shift_dem = "error(0.01) D0 L0\nshift_detectors 1\nerror(0.01) D0 L0\n";
        assert!(SparseDem::from_dem_str(shift_dem).is_err());
        assert!(utils::parse_dem_metadata(shift_dem).is_err());
    }

    #[test]
    fn test_dem_check_matrix_basic() {
        let dem = "error(0.01) D0 D1 L0\nerror(0.02) D1 D2\nerror(0.03) D0 D2 L0";
        let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();

        assert_eq!(dcm.num_detectors, 3);
        assert_eq!(dcm.num_observables, 1);
        assert_eq!(dcm.num_mechanisms, 3);
        assert_eq!(dcm.error_priors, vec![0.01, 0.02, 0.03]);

        // Check matrix: mechanism 0 -> D0,D1; mechanism 1 -> D1,D2; mechanism 2 -> D0,D2
        assert_eq!(dcm.check_matrix[[0, 0]], 1); // D0, mech 0
        assert_eq!(dcm.check_matrix[[1, 0]], 1); // D1, mech 0
        assert_eq!(dcm.check_matrix[[2, 0]], 0); // D2, mech 0
        assert_eq!(dcm.check_matrix[[0, 1]], 0); // D0, mech 1
        assert_eq!(dcm.check_matrix[[1, 1]], 1); // D1, mech 1
        assert_eq!(dcm.check_matrix[[2, 1]], 1); // D2, mech 1

        // Observable matrix: mechanism 0 -> L0; mechanism 1 -> none; mechanism 2 -> L0
        assert_eq!(dcm.observable_matrix[[0, 0]], 1);
        assert_eq!(dcm.observable_matrix[[0, 1]], 0);
        assert_eq!(dcm.observable_matrix[[0, 2]], 1);
    }

    #[test]
    fn test_dem_check_matrix_observables_from_correction() {
        let dem = "error(0.01) D0 L0\nerror(0.01) D1 L1\nerror(0.01) D0 D1 L0 L1";
        let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();

        // Correction activates mechanism 0 -> L0 flips
        assert_eq!(dcm.observables_mask_from_correction(&[1, 0, 0]), 0b01);
        // Correction activates mechanism 2 -> L0 and L1 flip
        assert_eq!(dcm.observables_mask_from_correction(&[0, 0, 1]), 0b11);
        // Correction activates mechanisms 0 and 2 -> L0 xor L0 = 0, L1 flips
        assert_eq!(dcm.observables_mask_from_correction(&[1, 0, 1]), 0b10);
    }

    #[test]
    fn test_dem_check_matrix_decomposed() {
        // Decomposed mechanism: D0 ^ D1 means XOR
        let dem = "error(0.01) D0 D1 ^ D1 D2";
        let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();

        // D1 appears in both components -> XOR cancels it
        assert_eq!(dcm.check_matrix[[0, 0]], 1); // D0
        assert_eq!(dcm.check_matrix[[1, 0]], 0); // D1 cancels
        assert_eq!(dcm.check_matrix[[2, 0]], 1); // D2
    }

    #[test]
    fn test_dem_check_matrix_empty() {
        let dem = "";
        let dcm = DemCheckMatrix::from_dem_str(dem).unwrap();
        assert_eq!(dcm.num_mechanisms, 0);
        assert_eq!(dcm.num_detectors, 0);
    }

    #[test]
    fn test_dem_config_builder() {
        let config = DemConfigBuilder::new()
            .seed(42)
            .compressed(true)
            .max_errors_per_detector(2)
            .build();

        assert_eq!(config.seed, Some(42));
        assert!(config.compressed);
        assert_eq!(config.max_errors_per_detector, Some(2));
    }
}
