//! LDPC 3 CPU matrix decoders. These use f32 serial check-wise min-sum BP.
//! The v2 builders keep their existing schedules, precision and result semantics.

use crate::{LdpcError, Result, SparseMatrix};
use ndarray::ArrayView1;
use pecos_decoder_core::{DecodingResultTrait, StandardDecodingResult};

#[cxx::bridge(namespace = "pecos_ldpc_v3")]
mod ffi {
    /// Whole-matrix algorithms, with order-zero repair where applicable.
    #[derive(Debug, PartialEq, Eq)]
    enum Algorithm {
        /// Vibe's matrix ensemble with LSD repair.
        Vibe,
        Bp,
        BpOsd,
        BpLsd,
    }

    /// LDPC 3 matrix options. Defaults match the upstream Python matrix API.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Config {
        algorithm: Algorithm,
        /// Zero skips BP in the single-decoder algorithms.
        max_iterations: i32,
        min_sum_normalization: f32,
        /// Number of refinement witnesses after OSD or LSD, from 0 to 1024.
        refinement: i32,
        /// Vibe members. Zero selects two, or one for a single check.
        ensemble_size: i32,
        /// Vibe update-order seed.
        seed: u64,
    }

    /// One shot, including the distinction between BP and final convergence.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DecodingResult {
        decoding: Vec<u8>,
        /// Whether the returned correction satisfies the syndrome.
        converged: bool,
        /// Whether BP succeeded without repair.
        bp_converged: bool,
        iterations: usize,
    }

    unsafe extern "C++" {
        include!("ldpc_v3.h");
        type NativeDecoder;
        fn create(
            rows: u32,
            cols: u32,
            row_indices: &[u32],
            col_indices: &[u32],
            probabilities: &[f64],
            config: &Config,
        ) -> Result<UniquePtr<NativeDecoder>>;
        fn decode(self: Pin<&mut NativeDecoder>, syndrome: &[u8]) -> Result<DecodingResult>;
        fn batch(
            self: Pin<&mut NativeDecoder>,
            shots: usize,
            inputs: &[u8],
            outputs: &mut [u8],
        ) -> Result<()>;
    }
}

pub use ffi::{Algorithm, Config, DecodingResult};

impl Default for Config {
    fn default() -> Self {
        Self {
            algorithm: Algorithm::Vibe,
            max_iterations: 30,
            min_sum_normalization: 1.0,
            refinement: 0,
            ensemble_size: 0,
            seed: 0,
        }
    }
}

impl DecodingResultTrait for DecodingResult {
    fn is_successful(&self) -> bool {
        self.converged
    }

    fn correction(&self) -> &[u8] {
        &self.decoding
    }

    fn iterations(&self) -> Option<usize> {
        Some(self.iterations)
    }

    fn to_standard(&self) -> StandardDecodingResult {
        StandardDecodingResult::with_convergence(
            self.decoding.clone(),
            0.0,
            self.converged,
            self.iterations,
        )
    }
}

/// Reusable LDPC 3 decoder. Each column represents one independent error.
pub struct Decoder {
    inner: cxx::UniquePtr<ffi::NativeDecoder>,
    rows: usize,
    cols: usize,
    dead_checks: Vec<usize>,
    flipped_checks: Vec<usize>,
    flipped_bits: Vec<usize>,
}

impl Decoder {
    /// Construct a decoder with the same probability on every column.
    ///
    /// # Errors
    /// As for [`Self::new`].
    pub fn uniform(pcm: &SparseMatrix, probability: f64, config: Config) -> Result<Self> {
        Self::build(pcm, Some(probability), None, config)
    }

    /// Construct a decoder with one strictly interior probability per column.
    ///
    /// # Errors
    /// Rejects invalid matrices, probabilities and unsupported options.
    pub fn new(pcm: &SparseMatrix, channel_probs: &[f64], config: Config) -> Result<Self> {
        Self::build(pcm, None, Some(channel_probs), config)
    }

    fn build(
        pcm: &SparseMatrix,
        rate: Option<f64>,
        channel: Option<&[f64]>,
        config: Config,
    ) -> Result<Self> {
        let (rows, cols) = pcm.validate_ffi_matrix()?;
        if rows == 0 || cols == 0 {
            return Err(LdpcError::InvalidInput(
                "LDPC 3 requires a nonempty matrix".into(),
            ));
        }
        let mut probabilities = crate::decoders::prepare_channel_probs(pcm.cols, rate, channel)?;
        let mut live = vec![false; pcm.rows];
        let mut flipped = vec![false; pcm.rows];
        for (&r, &c) in pcm.row_indices.iter().zip(&pcm.col_indices) {
            live[r as usize] = true;
            flipped[r as usize] ^= probabilities[c as usize] > 0.5;
        }
        // v3 clamps p >= 1/2. For more likely errors, decode the complement
        // instead: H(e XOR b) = s XOR Hb. Restore b in the returned correction.
        let mut flipped_bits = Vec::new();
        for (column, p) in probabilities.iter_mut().enumerate() {
            if *p > 0.5 {
                *p = 1.0 - *p;
                flipped_bits.push(column);
            }
        }
        let inner = ffi::create(
            rows,
            cols,
            &pcm.row_indices,
            &pcm.col_indices,
            &probabilities,
            &config,
        )
        .map_err(|e| LdpcError::InvalidConfig(e.what().into()))?;
        Ok(Self {
            inner,
            rows: pcm.rows,
            cols: pcm.cols,
            dead_checks: (0..pcm.rows).filter(|&i| !live[i]).collect(),
            flipped_checks: (0..pcm.rows).filter(|&i| flipped[i]).collect(),
            flipped_bits,
        })
    }

    fn prepare(&self, syndrome: &mut [u8]) -> Result<()> {
        if syndrome.len() != self.rows {
            return Err(LdpcError::InvalidDimensions {
                expected: self.rows,
                actual: syndrome.len(),
            });
        }
        if let Some(i) = syndrome.iter().position(|&v| v > 1) {
            return Err(LdpcError::InvalidSyndrome(format!(
                "syndrome[{i}] must be 0 or 1"
            )));
        }
        if let Some(&i) = self.dead_checks.iter().find(|&&i| syndrome[i] != 0) {
            return Err(LdpcError::InvalidSyndrome(format!(
                "no error can flip check {i}"
            )));
        }
        for &i in &self.flipped_checks {
            syndrome[i] ^= 1;
        }
        Ok(())
    }

    fn restore(&self, correction: &mut [u8]) -> Result<()> {
        if correction.len() != self.cols {
            return Err(LdpcError::FfiError("wrong LDPC 3 correction width".into()));
        }
        for &i in &self.flipped_bits {
            correction[i] ^= 1;
        }
        Ok(())
    }

    /// Decode one dense syndrome, retaining BP and final status.
    ///
    /// # Errors
    /// Rejects malformed syndromes and propagates native decoding errors.
    pub fn decode_syndrome(&mut self, syndrome: &[u8]) -> Result<DecodingResult> {
        self.decode_owned(syndrome.to_vec())
    }

    fn decode_owned(&mut self, mut input: Vec<u8>) -> Result<DecodingResult> {
        self.prepare(&mut input)?;
        let mut result = self
            .inner
            .pin_mut()
            .decode(&input)
            .map_err(|e| LdpcError::Ldpc(e.what().into()))?;
        self.restore(&mut result.decoding)?;
        Ok(result)
    }

    /// Run the native batch kernel, returning one estimate per row in order.
    /// Unsolved rows retain their estimate. Use [`Self::decode_syndrome`] for status.
    ///
    /// # Errors
    /// Rejects malformed syndromes and propagates native decoding errors.
    pub fn decode_batch(&mut self, syndromes: Vec<Vec<u8>>) -> Result<Vec<Vec<u8>>> {
        if syndromes.is_empty() {
            return Ok(Vec::new());
        }
        let shots = syndromes.len();
        let mut inputs = Vec::new();
        for mut bits in syndromes {
            self.prepare(&mut bits)?;
            inputs.extend_from_slice(&bits);
        }
        let len = shots.checked_mul(self.cols).ok_or_else(|| {
            LdpcError::InvalidInput("LDPC 3 batch output length overflows".into())
        })?;
        let mut outputs = vec![0; len];
        self.inner
            .pin_mut()
            .batch(shots, &inputs, &mut outputs)
            .map_err(|e| LdpcError::Ldpc(e.what().into()))?;
        outputs
            .chunks_exact_mut(self.cols)
            .map(|row| {
                self.restore(row)?;
                Ok(row.to_vec())
            })
            .collect()
    }
}

impl pecos_decoder_core::Decoder for Decoder {
    type Result = DecodingResult;
    type Error = LdpcError;

    fn decode(&mut self, input: &ArrayView1<u8>) -> Result<DecodingResult> {
        self.decode_owned(input.to_vec())
    }

    fn check_count(&self) -> usize {
        self.rows
    }

    fn bit_count(&self) -> usize {
        self.cols
    }
}
