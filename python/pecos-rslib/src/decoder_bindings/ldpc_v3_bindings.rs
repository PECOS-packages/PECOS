//! Optional LDPC 3 CPU matrix bindings.

use super::{
    DemDecoderConfig, PyDemAwareDecoder, PyErrorPrior, PySparseMatrix, decoder_runtime_error_to_py,
};
use pecos_decoders::ldpc_v3::{Algorithm, Config, Decoder};
use pyo3::{exceptions::PyValueError, prelude::*};

fn options(
    algorithm: &str,
    max_iterations: i32,
    min_sum_normalization: f32,
    refinement: i32,
    ensemble_size: Option<i32>,
    seed: Option<u64>,
) -> PyResult<Config> {
    let algorithm = match algorithm {
        "vibe" => Algorithm::Vibe,
        "bp" => Algorithm::Bp,
        "bp_osd" => Algorithm::BpOsd,
        "bp_lsd" => Algorithm::BpLsd,
        _ => {
            return Err(PyValueError::new_err(
                "algorithm must be 'vibe', 'bp', 'bp_osd' or 'bp_lsd'",
            ));
        }
    };
    if algorithm != Algorithm::Vibe && (ensemble_size.is_some() || seed.is_some()) {
        return Err(PyValueError::new_err("ensemble_size and seed require Vibe"));
    }
    if ensemble_size.is_some_and(|size| size <= 0) {
        return Err(PyValueError::new_err("ensemble_size must be positive"));
    }
    Ok(Config {
        algorithm,
        max_iterations,
        min_sum_normalization,
        refinement,
        ensemble_size: ensemble_size.unwrap_or(0),
        seed: seed.unwrap_or(0),
    })
}

/// LDPC 3 single-shot result. The correction is indexed by matrix column.
#[pyclass(name = "LdpcV3Result", module = "pecos_rslib.decoders", get_all)]
struct PyLdpcV3Result {
    decoding: Vec<i32>,
    /// True if the returned correction satisfies the checks, including after repair.
    converged: bool,
    /// True if BP succeeded before repair.
    bp_converged: bool,
    iterations: usize,
}

/// LDPC 3 CPU decoder for a `SparseMatrix` with scalar or per-column probabilities.
///
/// Uses whole-matrix Vibe by default. The other algorithms are `bp`, `bp_lsd` and
/// `bp_osd`. Refinement is available with repair, `ensemble_size` and `seed` with Vibe.
#[pyclass(name = "LdpcV3Decoder", module = "pecos_rslib.decoders", unsendable)]
struct PyLdpcV3Decoder {
    inner: Decoder,
}

#[pymethods]
impl PyLdpcV3Decoder {
    #[new]
    #[pyo3(signature = (pcm, channel_probs, *, algorithm="vibe", max_iterations=30, min_sum_normalization=1.0, refinement=0, ensemble_size=None, seed=None))]
    fn new(
        pcm: &PySparseMatrix,
        channel_probs: PyErrorPrior,
        algorithm: &str,
        max_iterations: i32,
        min_sum_normalization: f32,
        refinement: i32,
        ensemble_size: Option<i32>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let config = options(
            algorithm,
            max_iterations,
            min_sum_normalization,
            refinement,
            ensemble_size,
            seed,
        )?;
        let inner = match channel_probs {
            PyErrorPrior::Scalar(p) => Decoder::uniform(&pcm.inner, p, config),
            PyErrorPrior::Channel(p) => Decoder::new(&pcm.inner, &p, config),
        }
        .map_err(decoder_runtime_error_to_py)?;
        Ok(Self { inner })
    }

    /// Decode the full PECOS DEM matrix, with duplicate merging and exact support
    /// reduction. `DemAwareResult.converged` reports BP success before repair.
    #[staticmethod]
    #[pyo3(signature = (dem, *, error_rate=None, algorithm="vibe", max_iterations=30, min_sum_normalization=1.0, refinement=0, ensemble_size=None, seed=None))]
    fn from_dem(
        dem: &str,
        error_rate: Option<f64>,
        algorithm: &str,
        max_iterations: i32,
        min_sum_normalization: f32,
        refinement: i32,
        ensemble_size: Option<i32>,
        seed: Option<u64>,
    ) -> PyResult<PyDemAwareDecoder> {
        let config = options(
            algorithm,
            max_iterations,
            min_sum_normalization,
            refinement,
            ensemble_size,
            seed,
        )?;
        PyDemAwareDecoder::from_dem_with_config(dem, DemDecoderConfig::LdpcV3(config, error_rate))
    }

    /// Decode one dense binary syndrome.
    fn decode_syndrome(&mut self, syndrome: Vec<u8>) -> PyResult<PyLdpcV3Result> {
        let result = self
            .inner
            .decode_syndrome(&syndrome)
            .map_err(decoder_runtime_error_to_py)?;
        Ok(PyLdpcV3Result {
            decoding: result.decoding.into_iter().map(i32::from).collect(),
            converged: result.converged,
            bp_converged: result.bp_converged,
            iterations: result.iterations,
        })
    }

    /// Decode a batch of dense syndromes and return one correction per row.
    /// Unsolved rows retain their estimate. Use `decode_syndrome` for status.
    fn decode_batch(&mut self, syndromes: Vec<Vec<u8>>) -> PyResult<Vec<Vec<i32>>> {
        let rows = self
            .inner
            .decode_batch(syndromes)
            .map_err(decoder_runtime_error_to_py)?;
        // PyO3 converts Vec<u8> to bytes. Match BpResult's list of integers.
        Ok(rows
            .into_iter()
            .map(|row| row.into_iter().map(i32::from).collect())
            .collect())
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLdpcV3Decoder>()?;
    module.add_class::<PyLdpcV3Result>()
}
