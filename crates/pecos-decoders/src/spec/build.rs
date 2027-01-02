use super::config::{
    BeamSearchConfig, BeliefMatchingConfig, BeliefMatchingMode, BpLsdConfig, BpOsdConfig,
    EnsembleConfig, FusionBlossomConfig, GuidedFrontierConfig, KMwpmConfig, MinSumBpConfig,
    MwpfConfig, PecosUfPreset, PerturbedConfig, PerturbedFusionBlossomConfig, PyMatchingConfig,
    RelayBpConfig, TesseractConfig, TesseractTrellisConfig, WindowedConfig,
};
use super::{DecodeModel, DecoderSpec};
use pecos_decoder_core::window::StructuredDem;
use pecos_decoder_core::{DecoderError, ObservableDecoder, check_syndrome_length};

#[cfg(feature = "ldpc")]
use super::config::BpSchedule as SpecBpSchedule;
#[cfg(feature = "fusion-blossom")]
use super::config::FusionBlossomSolverType;
#[cfg(feature = "mwpf")]
use super::config::MwpfSolverType as SpecMwpfSolverType;
#[cfg(feature = "relay-bp")]
use super::config::RelayStoppingCriterion;
#[cfg(feature = "tesseract")]
use super::config::TesseractPreset;
#[cfg(feature = "ldpc")]
use crate::BpSchedule as LdpcBpSchedule;
#[cfg(feature = "tesseract")]
use crate::TesseractConfig as TesseractEngineConfig;
#[cfg(feature = "uf")]
use crate::{
    BeamSearchConfig as BeamSearchEngineConfig, BeamWindowConfig,
    WindowedConfig as WindowedEngineConfig,
};
#[cfg(feature = "fusion-blossom")]
use crate::{
    FusionBlossomConfig as FusionBlossomEngineConfig, SolverType as FusionBlossomEngineSolverType,
};
#[cfg(feature = "mwpf")]
use crate::{MwpfConfig as MwpfEngineConfig, MwpfSolverType as MwpfEngineSolverType};

#[cfg(any(feature = "uf", test))]
use super::config::PecosUfConfig;
#[cfg(test)]
use super::prepare::prepare_model;
use super::prepare::{ProjectionContext, prepare_model_in_context};
#[cfg(test)]
use pecos_decoder_core::graphlike_projection::IrreduciblePolicy;

/// Preserve the existing matching-graph checks for Hybrid and beam phase 1.
fn ensure_graphlike_matching_model(context: &str, dem: &str) -> Result<(), DecoderError> {
    let count = pecos_decoder_core::DemMatchingGraph::from_dem_str(dem)?.skipped_hyperedges;
    if count > 0 {
        return Err(DecoderError::InvalidConfiguration(format!(
            "{context} needs a graphlike model, but this DEM has {count} mechanism(s) touching three or more detectors. Pass a graphlike (^ decomposed) model or use a hyperedge-capable decoder such as bp_osd or tesseract."
        )));
    }
    Ok(())
}

pub(super) fn build(
    spec: &DecoderSpec,
    model: &DecodeModel,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    build_in_context(spec, model, &ProjectionContext::default())
}

fn build_in_context(
    spec: &DecoderSpec,
    model: &DecodeModel,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let prepared = prepare_model_in_context(spec, model, context)?;
    let model = &prepared.model;
    #[cfg(test)]
    if spec.requires_graphlike_model() && spec.irreducible_policy().is_some() {
        LEAF_MODELS.with(|models| models.borrow_mut().push(model.clone()));
    }
    let decoder = match (spec, model) {
        (
            DecoderSpec::BeliefMatching(BeliefMatchingConfig {
                mode: BeliefMatchingMode::Hybrid,
                ..
            }),
            DecodeModel::HybridDem { full, decomposed },
        ) => {
            ensure_graphlike_matching_model("belief_matching_hybrid decomposed model", decomposed)?;
            build_belief_matching_hybrid(full, decomposed)
        }
        (
            DecoderSpec::BeliefMatching(BeliefMatchingConfig {
                mode: BeliefMatchingMode::Hybrid,
                ..
            }),
            DecodeModel::SingleDem(_),
        )
        | (
            DecoderSpec::BeliefMatching(BeliefMatchingConfig {
                mode: BeliefMatchingMode::Hybrid,
                ..
            }),
            DecodeModel::StructuredDem(_),
        ) => Err(DecoderError::InvalidConfiguration(
            "belief_matching_hybrid requires DecodeModel::HybridDem".to_string(),
        )),
        (_, DecodeModel::SingleDem(dem)) => build_single(spec, dem, context),
        (_, DecodeModel::StructuredDem(dem)) => build_structured_single(spec, dem, context),
        (_, DecodeModel::HybridDem { .. }) => Err(DecoderError::InvalidConfiguration(format!(
            "{} requires DecodeModel::SingleDem or DecodeModel::StructuredDem",
            family_name(spec)
        ))),
    }?;
    let num_detectors = match model {
        DecodeModel::SingleDem(dem) => pecos_decoder_core::dem::utils::parse_dem_metadata(dem)?.0,
        DecodeModel::StructuredDem(dem) => dem.num_detectors,
        DecodeModel::HybridDem { decomposed, .. } => {
            pecos_decoder_core::dem::utils::parse_dem_metadata(decomposed)?.0
        }
    };
    Ok(Box::new(ModelDimensionDecoder {
        inner: decoder,
        num_detectors,
    }))
}

struct ModelDimensionDecoder {
    inner: Box<dyn ObservableDecoder>,
    num_detectors: usize,
}

impl ObservableDecoder for ModelDimensionDecoder {
    fn num_detectors(&self) -> Option<usize> {
        Some(self.num_detectors)
    }

    fn decode_obs(
        &mut self,
        syndrome: &[u8],
    ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
        check_syndrome_length(self.num_detectors, syndrome.len())?;
        self.inner.decode_obs(syndrome)
    }

    fn decode_batch_to_observables(
        &mut self,
        shots: &[u8],
        num_shots: usize,
        num_detectors: usize,
    ) -> Result<Vec<pecos_decoder_core::obs_mask::ObsMask>, DecoderError> {
        check_syndrome_length(self.num_detectors, num_detectors)?;
        let expected = num_shots.checked_mul(num_detectors).ok_or_else(|| {
            DecoderError::InvalidSyndrome(format!(
                "num_shots {num_shots} times num_detectors {num_detectors} overflows usize; the shots buffer holds {} bytes",
                shots.len()
            ))
        })?;
        if shots.len() != expected {
            return Err(DecoderError::BatchSizeMismatch {
                expected,
                actual: shots.len(),
            });
        }
        self.inner
            .decode_batch_to_observables(shots, num_shots, num_detectors)
    }

    fn decode_to_observables(&mut self, syndrome: &[u8]) -> Result<u64, DecoderError> {
        // Forward rather than inherit the trait default: an inner decoder that
        // overrides this method must keep its own semantics when wrapped.
        check_syndrome_length(self.num_detectors, syndrome.len())?;
        self.inner.decode_to_observables(syndrome)
    }
}

fn build_single(
    spec: &DecoderSpec,
    dem: &str,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    match spec {
        DecoderSpec::PyMatching(config) => build_pymatching(dem, config),
        DecoderSpec::Tesseract(config) => build_tesseract(dem, config),
        DecoderSpec::TesseractTrellis(config) => build_tesseract_trellis(dem, config),
        DecoderSpec::KMwpm(config) => build_k_mwpm(dem, *config),
        DecoderSpec::AStar(_) => build_astar(dem, false),
        DecoderSpec::AStarFull => build_astar(dem, true),
        DecoderSpec::FusionBlossom(config) => build_fusion_blossom(dem, *config),
        DecoderSpec::PerturbedFusionBlossomCorrelated(config) => {
            build_perturbed_fusion_blossom(dem, config)
        }
        DecoderSpec::BpOsd(config) => Ok(build_bp_osd(dem, config)?),
        DecoderSpec::BpLsd(config) => Ok(build_bp_lsd(dem, config)?),
        DecoderSpec::BeliefFind => build_belief_find(dem),
        DecoderSpec::UnionFind => build_union_find(dem),
        DecoderSpec::GuidedFrontier(config) => build_guided_frontier(dem, config),
        DecoderSpec::RelayBp(config) => Ok(build_relay_bp(dem, config)?),
        DecoderSpec::MinSumBp(config) => Ok(build_min_sum_bp(dem, config)?),
        DecoderSpec::PecosUf(config) => build_pecos_uf(dem, config.preset),
        DecoderSpec::BeliefMatching(config) => build_belief_matching(dem, config),
        DecoderSpec::Windowed(config) => build_windowed(dem, config),
        DecoderSpec::Mwpf(config) => build_mwpf(dem, config),
        DecoderSpec::Perturbed(config) => build_perturbed(dem, config, &context.inner("perturbed")),
        DecoderSpec::BeamSearch(config) => build_beamsearch(dem, config, &context.phase2()),
        DecoderSpec::Ensemble(config) => {
            build_ensemble(&DecodeModel::SingleDem(dem.to_string()), config, context)
        }
    }
}

fn build_structured_single(
    spec: &DecoderSpec,
    dem: &StructuredDem,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    match spec {
        #[cfg(feature = "guided-frontier")]
        DecoderSpec::GuidedFrontier(config) => {
            let sparse = pecos_decoder_core::dem::SparseDem::from_structured_dem(dem);
            Ok(Box::new(config.build_from_sparse_dem(&sparse)?))
        }
        DecoderSpec::Windowed(config) => build_windowed_structured(dem, config),
        DecoderSpec::BeamSearch(config) => {
            build_beamsearch_structured(dem, config, &context.phase2())
        }
        DecoderSpec::Ensemble(config) => {
            build_ensemble(&DecodeModel::StructuredDem(dem.clone()), config, context)
        }
        DecoderSpec::Perturbed(config) => {
            build_perturbed_structured(dem, config, &context.inner("perturbed"))
        }
        _ => build_single(spec, &dem.to_dem_string(), context),
    }
}

pub(super) fn family_name(spec: &DecoderSpec) -> &'static str {
    match spec {
        DecoderSpec::PyMatching(_) => "pymatching",
        DecoderSpec::Tesseract(_) => "tesseract",
        DecoderSpec::TesseractTrellis(_) => "tesseract_trellis",
        DecoderSpec::KMwpm(_) => "k_mwpm",
        DecoderSpec::AStar(_) => "astar",
        DecoderSpec::AStarFull => "astar_full",
        DecoderSpec::FusionBlossom(_) => "fusion_blossom",
        DecoderSpec::PerturbedFusionBlossomCorrelated(_) => "perturbed_fb_corr",
        DecoderSpec::BpOsd(_) => "bp_osd",
        DecoderSpec::BpLsd(_) => "bp_lsd",
        DecoderSpec::BeliefFind => "belief_find",
        DecoderSpec::UnionFind => "union_find",
        DecoderSpec::GuidedFrontier(_) => "guided-frontier-rust",
        DecoderSpec::RelayBp(_) => "relay_bp",
        DecoderSpec::MinSumBp(_) => "min_sum_bp",
        DecoderSpec::PecosUf(_) => "pecos_uf",
        DecoderSpec::BeliefMatching(_) => "belief_matching",
        DecoderSpec::Windowed(_) => "windowed",
        DecoderSpec::Mwpf(_) => "mwpf",
        DecoderSpec::Perturbed(_) => "perturbed",
        DecoderSpec::BeamSearch(_) => "beamsearch",
        DecoderSpec::Ensemble(_) => "ensemble",
    }
}

#[cfg(not(all(
    feature = "guided-frontier",
    feature = "pymatching",
    feature = "tesseract",
    feature = "fusion-blossom",
    feature = "ldpc",
    feature = "relay-bp",
    feature = "uf",
    feature = "mwpf"
)))]
fn unavailable<T>(family: &'static str, required_feature: &'static str) -> Result<T, DecoderError> {
    Err(DecoderError::BackendUnavailable {
        family,
        required_feature,
    })
}

// Every use passes values derived from one parsed matrix: a support attached to
// the matrix it was reduced from, or weighted union-find LLRs computed one per
// column of that matrix. A rejection is an internal invariant failure.
#[cfg(any(feature = "ldpc", feature = "relay-bp"))]
fn internal(error: impl std::fmt::Display) -> DecoderError {
    DecoderError::InternalError(error.to_string())
}

#[cfg(any(feature = "uf", test))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct ResolvedBeamSearchConfig {
    buffer_size: usize,
    commit_weight_max: f64,
}

#[cfg(any(feature = "uf", test))]
fn resolve_beamsearch_config(config: &BeamSearchConfig) -> ResolvedBeamSearchConfig {
    let buffer_size = if config.buffer_size == 0 {
        if config.step_size > 0 {
            config.step_size
        } else {
            5
        }
    } else {
        config.buffer_size
    };
    let commit_weight_max = if config.commit_weight_max == 0.0 {
        2.5
    } else {
        config.commit_weight_max
    };
    ResolvedBeamSearchConfig {
        buffer_size,
        commit_weight_max,
    }
}

#[cfg(feature = "pymatching")]
fn build_pymatching(
    dem: &str,
    config: &PyMatchingConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let mut decoder = if config.correlated {
        crate::PyMatchingDecoder::from_dem_with_correlations(dem, true)
    } else {
        crate::PyMatchingDecoder::from_dem(dem)
    }
    .map_err(DecoderError::from)?;
    if let Some(error_probability) = config.error_probability {
        decoder
            .set_all_error_probabilities(error_probability)
            .map_err(DecoderError::from)?;
    }
    Ok(Box::new(decoder))
}

#[cfg(not(feature = "pymatching"))]
fn build_pymatching(
    _dem: &str,
    _config: &PyMatchingConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("pymatching", "pymatching")
}

#[cfg(feature = "tesseract")]
fn trellis_engine_config(config: &TesseractTrellisConfig) -> crate::TesseractTrellisConfig {
    use super::config::TesseractTrellisRankingMode as SpecRanking;
    use crate::TesseractTrellisRankingMode as EngineRanking;
    crate::TesseractTrellisConfig {
        beam_width: config.beam_width,
        beam_eps: config.beam_eps,
        future_detcost_scale: config.future_detcost_scale,
        verbose: config.verbose,
        merge_errors: config.merge_errors,
        ranking_mode: match config.ranking_mode {
            SpecRanking::MassOnly => EngineRanking::MassOnly,
            SpecRanking::FutureDetcostRanked => EngineRanking::FutureDetcostRanked,
            SpecRanking::FutureActiveDetcostRanked => EngineRanking::FutureActiveDetcostRanked,
        },
    }
}

#[cfg(feature = "tesseract")]
fn build_tesseract_trellis(
    dem: &str,
    config: &TesseractTrellisConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    Ok(Box::new(
        crate::TesseractTrellisDecoder::new(dem, trellis_engine_config(config))
            .map_err(DecoderError::from)?,
    ))
}

#[cfg(not(feature = "tesseract"))]
fn build_tesseract_trellis(
    _dem: &str,
    _config: &TesseractTrellisConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("tesseract_trellis", "tesseract")
}

#[cfg(feature = "tesseract")]
fn build_tesseract(
    dem: &str,
    config: &TesseractConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let mut engine_config = match config.preset {
        TesseractPreset::Default => TesseractEngineConfig::default(),
        TesseractPreset::Fast => TesseractEngineConfig::fast(),
        TesseractPreset::Accurate => TesseractEngineConfig::accurate(),
    };
    if let Some(merge_errors) = config.merge_errors {
        engine_config.merge_errors = merge_errors;
    }
    if let Some(det_beam) = config.det_beam {
        engine_config.det_beam = det_beam;
    }
    if let Some(beam_climbing) = config.beam_climbing {
        engine_config.beam_climbing = beam_climbing;
    }
    if let Some(verbose) = config.verbose {
        engine_config.verbose = verbose;
    }
    if let Some(no_revisit_dets) = config.no_revisit_dets {
        engine_config.no_revisit_dets = no_revisit_dets;
    }
    if let Some(pqlimit) = config.pqlimit {
        engine_config.pqlimit = pqlimit;
    }
    if let Some(det_penalty) = config.det_penalty {
        engine_config.det_penalty = det_penalty;
    }
    Ok(Box::new(
        crate::TesseractDecoder::new(dem, engine_config).map_err(DecoderError::from)?,
    ))
}

#[cfg(not(feature = "tesseract"))]
fn build_tesseract(
    _dem: &str,
    _config: &TesseractConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("tesseract", "tesseract")
}

#[cfg(feature = "fusion-blossom")]
fn build_k_mwpm(
    dem: &str,
    config: KMwpmConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::k_mwpm::{KMwpmConfig as CoreConfig, KMwpmDecoder};

    let inner = crate::FusionBlossomDecoder::from_dem(dem).map_err(DecoderError::from)?;
    Ok(Box::new(KMwpmDecoder::new(
        inner,
        CoreConfig { k: config.k },
    )?))
}

#[cfg(not(feature = "fusion-blossom"))]
fn build_k_mwpm(
    _dem: &str,
    _config: KMwpmConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("k_mwpm", "fusion-blossom")
}

#[cfg(feature = "uf")]
fn build_astar(dem: &str, full: bool) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let config = crate::AStarConfig::default();
    let decoder = if full {
        crate::AStarDecoder::from_dem_full(dem, config)
    } else {
        crate::AStarDecoder::from_dem(dem, config)
    }?;
    Ok(Box::new(decoder))
}

#[cfg(not(feature = "uf"))]
fn build_astar(_dem: &str, full: bool) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable(if full { "astar_full" } else { "astar" }, "uf")
}

#[cfg(feature = "fusion-blossom")]
fn build_fusion_blossom(
    dem: &str,
    config: FusionBlossomConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    match (config.solver_type, config.correlated) {
        (FusionBlossomSolverType::Auto, false) => build_fusion_auto(dem),
        (FusionBlossomSolverType::Parallel, false) => build_fusion_parallel(dem),
        (FusionBlossomSolverType::Serial, false) => Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem(dem).map_err(DecoderError::from)?,
        )),
        (FusionBlossomSolverType::Legacy, false) => Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem_with_solver_type(
                dem,
                FusionBlossomEngineSolverType::Legacy,
            )
            .map_err(DecoderError::from)?,
        )),
        (FusionBlossomSolverType::Auto | FusionBlossomSolverType::Serial, true) => {
            build_fusion_correlated(dem)
        }
        (FusionBlossomSolverType::Legacy, true) => Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem_correlated_with_solver_type(
                dem,
                FusionBlossomEngineSolverType::Legacy,
            )
            .map_err(DecoderError::from)?,
        )),
        (FusionBlossomSolverType::Parallel, true) => Err(DecoderError::InvalidConfiguration(
            "correlated Fusion Blossom does not support the parallel solver".to_string(),
        )),
    }
}

#[cfg(feature = "fusion-blossom")]
fn build_fusion_auto(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(dem)?;
    let has_coords = graph.detector_coords.iter().any(Option::is_some);
    if graph.num_detectors >= 500 && has_coords {
        build_fusion_parallel_from_graph(dem, &graph)
    } else {
        Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem(dem).map_err(DecoderError::from)?,
        ))
    }
}

#[cfg(feature = "fusion-blossom")]
fn build_fusion_correlated(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::correlation_table::CorrelationTable;
    use pecos_decoder_core::two_pass_decoder::TwoPassDecoder;
    use std::collections::BTreeMap;

    // `from_dem_str` rejects any mechanism prior above 0.5.
    let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(dem)?;
    graph.ensure_observables_fit_u64()?;
    let engine_config = FusionBlossomEngineConfig {
        num_nodes: Some(graph.num_detectors),
        num_observables: graph.num_observables,
        ..Default::default()
    };
    let mut decoder =
        crate::FusionBlossomDecoder::new(engine_config).map_err(DecoderError::from)?;
    let mut edge_index_map = BTreeMap::new();
    let mut base_weights = Vec::with_capacity(graph.edges.len());
    for (index, edge) in graph.edges.iter().enumerate() {
        base_weights.push(edge.weight);
        let observables: Vec<usize> = edge
            .observables
            .iter()
            .map(|&value| value as usize)
            .collect();
        let key = if let Some(node2) = edge.node2 {
            decoder
                .add_edge(
                    edge.node1 as usize,
                    node2 as usize,
                    &observables,
                    Some(edge.weight),
                )
                .map_err(DecoderError::from)?;
            ordered_edge(edge.node1, node2)
        } else {
            decoder
                .add_boundary_edge(edge.node1 as usize, &observables, Some(edge.weight))
                .map_err(DecoderError::from)?;
            (edge.node1, u32::MAX)
        };
        edge_index_map.insert(key, index);
    }
    let correlations = CorrelationTable::from_dem_str(dem, &edge_index_map, graph.edges.len())?;
    Ok(Box::new(TwoPassDecoder::new(
        decoder,
        base_weights,
        correlations,
    )))
}

#[cfg(feature = "fusion-blossom")]
fn build_fusion_parallel(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(dem)?;
    build_fusion_parallel_from_graph(dem, &graph)
}

#[cfg(feature = "fusion-blossom")]
fn build_fusion_parallel_from_graph(
    dem: &str,
    graph: &pecos_decoder_core::DemMatchingGraph,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use std::collections::BTreeMap;

    // Both callers build `graph` with `from_dem_str`, which already rejects any
    // mechanism prior above 0.5.
    graph.ensure_observables_fit_u64()?;
    let mut round_groups: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for (id, coord) in graph.detector_coords.iter().enumerate() {
        let time = coord
            .as_ref()
            .and_then(|values| values.get(2))
            .copied()
            .unwrap_or(0.0);
        let scaled_time = ordered_time_key(time);
        let detector = u32::try_from(id).map_err(|_| {
            DecoderError::InvalidConfiguration("too many detectors for Fusion Blossom".to_string())
        })?;
        round_groups.entry(scaled_time).or_default().push(detector);
    }
    let num_rounds = round_groups.len();
    if num_rounds < 2 {
        return Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem(dem).map_err(DecoderError::from)?,
        ));
    }

    let num_detectors = graph.num_detectors;
    let mut old_to_new = vec![0; num_detectors];
    let mut detector_to_round = vec![0; num_detectors];
    let mut next_id = 0;
    let mut round_starts = Vec::new();
    let mut round_ends = Vec::new();
    let mut partition_boundary = Vec::new();
    for (round_index, ids) in round_groups.values().enumerate() {
        round_starts.push(next_id);
        for &old_id in ids {
            old_to_new[old_id as usize] = next_id;
            detector_to_round[old_id as usize] = round_index;
            next_id += 1;
        }
        partition_boundary.push(next_id);
        next_id += 1;
        round_ends.push(next_id);
    }
    let total_vertices = next_id;
    let mut new_to_old = vec![None; total_vertices];
    for (old_id, &new_id) in old_to_new.iter().enumerate() {
        new_to_old[new_id] = Some(old_id);
    }
    let engine_config = FusionBlossomEngineConfig {
        num_nodes: Some(total_vertices),
        num_observables: graph.num_observables,
        ..Default::default()
    };
    let mut decoder =
        crate::FusionBlossomDecoder::new(engine_config).map_err(DecoderError::from)?;
    for &boundary in &partition_boundary {
        decoder.virtual_vertices.push(boundary);
    }
    for edge in &graph.edges {
        let observables: Vec<usize> = edge
            .observables
            .iter()
            .map(|&value| value as usize)
            .collect();
        let node1 = old_to_new[edge.node1 as usize];
        let node2 = edge.node2.map_or_else(
            || partition_boundary[detector_to_round[edge.node1 as usize]],
            |node2| old_to_new[node2 as usize],
        );
        decoder
            .add_edge(node1, node2, &observables, Some(edge.weight))
            .map_err(DecoderError::from)?;
    }

    let partition_count = num_rounds.clamp(2, 4);
    let mut partitions = crate::PartitionConfig::new(total_vertices);
    partitions.partitions.clear();
    for partition_index in 0..partition_count {
        let start_round = partition_index * num_rounds / partition_count;
        let end_round = (partition_index + 1) * num_rounds / partition_count;
        let start_vertex = if partition_index == 0 {
            round_starts[start_round]
        } else {
            round_starts[(start_round + 1).min(num_rounds - 1)]
        };
        let end_vertex = round_ends[end_round - 1];
        if start_vertex < end_vertex {
            partitions
                .partitions
                .push(crate::VertexRange::new(start_vertex, end_vertex));
        }
    }
    let number_of_partitions = partitions.partitions.len();
    partitions.fusions.clear();
    if number_of_partitions > 1 {
        let mut active: Vec<usize> = (0..number_of_partitions).collect();
        while active.len() > 1 {
            let mut next_active = Vec::new();
            let mut index = 0;
            while index + 1 < active.len() {
                partitions.fusions.push((active[index], active[index + 1]));
                next_active.push(number_of_partitions + partitions.fusions.len() - 1);
                index += 2;
            }
            if index < active.len() {
                next_active.push(active[index]);
            }
            active = next_active;
        }
    }
    decoder.set_partition_config(partitions);
    Ok(Box::new(RelabeledFusionBlossomDecoder {
        decoder,
        old_to_new,
        new_to_old,
    }))
}

#[cfg(feature = "fusion-blossom")]
struct RelabeledFusionBlossomDecoder {
    decoder: crate::FusionBlossomDecoder,
    old_to_new: Vec<usize>,
    new_to_old: Vec<Option<usize>>,
}

#[cfg(feature = "fusion-blossom")]
impl ObservableDecoder for RelabeledFusionBlossomDecoder {
    fn decode_obs(
        &mut self,
        syndrome: &[u8],
    ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
        let mut relabeled = vec![0; self.decoder.num_nodes()];
        for (old_id, &value) in syndrome.iter().enumerate() {
            if let Some(&new_id) = self.old_to_new.get(old_id)
                && new_id < relabeled.len()
            {
                relabeled[new_id] = value;
            }
        }
        self.decoder
            .decode_to_obs_mask(&relabeled)
            .map(pecos_decoder_core::obs_mask::ObsMask::from_u64)
            .map_err(|error| {
                if let crate::FusionBlossomError::NoMatching { mut detectors } = error {
                    for detector in &mut detectors {
                        *detector = self.new_to_old[*detector]
                            .expect("no-matching defects are mapped detector vertices");
                    }
                    detectors.sort_unstable();
                    crate::FusionBlossomError::NoMatching { detectors }.into()
                } else {
                    error.into()
                }
            })
    }
}

#[cfg(not(feature = "fusion-blossom"))]
fn build_fusion_blossom(
    _dem: &str,
    _config: FusionBlossomConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("fusion_blossom", "fusion-blossom")
}

#[cfg(feature = "fusion-blossom")]
fn ordered_time_key(time: f64) -> u64 {
    const SIGN_MASK: u64 = 1 << 63;

    let truncated = (time * 1000.0).trunc();
    let normalized = if truncated == 0.0 || truncated.is_nan() {
        0.0
    } else {
        truncated
    };
    let bits = normalized.to_bits();
    if bits & SIGN_MASK == 0 {
        bits ^ SIGN_MASK
    } else {
        !bits
    }
}

#[cfg(feature = "fusion-blossom")]
fn build_perturbed_fusion_blossom(
    dem: &str,
    config: &PerturbedFusionBlossomConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::perturbed::{PerturbedConfig as CoreConfig, build_perturbed_ensemble};

    let core_config = CoreConfig {
        k: config.k,
        sigma: config.sigma,
        seed: config.seed,
    };
    let decoder = build_perturbed_ensemble(dem, &core_config, |member_dem| {
        Ok(Box::new(
            crate::FusionBlossomDecoder::from_dem_correlated(member_dem)
                .map_err(DecoderError::from)?,
        ))
    })?;
    Ok(Box::new(decoder))
}

#[cfg(not(feature = "fusion-blossom"))]
fn build_perturbed_fusion_blossom(
    _dem: &str,
    _config: &PerturbedFusionBlossomConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("perturbed_fb_corr", "fusion-blossom")
}

#[cfg(feature = "ldpc")]
pub(super) fn ldpc_bp_schedule(schedule: SpecBpSchedule) -> LdpcBpSchedule {
    match schedule {
        SpecBpSchedule::Serial => LdpcBpSchedule::Serial,
        SpecBpSchedule::Parallel => LdpcBpSchedule::Parallel,
        SpecBpSchedule::SerialRelative => LdpcBpSchedule::SerialRelative,
    }
}

#[cfg(feature = "ldpc")]
fn build_bp_osd(
    dem: &str,
    config: &BpOsdConfig,
) -> Result<Box<pecos_decoder_core::CheckMatrixObservableDecoder<crate::BpOsdDecoder>>, DecoderError>
{
    let (matrix, support) = merged_dem_matrix(dem, config.error_rate)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
    let bp_method = if config.ms_scaling_factor.is_some() {
        crate::BpMethod::MinimumSum
    } else {
        crate::BpMethod::ProductSum
    };
    let osd_method = if config.osd_order == 0 {
        crate::OsdMethod::Osd0
    } else {
        crate::OsdMethod::OsdCs
    };
    let decoder = crate::BpOsdDecoder::new(
        &sparse,
        None,
        Some(&matrix.error_priors),
        config.max_iter,
        bp_method,
        ldpc_bp_schedule(config.bp_schedule),
        config.ms_scaling_factor.unwrap_or(1.0),
        osd_method,
        config.osd_order,
        crate::InputVectorType::Syndrome,
        None,
        None,
        config.random_schedule_seed,
    )
    .map_err(DecoderError::from)?;
    Ok(Box::new(
        pecos_decoder_core::CheckMatrixObservableDecoder::new(decoder, matrix)
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "ldpc"))]
fn build_bp_osd(
    _dem: &str,
    _config: &BpOsdConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("bp_osd", "ldpc")
}

#[cfg(feature = "ldpc")]
fn build_bp_lsd(
    dem: &str,
    config: &BpLsdConfig,
) -> Result<Box<pecos_decoder_core::CheckMatrixObservableDecoder<crate::BpLsdDecoder>>, DecoderError>
{
    let (matrix, support) = merged_dem_matrix(dem, config.error_rate)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
    let bp_method = if config.ms_scaling_factor.is_some() {
        crate::BpMethod::MinimumSum
    } else {
        crate::BpMethod::ProductSum
    };
    let decoder = crate::BpLsdDecoder::new(
        &sparse,
        None,
        Some(&matrix.error_priors),
        config.max_iter,
        bp_method,
        ldpc_bp_schedule(config.bp_schedule),
        config.ms_scaling_factor.unwrap_or(1.0),
        crate::bp_lsd_defaults::lsd_method_for_order(config.lsd_order),
        config.lsd_order,
        config.bits_per_step,
        crate::InputVectorType::Syndrome,
        None,
        None,
        config.random_schedule_seed,
    )
    .map_err(DecoderError::from)?;
    Ok(Box::new(
        pecos_decoder_core::CheckMatrixObservableDecoder::new(decoder, matrix)
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "ldpc"))]
fn build_bp_lsd(
    _dem: &str,
    _config: &BpLsdConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("bp_lsd", "ldpc")
}

#[cfg(feature = "ldpc")]
fn build_belief_find(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let (matrix, support) = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
    let decoder = crate::BeliefFindDecoder::new(
        &sparse,
        None,
        Some(&matrix.error_priors),
        100,
        crate::BpMethod::ProductSum,
        1.0,
        LdpcBpSchedule::Parallel,
        None,
        None,
        None,
        crate::UfMethod::Inversion,
        0,
    )
    .map_err(DecoderError::from)?;
    Ok(Box::new(
        pecos_decoder_core::CheckMatrixObservableDecoder::new(decoder, matrix)
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "ldpc"))]
fn build_belief_find(_dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("belief_find", "ldpc")
}

#[cfg(feature = "ldpc")]
fn build_union_find(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let (matrix, support) = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
    let decoder = crate::UnionFindDecoder::new(&sparse, crate::UfMethod::Inversion)
        .map_err(DecoderError::from)?;
    let llrs = matrix
        .error_priors
        .iter()
        .map(|&probability| ((1.0 - probability) / probability).ln())
        .collect();
    Ok(Box::new(
        crate::WeightedUnionFindDecoder::new(decoder, matrix, llrs)
            .map_err(internal)?
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "ldpc"))]
fn build_union_find(_dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("union_find", "ldpc")
}

/// DEM check matrix for the BP families that merge duplicate symptoms
/// (Relay-BP, min-sum, BP-OSD, BP-LSD). A uniform `error_rate` replaces every
/// original line's probability before merging, so a group of k identical lines
/// receives the k-fold independent XOR of the rate.
#[cfg(any(feature = "relay-bp", feature = "ldpc"))]
fn merged_dem_matrix(
    dem: &str,
    error_rate: Option<f64>,
) -> Result<pecos_decoder_core::DemCheckMatrix, DecoderError> {
    let mut matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem)?;
    if let Some(rate) = error_rate {
        if !(0.0..=1.0).contains(&rate) {
            return Err(DecoderError::MatrixError(format!(
                "error_rate must be finite and in [0, 1], got {rate}"
            )));
        }
        matrix.error_priors.fill(rate);
    }
    Ok(matrix.merge_duplicate_symptoms())
}

#[cfg(feature = "guided-frontier")]
impl GuidedFrontierConfig {
    /// Compile a decoder from the complete sparse error mechanisms and detector IDs.
    ///
    /// # Errors
    ///
    /// Returns an error if the model or requested helper detector IDs are invalid.
    pub fn build_from_sparse_dem(
        &self,
        dem: &pecos_decoder_core::dem::SparseDem,
    ) -> Result<pecos_guided_frontier::GuidedFrontierDecoder, DecoderError> {
        use super::config::GuidedFrontierSectors;
        let helpers = match &self.sectors {
            GuidedFrontierSectors::Auto => None,
            GuidedFrontierSectors::AllTarget => Some(&[][..]),
            GuidedFrontierSectors::HelperIds(ids) => Some(ids.as_slice()),
        };
        let sectors = pecos_guided_frontier::resolve_sectors(dem, helpers)?;
        pecos_guided_frontier::GuidedFrontierDecoder::from_sparse_dem(dem, &sectors)
    }
}

#[cfg(feature = "guided-frontier")]
fn build_guided_frontier(
    dem: &str,
    config: &GuidedFrontierConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let model = pecos_decoder_core::dem::SparseDem::from_dem_str(dem)?;
    Ok(Box::new(config.build_from_sparse_dem(&model)?))
}

#[cfg(not(feature = "guided-frontier"))]
fn build_guided_frontier(
    _dem: &str,
    _config: &GuidedFrontierConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("guided-frontier-rust", "guided-frontier")
}

#[cfg(feature = "relay-bp")]
fn build_relay_bp(
    dem: &str,
    config: &RelayBpConfig,
) -> Result<
    Box<pecos_decoder_core::CheckMatrixObservableDecoder<crate::RelayBpDecoder>>,
    DecoderError,
> {
    let (matrix, support) = merged_dem_matrix(dem, config.error_rate)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let stopping = match config.stopping_criterion {
        RelayStoppingCriterion::PreIter => crate::StoppingCriterion::PreIter,
        RelayStoppingCriterion::All => crate::StoppingCriterion::All,
        RelayStoppingCriterion::FirstConvergence => {
            crate::StoppingCriterion::NConv { stop_after: 1 }
        }
        RelayStoppingCriterion::NConvergences(stop_after) => {
            crate::StoppingCriterion::NConv { stop_after }
        }
    };
    let decoder = crate::RelayBpBuilder::new(&matrix.check_matrix.view())
        .error_priors(&matrix.error_priors)
        .alpha(config.alpha)
        .alpha_iteration_scaling_factor(config.alpha_iteration_scaling_factor)
        .gamma0(config.gamma0)
        .pre_iter(config.pre_iter)
        .num_sets(config.num_sets)
        .set_max_iter(config.set_max_iter)
        .gamma_dist_interval(config.gamma_dist_interval)
        .stopping_criterion(stopping)
        .seed(config.seed)
        .build()
        .map_err(DecoderError::from)?;
    Ok(Box::new(
        pecos_decoder_core::CheckMatrixObservableDecoder::new(decoder, matrix)
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "relay-bp"))]
fn build_relay_bp(
    _dem: &str,
    _config: &RelayBpConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("relay_bp", "relay-bp")
}

#[cfg(feature = "relay-bp")]
fn build_min_sum_bp(
    dem: &str,
    config: &MinSumBpConfig,
) -> Result<
    Box<pecos_decoder_core::CheckMatrixObservableDecoder<crate::MinSumBpDecoder>>,
    DecoderError,
> {
    let (matrix, support) = merged_dem_matrix(dem, config.error_rate)?.reduce_support();
    matrix.ensure_nonempty_support()?;
    let decoder = crate::MinSumBpBuilder::new(&matrix.check_matrix.view())
        .error_priors(&matrix.error_priors)
        .max_iter(config.max_iter)
        .alpha(config.alpha)
        .build()
        .map_err(DecoderError::from)?;
    Ok(Box::new(
        pecos_decoder_core::CheckMatrixObservableDecoder::new(decoder, matrix)
            .with_support(support)
            .map_err(internal)?,
    ))
}

#[cfg(not(feature = "relay-bp"))]
fn build_min_sum_bp(
    _dem: &str,
    _config: &MinSumBpConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("min_sum_bp", "relay-bp")
}

#[cfg(feature = "uf")]
fn build_pecos_uf(
    dem: &str,
    preset: PecosUfPreset,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    match preset {
        PecosUfPreset::Fast => Ok(Box::new(crate::UfDecoder::from_dem(
            dem,
            crate::UfDecoderConfig::fast(),
        )?)),
        PecosUfPreset::Balanced | PecosUfPreset::Accurate => build_correlated_uf(dem),
        PecosUfPreset::Bp => Ok(Box::new(crate::BpUfDecoder::from_dem(
            dem,
            crate::BpUfConfig::balanced(),
        )?)),
        PecosUfPreset::BpSerial => Ok(Box::new(crate::BpUfDecoder::from_dem(
            dem,
            crate::BpUfConfig::accurate(),
        )?)),
    }
}

#[cfg(feature = "uf")]
fn build_correlated_uf(dem: &str) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::correlation_table::CorrelationTable;
    use pecos_decoder_core::two_pass_decoder::TwoPassDecoder;
    use std::collections::BTreeMap;

    let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(dem)?;
    let mut edge_index_map = BTreeMap::new();
    let mut base_weights = Vec::with_capacity(graph.edges.len());
    for (index, edge) in graph.edges.iter().enumerate() {
        base_weights.push(edge.weight);
        edge_index_map.insert(
            edge.node2.map_or((edge.node1, u32::MAX), |node2| {
                ordered_edge(edge.node1, node2)
            }),
            index,
        );
    }
    let correlations = CorrelationTable::from_dem_str(dem, &edge_index_map, graph.edges.len())?;
    crate::UfDecoder::check_non_negative_weights(&graph)?;
    let decoder =
        crate::UfDecoder::from_matching_graph(&graph, crate::UfDecoderConfig::balanced())?;
    Ok(Box::new(TwoPassDecoder::new(
        decoder,
        base_weights,
        correlations,
    )))
}

#[cfg(not(feature = "uf"))]
fn build_pecos_uf(
    _dem: &str,
    _preset: PecosUfPreset,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("pecos_uf", "uf")
}

#[cfg(all(feature = "uf", feature = "fusion-blossom"))]
fn build_belief_matching(
    dem: &str,
    config: &BeliefMatchingConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    match config.mode {
        BeliefMatchingMode::Hybrid => Err(DecoderError::InvalidConfiguration(
            "belief_matching_hybrid requires DecodeModel::HybridDem".to_string(),
        )),
        mode => build_belief_matching_with_dems(dem, dem, mode),
    }
}

#[cfg(all(feature = "uf", feature = "fusion-blossom"))]
fn build_belief_matching_hybrid(
    full: &str,
    decomposed: &str,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    build_belief_matching_with_dems(full, decomposed, BeliefMatchingMode::Hybrid)
}

#[cfg(all(feature = "uf", feature = "fusion-blossom"))]
fn build_belief_matching_with_dems(
    bp_dem: &str,
    matching_dem: &str,
    mode: BeliefMatchingMode,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::bp_matching::BpMatchingDecoder;
    use pecos_decoder_core::correlation_table::CorrelationTable;
    use std::collections::BTreeMap;

    // Build the matching graph before BP: `from_dem_str` rejects any mechanism prior
    // above 0.5, so these families report it as the other Fusion Blossom families do.
    let graph = pecos_decoder_core::DemMatchingGraph::from_dem_str(matching_dem)?;
    graph.ensure_observables_fit_u64()?;
    let bp = match mode {
        BeliefMatchingMode::MatchingGraphBp => {
            crate::BpUfDecoder::from_dem(bp_dem, crate::BpUfConfig::matching_bp())?
        }
        BeliefMatchingMode::Hybrid => {
            crate::BpUfDecoder::from_dual_dem(bp_dem, matching_dem, crate::BpUfConfig::balanced())?
        }
        BeliefMatchingMode::Standard | BeliefMatchingMode::Correlated => {
            crate::BpUfDecoder::from_dem(bp_dem, crate::BpUfConfig::balanced())?
        }
    };
    let engine_config = FusionBlossomEngineConfig {
        num_nodes: Some(graph.num_detectors),
        num_observables: graph.num_observables,
        ..Default::default()
    };
    let mut matching =
        crate::FusionBlossomDecoder::new(engine_config).map_err(DecoderError::from)?;
    let correlated = !matches!(mode, BeliefMatchingMode::Standard);
    if correlated {
        let mut edge_index_map = BTreeMap::new();
        for (index, edge) in graph.edges.iter().enumerate() {
            let key = add_fusion_edge(&mut matching, edge)?;
            edge_index_map.insert(key, index);
        }
        let correlations =
            CorrelationTable::from_dem_str(matching_dem, &edge_index_map, graph.edges.len())?;
        Ok(Box::new(BpMatchingDecoder::with_correlations(
            matching,
            bp,
            correlations,
        )))
    } else {
        for edge in &graph.edges {
            add_fusion_edge(&mut matching, edge)?;
        }
        Ok(Box::new(BpMatchingDecoder::new(matching, bp)))
    }
}

#[cfg(all(feature = "uf", feature = "fusion-blossom"))]
fn add_fusion_edge(
    decoder: &mut crate::FusionBlossomDecoder,
    edge: &pecos_decoder_core::dem::MatchingEdge,
) -> Result<(u32, u32), DecoderError> {
    let observables: Vec<usize> = edge
        .observables
        .iter()
        .map(|&value| value as usize)
        .collect();
    if let Some(node2) = edge.node2 {
        decoder
            .add_edge(
                edge.node1 as usize,
                node2 as usize,
                &observables,
                Some(edge.weight),
            )
            .map_err(DecoderError::from)?;
        Ok(ordered_edge(edge.node1, node2))
    } else {
        decoder
            .add_boundary_edge(edge.node1 as usize, &observables, Some(edge.weight))
            .map_err(DecoderError::from)?;
        Ok((edge.node1, u32::MAX))
    }
}

#[cfg(any(feature = "uf", feature = "fusion-blossom"))]
fn ordered_edge(node1: u32, node2: u32) -> (u32, u32) {
    if node1 <= node2 {
        (node1, node2)
    } else {
        (node2, node1)
    }
}

#[cfg(not(feature = "uf"))]
fn build_belief_matching(
    _dem: &str,
    _config: &BeliefMatchingConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("belief_matching", "uf")
}

#[cfg(all(feature = "uf", not(feature = "fusion-blossom")))]
fn build_belief_matching(
    _dem: &str,
    _config: &BeliefMatchingConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("belief_matching", "fusion-blossom")
}

#[cfg(not(feature = "uf"))]
fn build_belief_matching_hybrid(
    _full: &str,
    _decomposed: &str,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("belief_matching_hybrid", "uf")
}

#[cfg(all(feature = "uf", not(feature = "fusion-blossom")))]
fn build_belief_matching_hybrid(
    _full: &str,
    _decomposed: &str,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("belief_matching_hybrid", "fusion-blossom")
}

#[cfg(feature = "uf")]
fn build_windowed(
    dem: &str,
    config: &WindowedConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let dem = StructuredDem::from_dem_str(dem)?;
    build_windowed_structured(&dem, config)
}

#[cfg(feature = "uf")]
fn build_windowed_structured(
    dem: &StructuredDem,
    config: &WindowedConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let decoder = crate::StreamingWindowedDecoder::from_structured_dem(
        dem,
        WindowedEngineConfig {
            step: config.step_size,
            buffer: config.buffer_size,
        },
        |window| build_window_inner(window, &config.inner),
    )?;
    Ok(Box::new(decoder))
}

#[cfg(feature = "uf")]
fn build_window_inner(
    window: &pecos_decoder_core::window::CommitWindow,
    inner: &DecoderSpec,
) -> Result<Box<dyn pecos_decoder_core::EdgeDecoder>, DecoderError> {
    match inner {
        DecoderSpec::PecosUf(PecosUfConfig {
            preset: PecosUfPreset::Fast,
            ..
        }) => Ok(Box::new(crate::UfDecoder::from_commit_window(
            window,
            crate::UfDecoderConfig::fast(),
        )?)),
        DecoderSpec::PyMatching(config) => build_window_matching(window, config),
        _ => Err(DecoderError::InvalidConfiguration(format!(
            "windowed does not support inner {inner:?}"
        ))),
    }
}

#[cfg(all(feature = "uf", feature = "pymatching"))]
fn build_window_matching(
    window: &pecos_decoder_core::window::CommitWindow,
    config: &PyMatchingConfig,
) -> Result<Box<dyn pecos_decoder_core::EdgeDecoder>, DecoderError> {
    let mut decoder =
        pecos_pymatching::PyMatchingEdgeDecoder::from_commit_window(window, config.correlated)?;
    if let Some(probability) = config.error_probability {
        decoder.set_all_error_probabilities(probability)?;
    }
    Ok(Box::new(decoder))
}

#[cfg(all(feature = "uf", not(feature = "pymatching")))]
fn build_window_matching(
    _window: &pecos_decoder_core::window::CommitWindow,
    _config: &PyMatchingConfig,
) -> Result<Box<dyn pecos_decoder_core::EdgeDecoder>, DecoderError> {
    Err(DecoderError::BackendUnavailable {
        family: "pymatching",
        required_feature: "pymatching",
    })
}

#[cfg(not(feature = "uf"))]
fn build_windowed(
    _dem: &str,
    _config: &WindowedConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("windowed", "uf")
}

#[cfg(not(feature = "uf"))]
fn build_windowed_structured(
    _dem: &StructuredDem,
    _config: &WindowedConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("windowed", "uf")
}

#[cfg(feature = "mwpf")]
fn build_mwpf(dem: &str, config: &MwpfConfig) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let solver_type = match config.solver_type {
        SpecMwpfSolverType::UnionFind => MwpfEngineSolverType::UnionFind,
        SpecMwpfSolverType::SingleHair => MwpfEngineSolverType::SingleHair,
        SpecMwpfSolverType::BpHybrid => MwpfEngineSolverType::BpHybrid,
        SpecMwpfSolverType::JointSingleHair => MwpfEngineSolverType::JointSingleHair,
    };
    Ok(Box::new(
        crate::MwpfDecoder::from_dem(
            dem,
            MwpfEngineConfig {
                solver_type,
                cluster_node_limit: config.cluster_node_limit,
                timeout: config.timeout,
                only_solve_primal_once: config.only_solve_primal_once,
            },
        )
        .map_err(DecoderError::from)?,
    ))
}

#[cfg(not(feature = "mwpf"))]
fn build_mwpf(
    _dem: &str,
    _config: &MwpfConfig,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("mwpf", "mwpf")
}

fn build_perturbed(
    dem: &str,
    config: &PerturbedConfig,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::perturbed::{PerturbedConfig as CoreConfig, build_perturbed_ensemble};

    let decoder = build_perturbed_ensemble(
        dem,
        &CoreConfig {
            k: config.k,
            sigma: config.sigma,
            seed: config.seed,
        },
        |member_dem| {
            build_in_context(
                &config.inner,
                &DecodeModel::SingleDem(member_dem.to_string()),
                context,
            )
        },
    )?;
    Ok(Box::new(decoder))
}

fn build_perturbed_structured(
    dem: &StructuredDem,
    config: &PerturbedConfig,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    use pecos_decoder_core::perturbed::{PerturbedConfig as CoreConfig, build_perturbed_ensemble};

    let core_config = CoreConfig {
        k: config.k,
        sigma: config.sigma,
        seed: config.seed,
    };
    let inner = config.inner.clone();
    let decoder = build_perturbed_ensemble(&dem.to_dem_string(), &core_config, |member_dem| {
        let mut member = StructuredDem::from_dem_str(member_dem)?;
        member
            .detector_fault_sectors
            .clone_from(&dem.detector_fault_sectors);
        build_in_context(&inner, &DecodeModel::StructuredDem(member), context)
    })?;
    Ok(Box::new(decoder))
}

#[cfg(feature = "uf")]
fn build_beamsearch(
    dem: &str,
    config: &BeamSearchConfig,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let dem = StructuredDem::from_dem_str(dem)?;
    build_beamsearch_structured(&dem, config, context)
}

#[cfg(feature = "uf")]
fn build_beamsearch_structured(
    dem: &StructuredDem,
    config: &BeamSearchConfig,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    let resolved = resolve_beamsearch_config(config);
    let engine_config = BeamSearchEngineConfig {
        beam_width: config.beam_width,
        perturbation_sigma: config.perturbation_sigma,
        seed: config.seed,
        window: BeamWindowConfig {
            step_size: config.step_size,
            buffer_size: resolved.buffer_size,
            seam_half_width: 0,
            core_extend: 0,
            commit_weight_max: resolved.commit_weight_max,
        },
    };
    let phase2 = config.phase2.clone();
    let decoder = crate::BeamSearchWindowedDecoder::from_structured_dem(
        dem,
        engine_config,
        |sub_dem| {
            ensure_graphlike_matching_model("beamsearch phase-1 window", sub_dem)?;
            crate::UfDecoder::from_dem(sub_dem, crate::UfDecoderConfig::windowed())
        },
        Some(|model: &StructuredDem| {
            build_in_context(&phase2, &DecodeModel::StructuredDem(model.clone()), context)
        }),
    )?;
    Ok(Box::new(decoder))
}

#[cfg(not(feature = "uf"))]
fn build_beamsearch(
    _dem: &str,
    _config: &BeamSearchConfig,
    _context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("beamsearch", "uf")
}

#[cfg(not(feature = "uf"))]
fn build_beamsearch_structured(
    _dem: &StructuredDem,
    _config: &BeamSearchConfig,
    _context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    unavailable("beamsearch", "uf")
}

fn build_ensemble(
    model: &DecodeModel,
    config: &EnsembleConfig,
    context: &ProjectionContext,
) -> Result<Box<dyn ObservableDecoder>, DecoderError> {
    if config.members.is_empty() {
        return Err(DecoderError::InvalidConfiguration(
            "ensemble needs at least one decoder".to_string(),
        ));
    }
    let members = config
        .members
        .iter()
        .enumerate()
        .map(|(index, member)| build_in_context(member, model, &context.member(index)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Box::new(
        pecos_decoder_core::ensemble::EnsembleDecoder::new(members),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "ldpc")]
    #[test]
    fn weighted_union_find_llr_mismatch_is_rejected_at_construction() {
        let matrix =
            pecos_decoder_core::DemCheckMatrix::from_dem_str("error(0.1) D0 L0\nerror(0.2) D1")
                .unwrap();
        let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
        let inner = crate::UnionFindDecoder::new(&sparse, crate::UfMethod::Inversion).unwrap();
        assert!(matches!(
            crate::WeightedUnionFindDecoder::new(inner, matrix, vec![1.0]),
            Err(crate::LdpcError::InvalidInput(_))
        ));
        let mut built = build_union_find("error(0.1) D0 L0\nerror(0.2) D1").unwrap();
        assert_eq!(built.decode_obs(&[1, 0]).unwrap().to_u64(), Some(1));
    }

    #[test]
    fn model_dimensions_guard_all_entry_points() {
        struct AcceptsAnything;
        impl ObservableDecoder for AcceptsAnything {
            fn decode_obs(
                &mut self,
                _: &[u8],
            ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
                Ok(pecos_decoder_core::obs_mask::ObsMask::new())
            }
        }
        let mut decoder = ModelDimensionDecoder {
            inner: Box::new(AcceptsAnything),
            num_detectors: 3,
        };
        for actual in [1, 4] {
            let syndrome = vec![0; actual];
            for error in [
                decoder.decode_obs(&syndrome).err(),
                decoder.decode_to_observables(&syndrome).err(),
                decoder
                    .decode_batch_to_observables(&syndrome, 1, actual)
                    .err(),
            ] {
                assert!(
                    matches!(error, Some(DecoderError::InvalidDimensions { expected: 3, actual: n }) if n == actual)
                );
            }
        }
    }

    #[test]
    fn model_dimensions_guard_batch_buffer_length() {
        struct AcceptsAnything;
        impl ObservableDecoder for AcceptsAnything {
            fn decode_obs(
                &mut self,
                _: &[u8],
            ) -> Result<pecos_decoder_core::obs_mask::ObsMask, DecoderError> {
                Ok(pecos_decoder_core::obs_mask::ObsMask::new())
            }
        }
        let mut decoder = ModelDimensionDecoder {
            inner: Box::new(AcceptsAnything),
            num_detectors: 3,
        };
        for actual in [5, 7] {
            let shots = vec![0; actual];
            assert!(matches!(
                decoder.decode_batch_to_observables(&shots, 2, 3),
                Err(DecoderError::BatchSizeMismatch { expected: 6, actual: n }) if n == actual
            ));
        }
        assert!(matches!(
            decoder.decode_batch_to_observables(&[0; 6], usize::MAX, 3),
            Err(DecoderError::InvalidSyndrome(_))
        ));
        assert_eq!(
            decoder
                .decode_batch_to_observables(&[0; 6], 2, 3)
                .unwrap()
                .len(),
            2
        );
    }

    #[cfg(feature = "ldpc")]
    #[test]
    fn bp_lsd_spec_growth_options_reach_inner_decoder() {
        let dem = "error(0.1) D0\nerror(0.1) D1 L0\nerror(0.1) D0 D1";
        for (order, method) in [(0, crate::OsdMethod::Osd0), (2, crate::OsdMethod::OsdCs)] {
            for bits in [0, 2] {
                // Also covers the settings produced by the Python bp_lsd factory.
                let built = build_bp_lsd(
                    dem,
                    &BpLsdConfig {
                        lsd_order: order,
                        bits_per_step: bits,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(built.decoder.lsd_order(), order);
                assert_eq!(built.decoder.lsd_method(), method);
                let expected_bits = if bits == 0 {
                    built.decoder.bit_count()
                } else {
                    bits
                };
                assert_eq!(built.decoder.bits_per_step(), expected_bits);
            }
        }
    }

    #[cfg(all(feature = "relay-bp", feature = "ldpc"))]
    #[test]
    fn exact_support_spec_paths() {
        let dem = "error(1) D0 L0\nerror(0) D1 L1\nerror(0.1) D2 L2\nerror(1) L65\ndetector D3";
        for name in ["relay_bp", "min_sum_bp", "bp_osd", "bp_lsd", "belief_find"] {
            let spec = DecoderSpec::parse(name).unwrap();
            let mut decoder = spec.build(&DecodeModel::SingleDem(dem.into())).unwrap();
            let obs = decoder.decode_obs(&[1, 0, 1, 0]).unwrap();
            assert!(obs.get(0) && obs.get(2) && obs.get(65), "{name}");
            assert!(!obs.get(1), "{name}");
            let error = decoder.decode_obs(&[1, 1, 0, 1]).unwrap_err();
            assert!(
                matches!(&error, DecoderError::InvalidSyndrome(message) if message.contains("detector 1") && message.contains("2 dead detectors")),
                "{name}: {error}"
            );
            assert!(matches!(
                decoder.decode_obs(&[0]),
                Err(DecoderError::InvalidDimensions { .. })
            ));
            assert!(matches!(
                decoder.decode_obs(&[2, 0, 0, 0]),
                Err(DecoderError::InvalidSyndrome(_))
            ));
            assert!(matches!(
                spec.build(&DecodeModel::SingleDem(String::new())),
                Err(DecoderError::InvalidConfiguration(message)) if message.contains("no uncertain error mechanism remains")
            ));
        }
        for rate in [0.0, 1.0] {
            assert!(matches!(
                build_relay_bp(
                    dem,
                    &RelayBpConfig {
                        error_rate: Some(rate),
                        ..Default::default()
                    }
                ),
                Err(DecoderError::InvalidConfiguration(message)) if message.contains("no uncertain error mechanism remains")
            ));
            assert!(matches!(
                build_min_sum_bp(
                    dem,
                    &MinSumBpConfig {
                        error_rate: Some(rate),
                        ..Default::default()
                    }
                ),
                Err(DecoderError::InvalidConfiguration(message)) if message.contains("no uncertain error mechanism remains")
            ));
            assert!(matches!(
                build_bp_osd(
                    dem,
                    &BpOsdConfig {
                        error_rate: Some(rate),
                        ..Default::default()
                    }
                ),
                Err(DecoderError::InvalidConfiguration(message)) if message.contains("no uncertain error mechanism remains")
            ));
            assert!(matches!(
                build_bp_lsd(
                    dem,
                    &BpLsdConfig {
                        error_rate: Some(rate),
                        ..Default::default()
                    }
                ),
                Err(DecoderError::InvalidConfiguration(message)) if message.contains("no uncertain error mechanism remains")
            ));
        }
    }

    // Structural regression guards: inspect the actual decoder built by each spec path.
    #[cfg(feature = "relay-bp")]
    #[test]
    fn relay_spec_merged_column_count() {
        let dem = "error(0.1) D0 L0\nerror(0.2) D0 L0\nerror(0.3) D1 L1";
        let decoder = build_relay_bp(dem, &RelayBpConfig::default()).unwrap();
        assert_eq!(decoder.decoder.bit_count(), 2);
        assert_eq!(decoder.dem.num_mechanisms, 2);
        assert_eq!(decoder.dem.observable_matrix.ncols(), 2);
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn min_sum_spec_merged_column_count() {
        let dem = "error(0.1) D0 L0\nerror(0.2) D0 L0\nerror(0.3) D1 L1";
        let decoder = build_min_sum_bp(dem, &MinSumBpConfig::default()).unwrap();
        assert_eq!(decoder.decoder.bit_count(), 2);
        assert_eq!(decoder.dem.num_mechanisms, 2);
        assert_eq!(decoder.dem.observable_matrix.ncols(), 2);
    }

    // Red/green: BP-OSD and BP-LSD merge duplicates and apply overrides per original line.
    #[cfg(feature = "ldpc")]
    #[test]
    fn bp_osd_lsd_spec_merge_duplicates_before_building() {
        let dem = "error(0.1) D0 D1 L0\nerror(0.2) D0 D1 L0\nerror(0.3) D2 L1";
        let osd = build_bp_osd(
            dem,
            &BpOsdConfig {
                error_rate: Some(0.25),
                ..Default::default()
            },
        )
        .unwrap();
        let lsd = build_bp_lsd(
            dem,
            &BpLsdConfig {
                error_rate: Some(0.25),
                ..Default::default()
            },
        )
        .unwrap();
        for (bits, matrix) in [
            (osd.decoder.bit_count(), &osd.dem),
            (lsd.decoder.bit_count(), &lsd.dem),
        ] {
            assert_eq!(bits, 2);
            assert_eq!(matrix.num_mechanisms, 2);
            assert_eq!(matrix.observable_matrix.ncols(), 2);
            assert_eq!(matrix.error_priors, [0.375, 0.25]);
        }
        for spec in [
            DecoderSpec::BpOsd(BpOsdConfig::default()),
            DecoderSpec::BpLsd(BpLsdConfig::default()),
        ] {
            let mut decoder = spec.build(&DecodeModel::SingleDem(dem.into())).unwrap();
            for (syndrome, expected) in [([1, 1, 0], 1), ([0, 0, 1], 2), ([1, 1, 1], 3)] {
                assert_eq!(
                    decoder.decode_obs(&syndrome).unwrap().to_u64(),
                    Some(expected)
                );
            }
        }
    }

    // Compatibility: without duplicates, BP-OSD/LSD match the unmerged raw-matrix path.
    #[cfg(feature = "ldpc")]
    #[test]
    fn unique_dem_bp_osd_lsd_compatibility() {
        // On [1, 1] the DEM priors favour columns 0 + 2 (observables 0 and 1) and a
        // uniform 0.15 favours column 1 (observable 1), so a dropped override shows.
        let dem = "error(0.4) D0 L0\nerror(0.01) D0 D1 L1\nerror(0.4) D1 L1";
        for error_rate in [None, Some(0.15)] {
            let matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem).unwrap();
            let priors =
                error_rate.map_or_else(|| matrix.error_priors.clone(), |rate| vec![rate; 3]);
            let sparse = crate::SparseMatrix::from_dense(&matrix.check_matrix.view());
            let raw_osd = crate::BpOsdDecoder::new(
                &sparse,
                None,
                Some(&priors),
                100,
                crate::BpMethod::ProductSum,
                LdpcBpSchedule::Parallel,
                1.0,
                crate::OsdMethod::Osd0,
                0,
                crate::InputVectorType::Syndrome,
                None,
                None,
                None,
            )
            .unwrap();
            let raw_lsd = crate::BpLsdBuilder::new(&sparse)
                .error_channel(priors.clone())
                .build()
                .unwrap();
            let mut originals: [Box<dyn ObservableDecoder>; 2] = [
                Box::new(pecos_decoder_core::CheckMatrixObservableDecoder::new(
                    raw_osd,
                    matrix.clone(),
                )),
                Box::new(pecos_decoder_core::CheckMatrixObservableDecoder::new(
                    raw_lsd, matrix,
                )),
            ];
            let specs = [
                DecoderSpec::BpOsd(BpOsdConfig {
                    error_rate,
                    ..Default::default()
                }),
                DecoderSpec::BpLsd(BpLsdConfig {
                    error_rate,
                    ..Default::default()
                }),
            ];
            for (original, spec) in originals.iter_mut().zip(specs) {
                let mut merged = spec.build(&DecodeModel::SingleDem(dem.into())).unwrap();
                for syndrome in [[0, 0], [1, 0], [0, 1], [1, 1]] {
                    assert_eq!(
                        merged.decode_obs(&syndrome).unwrap().to_u64(),
                        original.decode_obs(&syndrome).unwrap().to_u64()
                    );
                }
                let expected = if error_rate.is_some() { 2 } else { 3 };
                assert_eq!(merged.decode_obs(&[1, 1]).unwrap().to_u64(), Some(expected));
            }
        }
    }

    // Red/green: overrides apply per original line and both wrappers use merged observables.
    #[cfg(feature = "relay-bp")]
    #[test]
    fn relay_family_merges_before_building_decoder_and_observable_map() {
        let dem = "error(0.1) D0 D1 L0\nerror(0.2) D0 D1 L0\nerror(0.3) D2 L1";
        let matrix = merged_dem_matrix(dem, Some(0.25)).unwrap();
        assert_eq!(matrix.error_priors, [0.375, 0.25]);
        assert_eq!(matrix.num_mechanisms, 2);
        for spec in [
            DecoderSpec::RelayBp(RelayBpConfig {
                error_rate: Some(0.25),
                ..Default::default()
            }),
            DecoderSpec::MinSumBp(MinSumBpConfig {
                error_rate: Some(0.25),
                ..Default::default()
            }),
        ] {
            let mut decoder = spec.build(&DecodeModel::SingleDem(dem.into())).unwrap();
            for (syndrome, expected) in [([1, 1, 0], 1), ([0, 0, 1], 2), ([1, 1, 1], 3)] {
                assert_eq!(
                    decoder.decode_obs(&syndrome).unwrap().to_u64(),
                    Some(expected)
                );
            }
        }
    }

    // Red/green: merged duplicate mechanisms converge with the correct observable.
    #[cfg(feature = "relay-bp")]
    #[test]
    fn duplicate_dem_min_sum_converges() {
        let dem = "error(0.1) D0 D1 L0\nerror(0.1) D0 D1 L0";
        let matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem).unwrap();
        let syndrome = matrix.check_matrix.column(0).to_owned();
        let merged = matrix.merge_duplicate_symptoms();
        let mut merged_decoder = crate::MinSumBpBuilder::new(&merged.check_matrix.view())
            .error_priors(&merged.error_priors)
            .build()
            .unwrap();
        let result = merged_decoder.decode(&syndrome.view()).unwrap();
        assert!(result.converged);
        assert_eq!(result.decoding.to_vec(), [1]);

        let mut decoder = DecoderSpec::MinSumBp(MinSumBpConfig::default())
            .build(&DecodeModel::SingleDem(dem.to_string()))
            .unwrap();
        assert_eq!(decoder.decode_obs(&[1, 1]).unwrap().to_u64(), Some(1));
    }

    // Compatibility: the spec path agrees with the original raw-matrix path.
    #[cfg(feature = "relay-bp")]
    #[test]
    fn unique_dem_relay_family_compatibility() {
        let dem = "error(0.1) D0 L0\nerror(0.2) D0 D1 L1\nerror(0.3) D1 L0 L1";
        for relay in [false, true] {
            let matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem).unwrap();
            let mut original: Box<dyn ObservableDecoder> = if relay {
                let inner = crate::RelayBpBuilder::new(&matrix.check_matrix.view())
                    .error_priors(&matrix.error_priors)
                    .build()
                    .unwrap();
                Box::new(pecos_decoder_core::CheckMatrixObservableDecoder::new(
                    inner, matrix,
                ))
            } else {
                let inner = crate::MinSumBpBuilder::new(&matrix.check_matrix.view())
                    .error_priors(&matrix.error_priors)
                    .build()
                    .unwrap();
                Box::new(pecos_decoder_core::CheckMatrixObservableDecoder::new(
                    inner, matrix,
                ))
            };
            let spec = if relay {
                DecoderSpec::RelayBp(RelayBpConfig::default())
            } else {
                DecoderSpec::MinSumBp(MinSumBpConfig::default())
            };
            let mut decoder = spec.build(&DecodeModel::SingleDem(dem.into())).unwrap();
            for syndrome in [[0, 0], [1, 0], [0, 1], [1, 1], [1, 0]] {
                assert_eq!(
                    decoder.decode_obs(&syndrome).unwrap(),
                    original.decode_obs(&syndrome).unwrap()
                );
            }
        }
    }

    #[cfg(feature = "uf")]
    const HYPEREDGE_DEM: &str = "error(0.1) D0 D1 D2 L0\nerror(0.05) D0\n";

    #[cfg(feature = "uf")]
    #[test]
    fn manually_constructed_windowed_spec_rejects_zero_step() {
        let spec = DecoderSpec::Windowed(WindowedConfig {
            step_size: 0,
            buffer_size: 1,
            inner: Box::new(DecoderSpec::PecosUf(PecosUfConfig {
                preset: PecosUfPreset::Fast,
                ..Default::default()
            })),
        });
        for model in [
            DecodeModel::SingleDem(String::new()),
            DecodeModel::StructuredDem(StructuredDem::from_dem_str("").unwrap()),
        ] {
            assert!(
                spec.build(&model)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("step must be at least 1")
            );
        }
    }

    #[cfg(feature = "uf")]
    #[test]
    fn windowed_spec_builds_from_structured_model() {
        let model = StructuredDem::from_dem_str(
            "error(0.1) D0 D1 L0\nerror(0.01) D0\ndetector(0, 0, 0) D0\ndetector(0, 0, 1) D1\nlogical_observable L0\n",
        )
        .unwrap();
        let spec = DecoderSpec::parse("windowed:step=1,buf=1,inner=pecos_uf").unwrap();
        let decoder = spec.build(&DecodeModel::StructuredDem(model)).unwrap();
        assert_eq!(decoder.num_detectors(), Some(2));
    }

    #[test]
    fn hyperedge_capable_decoders_are_not_classified_graphlike_only() {
        for spec in [
            DecoderSpec::BpOsd(BpOsdConfig::default()),
            DecoderSpec::Tesseract(TesseractConfig::default()),
            DecoderSpec::TesseractTrellis(TesseractTrellisConfig::default()),
            DecoderSpec::AStarFull,
        ] {
            assert!(
                !spec.requires_graphlike_model(),
                "{spec:?} must not be treated as graphlike-only",
            );
        }
    }

    #[test]
    fn composite_specs_are_not_classified_at_the_top_level() {
        // Windowing slices mechanisms per time window, so a top-level
        // hyperedge can become graphlike in every sub-model; classification
        // is leaf-only and the guard runs where the parser actually runs.
        for spec in [
            DecoderSpec::Windowed(WindowedConfig {
                step_size: 1,
                buffer_size: 1,
                inner: Box::new(DecoderSpec::PecosUf(PecosUfConfig {
                    preset: PecosUfPreset::Fast,
                    ..Default::default()
                })),
            }),
            DecoderSpec::BeamSearch(BeamSearchConfig::default()),
            DecoderSpec::Perturbed(PerturbedConfig {
                inner: Box::new(DecoderSpec::PecosUf(PecosUfConfig {
                    preset: PecosUfPreset::Fast,
                    ..Default::default()
                })),
                ..PerturbedConfig::default()
            }),
            DecoderSpec::Ensemble(EnsembleConfig {
                members: vec![DecoderSpec::PecosUf(PecosUfConfig {
                    preset: PecosUfPreset::Fast,
                    ..Default::default()
                })],
            }),
        ] {
            assert!(
                !spec.requires_graphlike_model(),
                "{spec:?} must defer graphlike classification to member builds",
            );
        }
    }

    #[cfg(feature = "uf")]
    #[test]
    fn windowed_refuses_irreducible_hyperedges_and_unsupported_inner() {
        let spec = DecoderSpec::parse("windowed:step=1,buf=1,inner=pecos_uf").unwrap();
        let dem =
            format!("{HYPEREDGE_DEM}detector(0,0,0) D0\ndetector(1,0,0) D1\ndetector(2,0,0) D2\n");
        let error = spec.build(&DecodeModel::SingleDem(dem)).err().unwrap();
        // contract: full-model projection now refuses before constructing commit windows.
        assert!(error.to_string().contains("1 irreducible errors"));
        assert!(error.to_string().contains("irreducible=drop"));
        let unsupported = DecoderSpec::parse("windowed:step=1,buf=1,inner=bp_osd").unwrap();
        let error = unsupported
            .build(&DecodeModel::SingleDem(DEM.to_string()))
            .err()
            .unwrap();
        assert!(error.to_string().contains("BpOsd"));
    }

    const DEM: &str = "error(0.1) D0 D1 L0\nerror(0.05) D1\n";

    // The wide-observable helpers below serve only feature-gated tests, so
    // they carry the union of their users' gates; a default-feature build
    // would otherwise see dead code.
    #[cfg(any(
        feature = "guided-frontier",
        feature = "pymatching",
        feature = "ldpc",
        feature = "relay-bp",
        feature = "tesseract",
        feature = "fusion-blossom",
        feature = "uf",
        feature = "mwpf"
    ))]
    fn width_dem(highest_observable: usize) -> String {
        format!("error(0.1) D0 L{highest_observable}\ndetector(0, 0, 0) D0\n")
    }

    #[cfg(any(
        feature = "guided-frontier",
        feature = "pymatching",
        feature = "ldpc",
        feature = "relay-bp"
    ))]
    fn assert_wide_correct(spec: &DecoderSpec) {
        for observable in [63, 64] {
            let mut decoder = spec
                .clone()
                .build(&DecodeModel::SingleDem(width_dem(observable)))
                .unwrap();
            assert!(
                decoder.decode_obs(&[1]).unwrap().get(observable),
                "{spec:?} did not preserve observable {observable}"
            );
        }
    }

    #[cfg(any(
        feature = "tesseract",
        feature = "fusion-blossom",
        feature = "uf",
        feature = "mwpf"
    ))]
    fn assert_64_then_65_rejected(spec: &DecoderSpec) {
        let mut decoder = spec
            .clone()
            .build(&DecodeModel::SingleDem(width_dem(63)))
            .unwrap();
        assert!(decoder.decode_obs(&[0]).unwrap().is_zero());
        let error = spec
            .build(&DecodeModel::SingleDem(width_dem(64)))
            .err()
            .expect("65-observable model must fail during construction");
        assert!(
            error.to_string().contains("64"),
            "unexpected error: {error}"
        );
    }

    #[cfg(feature = "guided-frontier")]
    #[test]
    fn guided_frontier_factory_preserves_helper_conditioning_and_wide_observables() {
        let spec = DecoderSpec::parse("guided-frontier-rust").unwrap();
        assert_wide_correct(&spec);
        let text = "error(0.05) D0\nerror(0.01) D0 ^ D1 L99\n";
        let spec = DecoderSpec::GuidedFrontier(GuidedFrontierConfig {
            sectors: super::super::config::GuidedFrontierSectors::HelperIds(vec![1]),
        });
        for model in [
            DecodeModel::SingleDem(text.to_owned()),
            DecodeModel::StructuredDem(StructuredDem::from_dem_str(text).unwrap()),
        ] {
            let mut decoder = spec.build(&model).unwrap();
            assert_eq!(decoder.num_detectors(), Some(2));
            assert!(decoder.decode_obs(&[1, 0]).unwrap().is_zero());
            assert!(decoder.decode_obs(&[1, 1]).unwrap().get(99));
        }
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn pymatching_and_wide_composites_preserve_64_and_65_observables() {
        let pymatching = DecoderSpec::PyMatching(PyMatchingConfig::default());
        assert_wide_correct(&pymatching);
        assert_wide_correct(&DecoderSpec::Perturbed(PerturbedConfig {
            inner: Box::new(pymatching.clone()),
            k: 1,
            ..PerturbedConfig::default()
        }));
        assert_wide_correct(&DecoderSpec::Ensemble(EnsembleConfig {
            members: vec![pymatching],
        }));
    }

    #[cfg(feature = "ldpc")]
    #[test]
    fn ldpc_family_preserves_64_and_65_observables() {
        for spec in [
            DecoderSpec::BpOsd(BpOsdConfig::default()),
            DecoderSpec::BpLsd(BpLsdConfig::default()),
            DecoderSpec::BeliefFind,
            DecoderSpec::UnionFind,
        ] {
            assert_wide_correct(&spec);
        }
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn relay_family_preserves_64_and_65_observables() {
        for spec in [
            DecoderSpec::RelayBp(RelayBpConfig::default()),
            DecoderSpec::MinSumBp(MinSumBpConfig::default()),
        ] {
            assert_wide_correct(&spec);
        }
    }

    #[cfg(feature = "tesseract")]
    #[test]
    fn tesseract_accepts_64_and_rejects_65_observables() {
        assert_64_then_65_rejected(&DecoderSpec::Tesseract(TesseractConfig::default()));
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn fusion_family_accepts_64_and_rejects_65_observables() {
        for spec in [
            DecoderSpec::FusionBlossom(FusionBlossomConfig::default()),
            DecoderSpec::KMwpm(KMwpmConfig::default()),
            DecoderSpec::PerturbedFusionBlossomCorrelated(PerturbedFusionBlossomConfig {
                k: 1,
                ..PerturbedFusionBlossomConfig::default()
            }),
        ] {
            assert_64_then_65_rejected(&spec);
        }
    }

    #[cfg(feature = "uf")]
    #[test]
    fn uf_and_windowed_families_accept_64_and_reject_65_observables() {
        for spec in [
            DecoderSpec::AStar(crate::spec::AStarConfig::default()),
            DecoderSpec::AStarFull,
            DecoderSpec::PecosUf(PecosUfConfig {
                preset: PecosUfPreset::Fast,
                ..Default::default()
            }),
            DecoderSpec::PecosUf(PecosUfConfig {
                preset: PecosUfPreset::Bp,
                ..Default::default()
            }),
            DecoderSpec::Windowed(WindowedConfig {
                step_size: 1,
                buffer_size: 1,
                inner: Box::new(DecoderSpec::PecosUf(PecosUfConfig {
                    preset: PecosUfPreset::Fast,
                    ..Default::default()
                })),
            }),
            DecoderSpec::BeamSearch(BeamSearchConfig {
                beam_width: 1,
                // compatibility: keep this UF-only test independent of PyMatching.
                phase2: Box::new(DecoderSpec::PecosUf(PecosUfConfig::default())),
                ..BeamSearchConfig::default()
            }),
        ] {
            assert_64_then_65_rejected(&spec);
        }
    }

    #[cfg(all(feature = "uf", feature = "fusion-blossom"))]
    #[test]
    fn belief_matching_family_accepts_64_and_rejects_65_observables() {
        for mode in [
            BeliefMatchingMode::Standard,
            BeliefMatchingMode::Correlated,
            BeliefMatchingMode::MatchingGraphBp,
        ] {
            assert_64_then_65_rejected(&DecoderSpec::BeliefMatching(BeliefMatchingConfig {
                irreducible: IrreduciblePolicy::default(),
                mode,
                embedded_full_dem: None,
            }));
        }

        let hybrid = DecoderSpec::BeliefMatching(BeliefMatchingConfig {
            irreducible: IrreduciblePolicy::default(),
            mode: BeliefMatchingMode::Hybrid,
            embedded_full_dem: None,
        });
        let dem64 = width_dem(63);
        let mut decoder = hybrid
            .build(&DecodeModel::HybridDem {
                full: dem64.clone(),
                decomposed: dem64,
            })
            .unwrap();
        assert!(decoder.decode_obs(&[0]).unwrap().is_zero());
        let dem65 = width_dem(64);
        let error = hybrid
            .build(&DecodeModel::HybridDem {
                full: dem65.clone(),
                decomposed: dem65,
            })
            .err()
            .expect("65-observable hybrid model must fail during construction");
        assert!(
            error.to_string().contains("64"),
            "unexpected error: {error}"
        );
    }

    #[cfg(feature = "mwpf")]
    #[test]
    fn mwpf_accepts_64_and_rejects_65_observables() {
        assert_64_then_65_rejected(&DecoderSpec::Mwpf(MwpfConfig::default()));
    }

    #[test]
    fn resolves_beamsearch_defaults_from_step_size() {
        let DecoderSpec::BeamSearch(bare_config) = DecoderSpec::parse("beamsearch").unwrap() else {
            panic!("expected beamsearch spec");
        };
        let bare = resolve_beamsearch_config(&bare_config);
        assert_eq!(bare.buffer_size, 5);
        assert!((bare.commit_weight_max - 2.5).abs() < f64::EPSILON);

        let DecoderSpec::BeamSearch(step_config) = DecoderSpec::parse("beamsearch:step=3").unwrap()
        else {
            panic!("expected beamsearch spec");
        };
        assert_eq!(resolve_beamsearch_config(&step_config).buffer_size, 3);
    }

    #[test]
    fn model_family_mismatches_are_configuration_errors() {
        let hybrid = DecoderSpec::BeliefMatching(BeliefMatchingConfig {
            irreducible: IrreduciblePolicy::default(),
            mode: BeliefMatchingMode::Hybrid,
            embedded_full_dem: None,
        });
        assert!(matches!(
            hybrid.build(&DecodeModel::SingleDem(DEM.to_string())),
            Err(DecoderError::InvalidConfiguration(_))
        ));
        assert!(matches!(
            DecoderSpec::PyMatching(PyMatchingConfig::default()).build(&DecodeModel::HybridDem {
                full: DEM.to_string(),
                decomposed: DEM.to_string(),
            }),
            Err(DecoderError::InvalidConfiguration(_))
        ));
    }

    #[cfg(not(feature = "mwpf"))]
    #[test]
    fn unavailable_backend_is_typed() {
        let error = DecoderSpec::Mwpf(MwpfConfig::default())
            .build(&DecodeModel::SingleDem(DEM.to_string()))
            .err()
            .expect("mwpf should be unavailable");
        assert!(matches!(
            error,
            DecoderError::BackendUnavailable {
                family: "mwpf",
                required_feature: "mwpf"
            }
        ));
    }

    #[cfg(not(any(
        feature = "guided-frontier",
        feature = "pymatching",
        feature = "tesseract",
        feature = "fusion-blossom",
        feature = "ldpc",
        feature = "relay-bp",
        feature = "uf"
    )))]
    #[test]
    fn all_absent_backend_families_report_their_required_feature() {
        let cases = [
            (
                DecoderSpec::PyMatching(PyMatchingConfig::default()),
                "pymatching",
            ),
            (
                DecoderSpec::Tesseract(TesseractConfig::default()),
                "tesseract",
            ),
            (
                DecoderSpec::TesseractTrellis(TesseractTrellisConfig::default()),
                "tesseract",
            ),
            (
                DecoderSpec::FusionBlossom(FusionBlossomConfig::default()),
                "fusion-blossom",
            ),
            (DecoderSpec::BpOsd(BpOsdConfig::default()), "ldpc"),
            (
                DecoderSpec::GuidedFrontier(GuidedFrontierConfig::default()),
                "guided-frontier",
            ),
            (DecoderSpec::RelayBp(RelayBpConfig::default()), "relay-bp"),
            (
                DecoderSpec::PecosUf(PecosUfConfig {
                    preset: PecosUfPreset::Fast,
                    ..Default::default()
                }),
                "uf",
            ),
        ];
        for (spec, expected_feature) in cases {
            let error = spec
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .err()
                .expect("backend should be unavailable");
            assert!(matches!(
                error,
                DecoderError::BackendUnavailable {
                    family,
                    required_feature,
                } if required_feature == expected_feature && family == family_name(&spec)
            ));
        }
    }

    #[cfg(feature = "tesseract")]
    #[test]
    fn trellis_spec_config_reaches_the_engine_field_by_field() {
        use super::super::config::TesseractTrellisRankingMode as SpecRanking;
        use crate::TesseractTrellisRankingMode as EngineRanking;

        // The spec defaults are the engine defaults, so an omitted option
        // builds the same decoder either way.
        assert_eq!(
            trellis_engine_config(&TesseractTrellisConfig::default()),
            crate::TesseractTrellisConfig::default()
        );

        let engine = trellis_engine_config(&TesseractTrellisConfig {
            beam_width: 7,
            beam_eps: 0.25,
            future_detcost_scale: 0.5,
            verbose: true,
            merge_errors: false,
            ranking_mode: SpecRanking::FutureActiveDetcostRanked,
        });
        assert_eq!(engine.beam_width, 7);
        assert_eq!(engine.beam_eps.to_bits(), 0.25_f64.to_bits());
        assert_eq!(engine.future_detcost_scale.to_bits(), 0.5_f64.to_bits());
        assert!(engine.verbose);
        assert!(!engine.merge_errors);
        assert_eq!(
            engine.ranking_mode,
            EngineRanking::FutureActiveDetcostRanked
        );

        for (spec, expected) in [
            (SpecRanking::MassOnly, EngineRanking::MassOnly),
            (
                SpecRanking::FutureDetcostRanked,
                EngineRanking::FutureDetcostRanked,
            ),
            (
                SpecRanking::FutureActiveDetcostRanked,
                EngineRanking::FutureActiveDetcostRanked,
            ),
        ] {
            let config = TesseractTrellisConfig {
                ranking_mode: spec,
                ..TesseractTrellisConfig::default()
            };
            assert_eq!(trellis_engine_config(&config).ranking_mode, expected);
        }
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn parse_build_and_decode_pymatching() {
        let mut decoder = DecoderSpec::parse("pymatching")
            .unwrap()
            .build(&DecodeModel::SingleDem(DEM.to_string()))
            .unwrap();
        assert!(decoder.decode_obs(&[0, 0]).is_ok());
        assert!(decoder.decode_obs(&[1, 1]).is_ok());

        for spec in [
            DecoderSpec::Perturbed(PerturbedConfig {
                k: 1,
                ..PerturbedConfig::default()
            }),
            DecoderSpec::Ensemble(EnsembleConfig {
                members: vec![
                    DecoderSpec::parse("pymatching").unwrap(),
                    DecoderSpec::parse("pymatching_uncorrelated").unwrap(),
                ],
            }),
        ] {
            let mut decoder = spec
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok());
        }
    }

    #[cfg(feature = "uf")]
    #[test]
    fn parse_build_and_decode_uf_family() {
        for family in ["pecos_uf", "pecos_uf:bp", "astar", "astar_full"] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok(), "failed {family}");
        }
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn parse_build_and_decode_fusion_family() {
        for family in [
            "fusion_blossom_serial",
            "fusion_blossom_correlated",
            "k_mwpm:K=2",
            "perturbed_fb_corr:K=1",
        ] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok(), "failed {family}");
        }
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn perturbed_fb_corr_uses_cheapest_parallel_mechanism() {
        let dem = "error(0.1) D0 D1 L0\nerror(0.01) D0 D1 L1";
        let mut decoder = DecoderSpec::parse("perturbed_fb_corr:K=1")
            .unwrap()
            .build(&DecodeModel::SingleDem(dem.into()))
            .unwrap();
        assert_eq!(decoder.decode_obs(&[1, 1]).unwrap().to_u64(), Some(1));
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn zero_prior_spec_regression() {
        let dem = "error(0.2) D0 D2\nerror(0.5) D0 D3\nerror(0.1) D1 D2\nerror(0.5) D2 D4\nerror(0.3) D2\ndetector D4\n";
        for spec in ["fusion_blossom", "k_mwpm:k=1", "k_mwpm:k=2", "k_mwpm:k=10"] {
            let mut decoder = DecoderSpec::parse(spec)
                .unwrap()
                .build(&DecodeModel::SingleDem(dem.into()))
                .unwrap();
            assert_eq!(decoder.decode_to_observables(&[1, 1, 0, 1, 0]).unwrap(), 0);
        }
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn k_mwpm_class_likelihood_decision() {
        let p = 1.0 / (1.0 + 2.0f64.exp());
        let q = 1.0 / (1.0 + 1.15f64.exp());
        let dem = format!(
            "error({p}) D0 L0\nerror({q}) D0 D1\nerror({q}) D1\nerror({q}) D0 D2\nerror({q}) D2\n"
        );
        for (spec, expected) in [("fusion_blossom", 1), ("k_mwpm:k=3", 0)] {
            let mut decoder = DecoderSpec::parse(spec)
                .unwrap()
                .build(&DecodeModel::SingleDem(dem.clone()))
                .unwrap();
            assert_eq!(decoder.decode_to_observables(&[1, 0, 0]).unwrap(), expected);
        }
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn parse_build_and_decode_parallel_fusion_blossom() {
        const PARALLEL_DEM: &str = "error(0.05) D0 L0\n\
             error(0.05) D1 L0\n\
             detector(0, 0, 0) D0\n\
             detector(0, 0, 1) D1\n";
        let mut decoder = DecoderSpec::parse("fusion_blossom_parallel")
            .unwrap()
            .build(&DecodeModel::SingleDem(PARALLEL_DEM.to_string()))
            .unwrap();
        assert!(decoder.decode_obs(&[0, 0]).is_ok());
        assert!(decoder.decode_obs(&[1, 0]).is_ok());
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn relabeled_fusion_blossom_errors_name_caller_detectors() {
        const DEM: &str = "detector(0,0,0) D0\n\
            detector(0,0,1) D1\n\
            detector(0,0,1) D2\n\
            error(0.1) D0\nerror(0.1) D1 D2\n";
        for (family, dem, count) in [
            ("fusion_blossom_parallel", DEM.to_string(), 3),
            (
                "fusion_blossom",
                format!("{DEM}detector(0,0,1) D499\n"),
                500,
            ),
        ] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(dem))
                .unwrap();
            let mut syndrome = vec![0; count];
            syndrome[1] = 1;
            let result = decoder.decode_obs(&syndrome);
            assert!(matches!(result, Err(DecoderError::InvalidSyndrome(message))
                if message.contains("fired detectors: [1]") && message.contains("no matching exists")));
        }
    }

    #[cfg(feature = "fusion-blossom")]
    #[test]
    fn relabeled_fusion_blossom_errors_sort_before_truncating() {
        use std::fmt::Write;

        let mut dem = String::new();
        for detector in 0..13 {
            writeln!(dem, "detector(0,0,{}) D{detector}", 12 - detector).unwrap();
            if detector > 0 {
                writeln!(dem, "error(0.1) D{} D{detector}", detector - 1).unwrap();
            }
        }
        let mut decoder = DecoderSpec::parse("fusion_blossom_parallel")
            .unwrap()
            .build(&DecodeModel::SingleDem(dem))
            .unwrap();
        let result = decoder.decode_obs(&[1; 13]);
        assert!(matches!(result, Err(DecoderError::InvalidSyndrome(message))
            if message.contains("fired detectors: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] (first 10 of 13 total)")));
    }

    #[cfg(feature = "tesseract")]
    #[test]
    fn parse_build_and_decode_tesseract() {
        for family in ["tesseract", "tesseract_trellis"] {
            let spec = DecoderSpec::parse(family).unwrap();
            assert_eq!(
                spec.execution_traits(),
                super::super::ExecutionTraits::default()
            );
            assert!(!spec.native_batch_capable());
            let mut decoder = spec
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert_eq!(decoder.decode_obs(&[0, 0]).unwrap().to_u64(), Some(0));
        }
    }

    #[cfg(feature = "ldpc")]
    #[test]
    fn parse_build_and_decode_ldpc_family() {
        for family in ["bp_osd", "bp_lsd", "belief_find", "union_find"] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok(), "failed {family}");
        }
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn parse_build_and_decode_relay_family() {
        for family in ["relay_bp", "min_sum_bp"] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok(), "failed {family}");
        }
    }

    #[cfg(feature = "relay-bp")]
    #[test]
    fn relay_family_preserves_input_error_categories() {
        let model = DecodeModel::SingleDem(DEM.to_string());
        for spec in [
            DecoderSpec::RelayBp(RelayBpConfig {
                pre_iter: 0,
                num_sets: 0,
                ..Default::default()
            }),
            DecoderSpec::MinSumBp(MinSumBpConfig {
                max_iter: 0,
                ..Default::default()
            }),
        ] {
            assert!(matches!(
                spec.build(&model),
                Err(DecoderError::InvalidConfiguration(_))
            ));
        }
        for spec in [
            DecoderSpec::RelayBp(RelayBpConfig {
                error_rate: Some(-0.1),
                ..Default::default()
            }),
            DecoderSpec::MinSumBp(MinSumBpConfig {
                error_rate: Some(1.1),
                ..Default::default()
            }),
        ] {
            assert!(matches!(
                spec.build(&model),
                Err(DecoderError::MatrixError(message))
                    if message.contains("error_rate must be finite and in [0, 1]")
            ));
        }
    }

    // Red/green: the DEM helper rejects a non-probability override before merging.
    #[cfg(feature = "ldpc")]
    #[test]
    fn bp_osd_lsd_reject_invalid_error_rate() {
        let model = DecodeModel::SingleDem(DEM.to_string());
        for rate in [f64::NAN, f64::INFINITY, -0.1, 1.5] {
            for spec in [
                DecoderSpec::BpOsd(BpOsdConfig {
                    error_rate: Some(rate),
                    ..Default::default()
                }),
                DecoderSpec::BpLsd(BpLsdConfig {
                    error_rate: Some(rate),
                    ..Default::default()
                }),
            ] {
                assert!(matches!(
                    spec.build(&model),
                    Err(DecoderError::MatrixError(message))
                        if message.contains("error_rate must be finite and in [0, 1]")
                ));
            }
        }
    }

    #[cfg(feature = "mwpf")]
    #[test]
    fn parse_build_and_decode_mwpf() {
        let mut decoder = DecoderSpec::parse("mwpf")
            .unwrap()
            .build(&DecodeModel::SingleDem(DEM.to_string()))
            .unwrap();
        assert!(decoder.decode_obs(&[0, 0]).is_ok());
    }

    #[cfg(all(feature = "uf", feature = "fusion-blossom"))]
    #[test]
    fn parse_build_and_decode_belief_matching_family() {
        for family in [
            "belief_matching",
            "belief_matching_correlated",
            "belief_matching_mgbp",
        ] {
            let mut decoder = DecoderSpec::parse(family)
                .unwrap()
                .build(&DecodeModel::SingleDem(DEM.to_string()))
                .unwrap();
            assert!(decoder.decode_obs(&[0, 0]).is_ok(), "failed {family}");
        }

        let hybrid = DecoderSpec::parse(&format!("belief_matching_hybrid:{DEM}")).unwrap();
        let mut decoder = hybrid
            .build(&DecodeModel::HybridDem {
                full: DEM.to_string(),
                decomposed: DEM.to_string(),
            })
            .unwrap();
        assert!(decoder.decode_obs(&[0, 0]).is_ok());
    }

    #[cfg(all(feature = "uf", feature = "fusion-blossom"))]
    #[test]
    fn hybrid_model_keeps_full_and_decomposed_projections_in_order() {
        const FULL: &str = "error(0.1) D0 L0\n";
        const DECOMPOSED: &str = "error(0.1) D0\n";
        let spec = DecoderSpec::parse(&format!("belief_matching_hybrid:{FULL}")).unwrap();

        let mut ordered = spec
            .build(&DecodeModel::HybridDem {
                full: FULL.to_string(),
                decomposed: DECOMPOSED.to_string(),
            })
            .unwrap();
        let mut swapped = spec
            .build(&DecodeModel::HybridDem {
                full: DECOMPOSED.to_string(),
                decomposed: FULL.to_string(),
            })
            .unwrap();

        assert_eq!(ordered.decode_obs(&[1]).unwrap().to_u64(), Some(0));
        assert_eq!(swapped.decode_obs(&[1]).unwrap().to_u64(), Some(1));
    }
}

#[cfg(test)]
std::thread_local! {
    static LEAF_MODELS: std::cell::RefCell<Vec<DecodeModel>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
mod projection_tests {
    use super::*;
    use crate::batch::DecoderFactory;
    #[cfg(feature = "uf")]
    use crate::batch::{DecodeOptions, ExecutionPath, SampleBatch};
    use pecos_decoder_core::graphlike_projection::project_graphlike;
    #[cfg(feature = "uf")]
    use pecos_decoder_core::obs_mask::ObsMask;

    const GRAPH_NAMES: &[&str] = &[
        "pymatching",
        "pymatching_correlated",
        "pymatching_uncorrelated",
        "fusion_blossom",
        "fusion_blossom_serial",
        "fusion_blossom_parallel",
        "fusion_blossom_correlated",
        "perturbed_fb_corr",
        "astar",
        "k_mwpm",
        "pecos_uf",
        "pecos_uf:balanced",
        "pecos_uf:accurate",
        "pecos_uf:bp",
        "pecos_uf:bp_serial",
        "belief_matching",
        "belief_matching_correlated",
        "belief_matching_mgbp",
    ];
    const RAW: &str = "error(0.12345678912345678) D0 D1 D2 L0\nerror(0.02) D0 D1 L0\nerror(0.03) D2\nerror(0.04) D0\nerror(0.05) D1\n";
    const IRREDUCIBLE: &str =
        "error(0.1) D0 D1 D2 L0\nerror(0.02) D0\nerror(0.03) D1\nerror(0.04) D2\n";
    const DECOMPOSED: &str = "error(0.12345678912345678) D0 D1 L0 ^ D2\nerror(0.02) D0 D1 L0\nerror(0.03) D2\nerror(0.04) D0\nerror(0.05) D1\n";

    fn with_drop(name: &str) -> DecoderSpec {
        DecoderSpec::parse(&format!(
            "{name}{}irreducible=drop",
            if name.contains(':') { ',' } else { ':' }
        ))
        .unwrap()
    }

    fn built(spec: &DecoderSpec, model: &DecodeModel) -> Option<Box<dyn ObservableDecoder>> {
        match spec.build(model) {
            Ok(decoder) => Some(decoder),
            Err(DecoderError::BackendUnavailable { .. }) => None,
            Err(error) => panic!("{spec:?}: {error}"),
        }
    }

    fn predictions_equal(
        mut left: Box<dyn ObservableDecoder>,
        mut right: Box<dyn ObservableDecoder>,
        width: usize,
    ) {
        assert_eq!(left.num_detectors(), right.num_detectors());
        for bits in 0..1usize << width {
            let syndrome: Vec<_> = (0..width)
                .map(|bit| u8::from(bits & (1 << bit) != 0))
                .collect();
            assert_eq!(
                left.decode_obs(&syndrome).unwrap(),
                right.decode_obs(&syndrome).unwrap(),
                "syndrome {syndrome:?}"
            );
        }
    }

    // contract: every graph leaf projects reducible raw input and honors explicit loss policy.
    #[test]
    fn every_graph_leaf_projects_or_refuses() {
        let raw = StructuredDem::from_dem_str(RAW).unwrap();
        let projected = project_graphlike(&raw, IrreduciblePolicy::Refuse)
            .unwrap()
            .model;
        let explicit = DecodeModel::SingleDem(projected.to_dem_string());
        for name in GRAPH_NAMES {
            let spec = DecoderSpec::parse(name).unwrap();
            assert!(spec.requires_graphlike_model());
            for input in [
                DecodeModel::SingleDem(RAW.into()),
                DecodeModel::StructuredDem(raw.clone()),
            ] {
                LEAF_MODELS.with(|models| models.borrow_mut().clear());
                let decoder = built(&spec, &input);
                // Inspect the actual leaf boundary before any backend text rendering.
                let prepared = LEAF_MODELS.with(|models| models.borrow().last().unwrap().clone());
                assert_eq!(prepared, DecodeModel::StructuredDem(projected.clone()));
                let DecodeModel::StructuredDem(model) = prepared else {
                    unreachable!()
                };
                for (retained, original) in model.errors.iter().zip(&raw.errors) {
                    assert_eq!(
                        retained.probability.to_bits(),
                        original.probability.to_bits()
                    );
                }
                assert_eq!(model.errors[0].components.len(), 2);
                assert_eq!((model.num_detectors, model.num_observables), (3, 1));
                assert_eq!(model.detector_fault_sectors, raw.detector_fault_sectors);
                assert_eq!(
                    StructuredDem::from_dem_str(&model.to_dem_string()).unwrap(),
                    model
                );
                if let Some(decoder) = decoder {
                    predictions_equal(decoder, built(&spec, &explicit).unwrap(), 3);
                }
            }
            let irreducible = DecodeModel::SingleDem(IRREDUCIBLE.into());
            let error = spec.build(&irreducible).err().unwrap().to_string();
            assert!(
                error.starts_with(&format!("Invalid configuration: {}:", family_name(&spec))),
                "{error}"
            );
            for message in [
                "1 irreducible errors",
                "[0]",
                "irreducible=drop",
                "bp_osd",
                "tesseract",
            ] {
                assert!(error.contains(message), "{name}: {error}");
            }
            assert!(!error.contains("does not apply"), "{name}: {error}");
            let drop = with_drop(name);
            let prepared = drop.decode_model(IRREDUCIBLE).unwrap();
            assert_eq!(prepared.projection.unwrap().dropped_indices, vec![0]);
            let mut original = StructuredDem::from_dem_str(IRREDUCIBLE).unwrap();
            original.detector_fault_sectors = vec![Some("X".into()), Some("Z".into()), None];
            built(&drop, &DecodeModel::StructuredDem(original.clone()));
            let actual = LEAF_MODELS.with(|models| models.borrow().last().unwrap().clone());
            let DecodeModel::StructuredDem(actual) = actual else {
                unreachable!()
            };
            assert_eq!(actual.errors, original.errors[1..]);
            assert_eq!(actual.num_detectors, original.num_detectors);
            assert_eq!(actual.num_observables, original.num_observables);
            assert_eq!(
                actual.detector_fault_sectors,
                original.detector_fault_sectors
            );
            for (retained, original) in actual.errors.iter().zip(&original.errors[1..]) {
                assert_eq!(
                    retained.probability.to_bits(),
                    original.probability.to_bits()
                );
            }
            let supplied = DecodeModel::SingleDem(DECOMPOSED.into());
            let prepared = prepare_model(&spec, &supplied).unwrap();
            assert_eq!(prepared.model, supplied);
            assert_eq!(prepared.projection, None);
            let decoder = built(&spec, &supplied);
            assert_eq!(
                LEAF_MODELS.with(|models| models.borrow().last().unwrap().clone()),
                supplied
            );
            if let Some(decoder) = decoder {
                predictions_equal(decoder, built(&spec, &explicit).unwrap(), 3);
            }
            let mixed = DecodeModel::SingleDem(format!("{DECOMPOSED}error(0.01) D0 D1 D2\n"));
            assert!(
                spec.build(&mixed)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("mixes decomposed and raw hyperedges")
            );
        }
    }

    // contract: classification is structural and identical for text and structured input.
    #[test]
    fn structural_classification_parity() {
        let spec = DecoderSpec::parse("astar").unwrap();
        for text in [
            RAW,
            DECOMPOSED,
            IRREDUCIBLE,
            "error(0) D0 D1 D2",
            "error(0.1) D0 D1 D2 ^ D0 D1 ^ D2",
            "error(0.1) D0 ^ D1\nerror(0) D0 D1 D2",
            "error(0.1) D0 D1 D2 ^ D3",
            "error(0.01) D0 L0",
        ] {
            let text_model = DecodeModel::SingleDem(text.into());
            let structured_model =
                DecodeModel::StructuredDem(StructuredDem::from_dem_str(text).unwrap());
            match (
                prepare_model(&spec, &text_model),
                prepare_model(&spec, &structured_model),
            ) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a.projection, b.projection);
                    if a.projection.is_some() {
                        assert_eq!(a.model, b.model);
                    } else {
                        assert_eq!(a.model, text_model);
                        assert_eq!(b.model, structured_model);
                    }
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                other => panic!("classification differs: {other:?}"),
            }
        }
        let zero = spec.decode_model("error(0) D0 D1 D2").unwrap();
        assert_eq!(zero.projection.unwrap().zero_probability_omitted, vec![0]);
        let error = spec
            .decode_model("error(0.1) D0 D1 D2 ^ D0 D1 ^ D2")
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("component(s) touch more than two detectors")
        );
    }

    // compatibility: Hybrid requires two models and never applies a raw projection policy.
    #[test]
    fn hybrid_is_exempt() {
        let mut spec = DecoderSpec::parse("belief_matching_hybrid:error(0.1) D0 D1 D2 L0").unwrap();
        assert!(
            spec.build(&DecodeModel::SingleDem(RAW.into()))
                .err()
                .unwrap()
                .to_string()
                .contains("requires DecodeModel::HybridDem")
        );
        let model = DecodeModel::HybridDem {
            full: IRREDUCIBLE.into(),
            decomposed: DECOMPOSED.into(),
        };
        assert_eq!(prepare_model(&spec, &model).unwrap().projection, None);
        built(&spec, &model);
        let bad = DecodeModel::HybridDem {
            full: RAW.into(),
            decomposed: RAW.into(),
        };
        let error = spec.build(&bad).err().unwrap().to_string();
        assert!(error.contains("graphlike"));
        assert!(!error.contains("irreducible=drop"));
        let DecoderSpec::BeliefMatching(config) = &mut spec else {
            unreachable!()
        };
        config.irreducible = IrreduciblePolicy::Drop;
        assert!(
            spec.build(&model)
                .err()
                .unwrap()
                .to_string()
                .contains("does not support an irreducible policy")
        );
    }

    // contract: projection error variants retain their precise diagnostics, even under Drop.
    #[test]
    fn projection_failures_keep_their_messages() {
        for text in [
            "error(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D1 D3\nerror(0.2) D0 D1 D2 D3",
            "error(0.1) D0 D1 D2 D3 D4 D5 D6 D7 D8 D9 D10 D11 D12",
        ] {
            let model = StructuredDem::from_dem_str(text).unwrap();
            let expected = project_graphlike(&model, IrreduciblePolicy::Drop)
                .unwrap_err()
                .to_string();
            let actual = with_drop("astar")
                .decode_model(text)
                .unwrap_err()
                .to_string();
            assert!(
                actual.starts_with("Invalid configuration: astar:"),
                "{actual}"
            );
            assert!(actual.contains(&expected), "{actual}: {expected}");
            for spec in [DecoderSpec::parse("astar").unwrap(), with_drop("astar")] {
                let error = spec
                    .build(&DecodeModel::SingleDem(text.into()))
                    .err()
                    .unwrap()
                    .to_string();
                for remedy in [
                    "irreducible=drop does not apply to this effect",
                    "bp_osd",
                    "tesseract",
                ] {
                    assert!(error.contains(remedy), "{error}");
                }
            }
        }
        let mut invalid = StructuredDem::from_dem_str(RAW).unwrap();
        invalid.errors[0].probability = f64::NAN;
        let expected = project_graphlike(&invalid, IrreduciblePolicy::Drop)
            .unwrap_err()
            .to_string();
        let actual = prepare_model(&with_drop("astar"), &DecodeModel::StructuredDem(invalid))
            .unwrap_err()
            .to_string();
        assert!(actual.ends_with(&expected), "{actual}");
    }

    #[cfg(all(feature = "uf", feature = "ldpc"))]
    #[test]
    fn perturbed_mixed_ensemble_preserves_zero_hyperedges() {
        let spec = DecoderSpec::Perturbed(PerturbedConfig {
            k: 3,
            inner: Box::new(DecoderSpec::parse("ensemble:astar,bp_osd").unwrap()),
            ..Default::default()
        });
        assert_eq!(spec.irreducible_policy(), None);
        let text = IRREDUCIBLE.replace("error(0.1)", "error(0)");
        for model in [
            DecodeModel::SingleDem(text.clone()),
            DecodeModel::StructuredDem(StructuredDem::from_dem_str(&text).unwrap()),
        ] {
            let mut decoder = spec.build(&model).unwrap();
            for bits in 0..8 {
                let syndrome: Vec<_> = (0..3).map(|bit| u8::from(bits & (1 << bit) != 0)).collect();
                assert_eq!(
                    decoder.decode_obs(&syndrome).unwrap(),
                    pecos_decoder_core::obs_mask::ObsMask::new()
                );
            }
        }
    }

    // contract: sector-sensitive choices survive Ensemble and probability perturbation.
    #[cfg(feature = "uf")]
    #[test]
    fn composites_preserve_sector_choices() {
        let mut model = StructuredDem::from_dem_str("error(0.01) D0 D1 L0\nerror(0.01) D2 D3\nerror(0.4) D0 D2 L0\nerror(0.4) D1 D3\nerror(0.123456789) D3 D1 D0 D2 L0\nerror(0.001) D0\nerror(0.001) D1\nerror(0.001) D2\nerror(0.001) D3").unwrap();
        let without_sectors = project_graphlike(&model, IrreduciblePolicy::Refuse)
            .unwrap()
            .model;
        model.detector_fault_sectors = vec![
            Some("X".into()),
            Some("X".into()),
            Some("Z".into()),
            Some("Z".into()),
        ];
        let projected = project_graphlike(&model, IrreduciblePolicy::Refuse)
            .unwrap()
            .model;
        assert_ne!(
            projected.errors[4].components,
            without_sectors.errors[4].components
        );
        let leaf = DecoderSpec::parse("astar").unwrap();
        for (composite, expected_count) in [
            ("ensemble:astar", 1),
            ("perturbed:k=3,sigma=1.5,inner=astar", 3),
        ] {
            LEAF_MODELS.with(|models| models.borrow_mut().clear());
            let spec = DecoderSpec::parse(composite).unwrap();
            let actual = built(&spec, &DecodeModel::StructuredDem(model.clone()));
            let members = LEAF_MODELS.with(|models| models.borrow().clone());
            assert_eq!(members.len(), expected_count, "{composite}");
            for member in members {
                let DecodeModel::StructuredDem(member) = member else {
                    panic!("lost structured transport")
                };
                assert_eq!(member.detector_fault_sectors, model.detector_fault_sectors);
                assert_eq!(member.errors[4].components, projected.errors[4].components);
            }
            if let Some(actual) = actual {
                let (expected_spec, expected_model) = if composite.starts_with("ensemble") {
                    (&leaf, &model)
                } else {
                    (&spec, &projected)
                };
                let expected = built(
                    expected_spec,
                    &DecodeModel::StructuredDem(expected_model.clone()),
                )
                .unwrap();
                predictions_equal(actual, expected, 4);
            }
        }
    }

    // contract: one projection before parallel workers, with report and direct/batch agreement.
    #[cfg(feature = "uf")]
    #[test]
    fn parallel_preparation_projects_once_per_call() {
        use crate::spec::prepare::PROJECTION_INPUTS;
        for (name, probability) in [
            ("astar", "0.123456780001"),
            ("perturbed:k=3,sigma=0.9,inner=astar", "0.123456780002"),
        ] {
            let text = RAW.replace("0.12345678912345678", probability);
            let raw = StructuredDem::from_dem_str(&text).unwrap();
            let count = || {
                PROJECTION_INPUTS
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|model| **model == raw)
                    .count()
            };
            let spec = DecoderSpec::parse(name).unwrap();
            let batch = SampleBatch::from_row_major(
                &vec![vec![1u8, 1, 1]; 16],
                &vec![ObsMask::new(); 16],
                1,
            )
            .unwrap();
            let before = count();
            let result = batch
                .decode_with(
                    &text,
                    &spec,
                    &DecodeOptions::default().workers(2).predictions(true),
                )
                .unwrap();
            assert_eq!(result.execution_path, ExecutionPath::Parallel);
            assert_eq!(result.workers_used, 2);
            assert_eq!(count() - before, 1);
            assert_eq!(result.projection.unwrap().projected, 1);
            let mut direct = spec.build(&DecodeModel::SingleDem(text)).unwrap();
            assert_eq!(
                result.predictions.unwrap(),
                vec![direct.decode_obs(&[1, 1, 1]).unwrap(); 16]
            );
        }
    }

    // contract: the inner policy applies to the full model before window construction.
    #[cfg(all(feature = "uf", feature = "pymatching"))]
    #[test]
    fn windowed_projects_full_model_with_inner_policy() {
        let coords = "detector(0,0,0) D0\ndetector(1,0,0) D1\ndetector(2,0,0) D2\n";
        let spec = DecoderSpec::parse("windowed:step=1,buf=1,inner=pymatching").unwrap();
        let text = format!("{RAW}{coords}");
        let prepared = spec.decode_model(&text).unwrap();
        assert_eq!(prepared.projection.unwrap().projected, 1);
        predictions_equal(
            spec.build(&DecodeModel::SingleDem(text)).unwrap(),
            spec.build(&prepared.model).unwrap(),
            3,
        );
        let text = format!("{IRREDUCIBLE}{coords}");
        assert!(
            spec.build(&DecodeModel::SingleDem(text.clone()))
                .err()
                .unwrap()
                .to_string()
                .contains("irreducible=drop")
        );
        let drop =
            DecoderSpec::parse("windowed:step=1,buf=1,inner=pymatching:irreducible=drop").unwrap();
        let prepared = drop.decode_model(&text).unwrap();
        assert_eq!(prepared.projection.unwrap().dropped_indices, vec![0]);
        predictions_equal(
            drop.build(&DecodeModel::SingleDem(text)).unwrap(),
            drop.build(&prepared.model).unwrap(),
            3,
        );
    }

    // compatibility: beam phase 1 still refuses raw hyperedges and offers no policy option.
    #[cfg(feature = "uf")]
    #[test]
    fn beam_phase_one_still_refuses() {
        let text = format!("{RAW}detector(0,0,0) D0\ndetector(1,0,0) D1\ndetector(2,0,0) D2\n");
        let spec = DecoderSpec::parse("beamsearch:step=1,buf=1").unwrap();
        let error = spec
            .build(&DecodeModel::SingleDem(text))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("graphlike"), "{error}");
        assert!(!error.contains("irreducible=drop"));
    }
    const TIE: &str = "error(0.1) D0 D1 L0\nerror(0.1) D2 D3\nerror(0.1) D0 D2 L0\nerror(0.1) D1 D3\nerror(0.123456781234) D0 D1 D2 D3 L0\nerror(0.001) D0\nerror(0.001) D1\nerror(0.001) D2\nerror(0.001) D3\n";

    // contract: recursive consensus includes nested Perturbed, Windowed, and graph ensembles.
    #[test]
    fn recursive_policy_resolution() {
        for name in [
            "perturbed:inner=ensemble:astar,pecos_uf",
            "perturbed:inner=perturbed:inner=astar",
            "perturbed:inner=windowed:step=1,buf=1,inner=pecos_uf",
            "ensemble:astar,perturbed:inner=astar",
        ] {
            let spec = DecoderSpec::parse(name).unwrap();
            assert_eq!(spec.irreducible_policy(), Some(IrreduciblePolicy::Refuse));
            assert_eq!(
                spec.decode_model(TIE)
                    .unwrap()
                    .projection
                    .unwrap()
                    .projected,
                1
            );
        }
        for name in ["ensemble:astar,astar_full", "ensemble:astar_full,astar"] {
            let spec = DecoderSpec::parse(name).unwrap();
            assert_eq!(spec.irreducible_policy(), None);
            assert_eq!(spec.decode_model(TIE).unwrap().projection, None);
        }
        assert_eq!(
            DecoderSpec::Ensemble(EnsembleConfig::default()).irreducible_policy(),
            None
        );
        let drop = DecoderSpec::parse(
            "perturbed:inner=ensemble:astar:irreducible=drop,pecos_uf:irreducible=drop",
        )
        .unwrap();
        assert_eq!(drop.irreducible_policy(), Some(IrreduciblePolicy::Drop));
        assert_eq!(
            drop.decode_model(IRREDUCIBLE)
                .unwrap()
                .projection
                .unwrap()
                .dropped_indices,
            vec![0]
        );
    }

    // contract: compositions without a shared report must never hide dropped faults.
    #[test]
    fn mixed_compositions_refuse_drop() {
        for name in [
            "ensemble:astar,astar:irreducible=drop",
            "ensemble:astar_full,astar:irreducible=drop",
            "perturbed:inner=ensemble:astar_full,astar:irreducible=drop",
            "ensemble:astar_full,perturbed:inner=astar:irreducible=drop",
            "ensemble:astar_full,ensemble:astar:irreducible=drop,astar:irreducible=drop",
        ] {
            let spec = DecoderSpec::parse(name).unwrap();
            let message = spec.decode_model(TIE).unwrap_err().to_string();
            assert!(message.contains("astar ("), "{message}");
            assert!(message.contains("ensemble member"), "{message}");
            assert!(
                message.contains(
                    "drop inside such a composition needs every graph member to share the policy"
                ),
                "{message}"
            );
        }
    }

    // compatibility: Refuse compositions remain lossless and may prepare members individually.
    #[cfg(feature = "uf")]
    #[test]
    fn mixed_compositions_accept_refuse() {
        let spec = DecoderSpec::parse("ensemble:astar,astar_full").unwrap();
        assert_eq!(spec.decode_model(TIE).unwrap().projection, None);
        spec.build(&DecodeModel::SingleDem(TIE.into())).unwrap();
    }

    // contract: shared policies choose one decomposition before any nested copy is perturbed.
    #[cfg(feature = "uf")]
    #[test]
    fn nested_perturbed_shares_one_projection() {
        for inner in [
            "ensemble:astar,astar",
            "perturbed:k=2,sigma=1.5,inner=astar",
        ] {
            let spec =
                DecoderSpec::parse(&format!("perturbed:k=8,sigma=1.5,inner={inner}")).unwrap();
            let prepared = spec.decode_model(TIE).unwrap();
            assert_eq!(prepared.projection.unwrap().projected, 1);
            let DecodeModel::StructuredDem(projected) = prepared.model else {
                unreachable!()
            };
            LEAF_MODELS.with(|models| models.borrow_mut().clear());
            spec.build(&DecodeModel::SingleDem(TIE.into())).unwrap();
            let members = LEAF_MODELS.with(|models| models.borrow().clone());
            assert_eq!(members.len(), 16);
            for member in members {
                let DecodeModel::StructuredDem(member) = member else {
                    unreachable!()
                };
                assert_eq!(member.errors[4].components, projected.errors[4].components);
            }
        }
    }

    // contract: lossless mixed ensembles project each graph member after perturbation.
    #[cfg(feature = "uf")]
    #[test]
    fn mixed_perturbed_ensemble_projects_individually() {
        for (inner, count) in [
            ("ensemble:astar,astar_full", 8),
            ("ensemble:astar_full,astar", 8),
        ] {
            let spec =
                DecoderSpec::parse(&format!("perturbed:k=8,sigma=1.5,inner={inner}")).unwrap();
            assert_eq!(spec.decode_model(TIE).unwrap().projection, None);
            LEAF_MODELS.with(|models| models.borrow_mut().clear());
            spec.build(&DecodeModel::SingleDem(TIE.into())).unwrap();
            let members = LEAF_MODELS.with(|models| models.borrow().clone());
            assert_eq!(members.len(), count);
            let choices: std::collections::BTreeSet<_> = members
                .into_iter()
                .map(|member| {
                    let DecodeModel::StructuredDem(member) = member else {
                        unreachable!()
                    };
                    member.errors[4]
                        .components
                        .iter()
                        .map(|component| component.detectors.clone())
                        .collect::<Vec<_>>()
                })
                .collect();
            assert!(
                choices.len() > 1,
                "fixture must expose probability-dependent choices"
            );
        }
    }

    // contract: remedies identify the leaf, its member/inner location, and where to set policy.
    #[test]
    fn projection_errors_name_decoder_and_location() {
        for (name, leaf, location, example) in [
            (
                "windowed:step=1,buf=1,inner=pymatching",
                "pymatching",
                "windowed inner decoder",
                "windowed:...,inner=pymatching:irreducible=drop",
            ),
            (
                "perturbed:inner=astar",
                "astar",
                "perturbed inner decoder",
                "perturbed:...,inner=astar:irreducible=drop",
            ),
            (
                "ensemble:astar,pecos_uf",
                "astar",
                "ensemble member 0",
                "drop needs every graph member to share one policy",
            ),
            (
                "ensemble:astar,astar_full",
                "astar",
                "ensemble member 0",
                "drop needs every graph member to share one policy",
            ),
            (
                "perturbed:inner=ensemble:astar,astar_full",
                "astar",
                "ensemble member 0",
                "drop needs every graph member to share one policy",
            ),
        ] {
            let spec = DecoderSpec::parse(name).unwrap();
            let error = spec
                .build(&DecodeModel::SingleDem(IRREDUCIBLE.into()))
                .err()
                .unwrap()
                .to_string();
            assert!(
                error.starts_with(&format!("Invalid configuration: {leaf}")),
                "{error}"
            );
            for text in [location, example, "1 irreducible errors", "[0]"] {
                assert!(error.contains(text), "{name}: {error}");
            }
        }
    }

    // contract: a composite ensemble member needs typed advice when its parameters contain commas.
    #[test]
    fn nested_member_remedy_uses_typed_ensemble() {
        let spec = DecoderSpec::Ensemble(EnsembleConfig {
            members: vec![
                DecoderSpec::parse("perturbed:k=8,inner=astar").unwrap(),
                DecoderSpec::parse("astar_full").unwrap(),
            ],
        });
        let message = spec
            .build(&DecodeModel::SingleDem(IRREDUCIBLE.into()))
            .err()
            .unwrap()
            .to_string();
        for part in [
            "astar",
            "ensemble member 0",
            "perturbed inner decoder",
            "drop needs every graph member to share one policy",
            "mixing graph and hypergraph members cannot do this",
            "ensemble:astar:irreducible=drop,pecos_uf:irreducible=drop",
            "ensemble(perturbed(inner=astar(irreducible=\"drop\")), astar(irreducible=\"drop\"))",
            "hyperedge-capable decoder",
            "typed EnsembleConfig.members",
            "pecos_rslib.decoders.ensemble(...)",
            "irreducible=drop",
        ] {
            assert!(message.contains(part), "{message}");
        }
    }

    // contract: unsupported Windowed inners fail before projection, even beneath composites.
    #[test]
    fn windowed_support_precedes_projection() {
        for prefix in ["", "perturbed:inner=", "ensemble:"] {
            for policy in ["", ",irreducible=drop"] {
                let spec = if prefix == "ensemble:" {
                    DecoderSpec::Ensemble(EnsembleConfig {
                        members: vec![
                            DecoderSpec::parse(&format!(
                                "windowed:step=1,buf=1,inner=pecos_uf:balanced{policy}"
                            ))
                            .unwrap(),
                        ],
                    })
                } else {
                    DecoderSpec::parse(&format!(
                        "{prefix}windowed:step=1,buf=1,inner=pecos_uf:balanced{policy}"
                    ))
                    .unwrap()
                };
                let errors = [
                    spec.decode_model(IRREDUCIBLE).unwrap_err(),
                    spec.build(&DecodeModel::SingleDem(IRREDUCIBLE.into()))
                        .err()
                        .unwrap(),
                ];
                for error in errors {
                    let message = error.to_string();
                    assert!(
                        message.contains("windowed does not support inner"),
                        "{message}"
                    );
                    assert!(!message.contains("1 irreducible errors"));
                    assert!(!message.contains("irreducible=drop"));
                }
            }
        }
    }

    // contract: phase 2 projects hyperedges outside phase 1 and names its typed policy.
    #[cfg(feature = "uf")]
    #[test]
    fn beam_phase_two_projects_and_names_typed_policy() {
        // Check projection directly and through both beam construction paths.
        let mut spec = DecoderSpec::parse("beamsearch:k=1,step=1,buf=1").unwrap();
        let DecoderSpec::BeamSearch(config) = &mut spec else {
            unreachable!()
        };
        *config.phase2 = DecoderSpec::parse("astar").unwrap();
        let phase2 = |text| {
            let model = DecodeModel::StructuredDem(StructuredDem::from_dem_str(text).unwrap());
            build_in_context(
                &config.phase2,
                &model,
                &ProjectionContext::default().phase2(),
            )
        };
        let mut decoder = phase2(RAW).unwrap();
        assert!(decoder.decode_obs(&[0, 0, 0]).unwrap().is_zero());
        let error = phase2(IRREDUCIBLE).err().unwrap().to_string();
        for part in [
            "astar",
            "beamsearch phase-2 decoder",
            "typed spec",
            "BeamSearchConfig.phase2",
            "pecos_rslib.decoders.beamsearch(phase2=...)",
            "no phase2 key",
            "1 irreducible errors",
        ] {
            assert!(error.contains(part), "{error}");
        }
        // Only phase 2 sees the all-negative hyperedge. D3 gives phase 1
        // a graphlike window to build.
        let coords = "detector(0,0,-1) D0\ndetector(0,0,-1) D1\ndetector(0,0,-1) D2\nerror(0.1) D3";
        LEAF_MODELS.with(|models| models.borrow_mut().clear());
        let mut beam = spec
            .build(&DecodeModel::SingleDem(format!("{RAW}{coords}")))
            .unwrap();
        assert_eq!(beam.decode_to_observables(&[1, 1, 1, 0]).unwrap(), 1);
        LEAF_MODELS.with(|models| {
            let models = models.borrow();
            let Some(DecodeModel::StructuredDem(projected)) = models.last() else {
                panic!("expected phase-2 projection");
            };
            assert_eq!(projected.errors[0].components.len(), 2);
        });
        let text = format!("{IRREDUCIBLE}{coords}");
        for model in [
            DecodeModel::SingleDem(text.clone()),
            DecodeModel::StructuredDem(StructuredDem::from_dem_str(&text).unwrap()),
        ] {
            let error = spec.build(&model).err().unwrap().to_string();
            assert!(error.contains("1 irreducible errors"), "{error}");
            assert!(error.contains("beamsearch phase-2 decoder"), "{error}");
        }
        let mut beam = spec
            .build(&DecodeModel::SingleDem(DECOMPOSED.into()))
            .unwrap();
        assert!(beam.decode_obs(&[0, 0, 0]).unwrap().is_zero());
        let DecoderSpec::BeamSearch(config) = &mut spec else {
            unreachable!()
        };
        *config.phase2 = with_drop("astar");
        let error = spec
            .build(&DecodeModel::SingleDem(IRREDUCIBLE.into()))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("beamsearch phase-2 decoder"));
        assert!(error.contains("every graph member to share the policy"));
        assert!(DecoderSpec::parse("beamsearch:phase2=astar").is_err());
    }
}

#[cfg(all(test, feature = "uf", feature = "tesseract", feature = "ldpc"))]
mod unflippable_tests {
    use super::*;
    use crate::batch::DecoderFactory;
    fn with_timeout(test: impl FnOnce() + Send + 'static) {
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            test();
            let _ = send.send(());
        });
        receive
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("decoder failed or timed out");
    }

    #[cfg(all(feature = "pymatching", feature = "fusion-blossom"))]
    #[test]
    fn parity_issue_composites() {
        for name in [
            "perturbed",
            "beamsearch",
            "pecos_uf_correlated",
            "belief_matching",
            "belief_matching_correlated",
            "belief_matching_mgbp",
            "k_mwpm",
            "fusion_blossom",
            "fusion_blossom_serial",
            "fusion_blossom_parallel",
            "fusion_blossom_correlated",
            "perturbed_fb_corr",
            "belief_matching_hybrid:error(0.1) D0 D1 L0\nerror(0.1) D2",
        ] {
            with_timeout(move || {
                let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2";
                let spec = DecoderSpec::parse(name).unwrap();
                let prepared = spec.decode_model(dem).unwrap();
                let mut decoder = spec.build(&prepared.model).unwrap();
                let result = decoder.decode_obs(&[1, 0, 0]);
                assert!(
                    matches!(result, Err(DecoderError::InvalidSyndrome(_))),
                    "{name}: {result:?}"
                );
            });
        }
    }

    #[test]
    fn deep_component_column_decodes_on_every_spec() {
        for name in [
            "astar",
            "astar_full",
            "pecos_uf",
            "pecos_uf:balanced",
            "pecos_uf:accurate",
            "pecos_uf:bp",
            "pecos_uf:bp_serial",
            "pecos_uf_correlated",
            "tesseract",
            "tesseract_trellis",
            "union_find",
            "bp_lsd",
            "bp_osd",
            "belief_find",
            #[cfg(feature = "relay-bp")]
            "relay_bp",
            #[cfg(feature = "relay-bp")]
            "min_sum_bp",
            #[cfg(feature = "mwpf")]
            "mwpf",
            #[cfg(feature = "pymatching")]
            "pymatching",
            #[cfg(feature = "pymatching")]
            "pymatching_uncorrelated",
        ] {
            with_timeout(move || {
                let dem = "error(0.1) D0 D14 L0\nerror(0.1) D1 D9\nerror(0.1) D2 D16\nerror(0.1) D3 D8\nerror(0.1) D4 D16\nerror(0.1) D5 D9\nerror(0.1) D6 D13\nerror(0.1) D7 D10\nerror(0.1) D7 D16\nerror(0.1) D8 D14\nerror(0.1) D9 D12\nerror(0.1) D10 D15\nerror(0.1) D11 D15\nerror(0.1) D12 D14\nerror(0.1) D13 D15\nerror(0.1) D14 D16";
                let mut decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem.into()))
                    .unwrap();
                let mut syndrome = [0; 17];
                syndrome[0] = 1;
                syndrome[14] = 1;
                let result = decoder.decode_obs(&syndrome);
                assert!(result.is_ok(), "{name}: {result:?}");
            });
        }
    }

    const SUPPORT_REDUCING_SPECS: &[&str] = &[
        "union_find",
        "bp_osd",
        "bp_lsd",
        "belief_find",
        #[cfg(feature = "relay-bp")]
        "relay_bp",
        #[cfg(feature = "relay-bp")]
        "min_sum_bp",
    ];

    #[test]
    fn parity_issue_and_biased_support() {
        for name in [
            "astar",
            "astar_full",
            "pecos_uf",
            "pecos_uf:balanced",
            "pecos_uf:accurate",
            "pecos_uf:bp",
            "pecos_uf:bp_serial",
            "tesseract",
            "tesseract_trellis",
            "union_find",
            "bp_lsd",
            "bp_osd",
            "belief_find",
            #[cfg(feature = "relay-bp")]
            "relay_bp",
            #[cfg(feature = "relay-bp")]
            "min_sum_bp",
            #[cfg(feature = "mwpf")]
            "mwpf",
            #[cfg(feature = "pymatching")]
            "pymatching",
            #[cfg(feature = "pymatching")]
            "pymatching_uncorrelated",
        ] {
            with_timeout(move || {
                let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2\ndetector D3";
                let mut decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem.into()))
                    .unwrap();
                let error = decoder.decode_obs(&[1, 0, 0, 0]).unwrap_err();
                assert!(
                    matches!(error, DecoderError::InvalidSyndrome(_)),
                    "{name}: {error}"
                );
                assert!(error.to_string().contains("detector 0 is set in the syndrome the decoder received, inside a set of 2 detectors"), "{name}: {error}");
                assert_eq!(
                    decoder.decode_obs(&[1, 1, 0, 0]).unwrap().to_u64(),
                    Some(1),
                    "{name}"
                );
            });
        }
        for &name in SUPPORT_REDUCING_SPECS {
            with_timeout(move || {
                let plain = pecos_decoder_core::errors::parity_rule_message(&[0], 2);
                for certain in ["", "error(1) L0\n", "error(1) D0\nerror(1) D0 L0\n"] {
                    let mut decoder = DecoderSpec::parse(name)
                        .unwrap()
                        .build(&DecodeModel::SingleDem(format!(
                            "{certain}error(0.1) D0 D1"
                        )))
                        .unwrap();
                    let error = decoder.decode_obs(&[1, 0]).unwrap_err();
                    assert!(!error.to_string().contains("shot XOR"), "{name}: {error}");
                    assert!(
                        matches!(error, DecoderError::InvalidSyndrome(ref message) if message == &plain),
                        "{name}: {error}"
                    );
                }
                let mut decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(
                        "error(1) D0 D2\nerror(0.1) D0 D1".into(),
                    ))
                    .unwrap();
                decoder.decode_obs(&[1, 0, 1]).unwrap();
                let error = decoder.decode_obs(&[0, 0, 1]).unwrap_err();
                assert!(
                    matches!(error, DecoderError::InvalidSyndrome(_)),
                    "{name}: {error}"
                );
                assert!(
                    error.to_string().contains("must have even parity"),
                    "{name}: {error}"
                );
                assert!(error.to_string().contains(&plain), "{name}: {error}");
                let dead = decoder.decode_obs(&[1, 0, 0]).unwrap_err();
                assert!(matches!(dead, DecoderError::InvalidSyndrome(_)));
                assert!(dead.to_string().contains("detector 2 fired"), "{dead}");
                for rejection in [error, dead] {
                    let message = rejection.to_string();
                    for part in [
                        "shot XOR",
                        "certain (p=1) mechanisms",
                        "may be inconsistent",
                        "Check the DEM's p=1 lines.",
                    ] {
                        assert!(message.contains(part), "{name}: {message}");
                    }
                }
            });
        }
    }

    fn assert_bias_rejection(dem: &str, shot: &[u8], details: &[&str], explained: bool) {
        for &name in SUPPORT_REDUCING_SPECS {
            let (dem, shot) = (dem.to_owned(), shot.to_vec());
            let details: Vec<String> = details.iter().map(|&d| d.to_owned()).collect();
            with_timeout(move || {
                let mut decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem))
                    .unwrap();
                let error = decoder.decode_obs(&shot).unwrap_err();
                assert!(
                    matches!(error, DecoderError::InvalidSyndrome(_)),
                    "{name}: {error}"
                );
                let message = error.to_string();
                for detail in &details {
                    assert!(message.contains(detail.as_str()), "{name}: {message}");
                }
                assert_eq!(message.contains("shot XOR"), explained, "{name}: {message}");
            });
        }
    }

    fn assert_unrelated_bias(dem: &str, shot: &[u8], detail: &str) {
        assert_bias_rejection(dem, shot, &[detail], false);
    }

    #[test]
    fn unrelated_bias_parity() {
        // Both rules fail after biasing, but only the second changed parity.
        assert_unrelated_bias(
            "error(0.1) D0 D1\nerror(0.1) D2 D3\nerror(1) D2",
            &[1, 0, 0, 0],
            "detector 0 is set",
        );
    }

    #[test]
    fn unrelated_bias_even_flips() {
        // Two flips inside the reported rule leave it odd.
        assert_unrelated_bias(
            "error(0.1) D0 D1\nerror(1) D0 D1 L0",
            &[1, 0],
            "detector 1 is set",
        );
    }

    #[test]
    fn unrelated_bias_dead_detector() {
        // D3 has a fixed flip, but only D2 fires after biasing.
        assert_unrelated_bias(
            "error(0.1) D0 D1\nerror(1) D3",
            &[0, 0, 1, 1],
            "detector 2 fired",
        );
    }

    #[test]
    fn later_dead_detector_bias_explains() {
        // D2 fires first with no fixed flip; D3 fires only because of its fixed flip.
        assert_bias_rejection(
            "error(0.1) D0 D1\nerror(1) D3",
            &[0, 0, 1, 0],
            &["detector 2 fired", "(2 dead detectors fired)"],
            true,
        );
    }

    #[test]
    fn every_affected_spec_rejects_unflippable_detector() {
        let dem = "error(0.02) D0 L0\nerror(0.03) D1\ndetector D2\n";
        for name in [
            "astar",
            "astar_full",
            "tesseract",
            "tesseract_trellis",
            "pecos_uf",
            "pecos_uf:balanced",
            "pecos_uf:accurate",
            "pecos_uf_correlated",
            "pecos_uf:bp",
            "pecos_uf:bp_serial",
            "union_find",
            #[cfg(feature = "pymatching")]
            "pymatching",
            #[cfg(feature = "pymatching")]
            "pymatching_uncorrelated",
            "ensemble:astar,pecos_uf",
        ] {
            with_timeout(move || {
                let mut issue_decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem.replace(" L0", "")))
                    .unwrap();
                let error = issue_decoder.decode_obs(&[0, 0, 1]).unwrap_err();
                assert!(
                    matches!(error, DecoderError::InvalidSyndrome(_)),
                    "{name}: {error}"
                );
                assert!(error.to_string().contains("detector 2"), "{name}: {error}");
                let mut decoder = DecoderSpec::parse(name)
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem.to_string()))
                    .unwrap();
                let error = decoder.decode_obs(&[0, 0, 1]).unwrap_err();
                assert!(
                    matches!(error, DecoderError::InvalidSyndrome(_)),
                    "{name}: {error}"
                );
                assert!(error.to_string().contains("detector 2"), "{name}: {error}");
                assert_eq!(
                    decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(),
                    Some(1),
                    "{name}"
                );
                assert_eq!(
                    decoder.decode_obs(&[0, 0, 0]).unwrap().to_u64(),
                    Some(0),
                    "{name}"
                );
            });
        }
    }

    #[test]
    fn window_crossing_edge_keeps_support() {
        let dem = "error(0.1) D1 D2 L0\nerror(0.01) D0\nerror(0.01) D2\ndetector(0, 0, 0) D0\ndetector(0, 0, 1) D1\ndetector(0, 0, 2) D2\n";
        let mut decoder = DecoderSpec::parse("windowed:step=1,buf=1,inner=pecos_uf")
            .unwrap()
            .build(&DecodeModel::SingleDem(dem.to_string()))
            .unwrap();
        assert_eq!(decoder.decode_obs(&[0, 1, 1]).unwrap().to_u64(), Some(1));
    }
    #[test]
    fn union_find_zero_probability_and_nonbinary() {
        with_timeout(|| {
            for p in [0.0, 0.02] {
                let dem = format!("error(0.02) D0\nerror(0.03) D1\nerror({p}) D2 L0");
                let mut decoder = DecoderSpec::parse("union_find")
                    .unwrap()
                    .build(&DecodeModel::SingleDem(dem))
                    .unwrap();
                let result = decoder.decode_obs(&[0, 0, 1]);
                if p == 0.0 {
                    assert!(result.unwrap_err().to_string().contains("detector 2"));
                } else {
                    assert_eq!(result.unwrap().to_u64(), Some(1));
                }
            }
            let dem = "error(0.1) D0 D1 L0\nerror(0.1) D0\nerror(0.1) D1";
            let mut decoder = DecoderSpec::parse("union_find")
                .unwrap()
                .build(&DecodeModel::SingleDem(dem.into()))
                .unwrap();
            assert!(
                decoder
                    .decode_obs(&[1, 2])
                    .unwrap_err()
                    .to_string()
                    .contains("index 1 must be 0 or 1")
            );
        });
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn beam_refuses_truncated_core_column() {
        let model = DecodeModel::SingleDem(
            "error(0.1) D5 L0
             error(0.1) D0 D4 L0
             error(0.1) D1 D3 L1
             detector(0,0,0) D0
             detector(1,0,0) D1
             detector(2,0,1) D2
             detector(3,0,1) D3
             detector(4,0,2) D4
             detector(5,0,2) D5"
                .into(),
        );
        for name in [
            "beamsearch:step=1,buffer=1",
            "beamsearch:step=1",
            "beamsearch:step=1,buffer=0",
        ] {
            let result = DecoderSpec::parse(name).unwrap().build(&model);
            let Err(DecoderError::InvalidConfiguration(message)) = result else {
                panic!("{name} must refuse a truncated core column");
            };
            assert!(message.contains("buffer 1"), "{message}");
            assert!(message.contains("longest component span 2"), "{message}");
            assert!(message.contains("D0 at time 0, D4 at time 2"), "{message}");
            assert!(
                message.contains("without a time coordinate has time 0"),
                "{message}"
            );
            assert!(message.contains("core_extend 0"), "{message}");
            assert!(message.contains("raise buffer to at least 2"), "{message}");
        }
        let mut decoder = DecoderSpec::parse("beamsearch:step=1,buffer=2")
            .unwrap()
            .build(&model)
            .unwrap();
        assert_eq!(
            decoder.decode_to_observables(&[1, 0, 0, 0, 1, 0]).unwrap(),
            1
        );
        assert!(matches!(
            decoder.decode_obs(&[1, 0, 0, 0, 0, 0]),
            Err(DecoderError::InvalidSyndrome(_))
        ));
    }

    #[cfg(feature = "pymatching")]
    fn assert_beam_matches_pymatching(dem: &str, syndrome: &[u8]) {
        let model = DecodeModel::SingleDem(dem.into());
        let predict = |name| {
            DecoderSpec::parse(name)
                .unwrap()
                .build(&model)
                .unwrap()
                .decode_obs(syndrome)
                .unwrap()
        };
        assert_eq!(predict("beamsearch"), predict("pymatching"));
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn beam_defers_to_pymatching() {
        let dem = "error(0.1) D0 D1 L0
                   error(0) D2 D4 L0 L1
                   error(0.1) D2 D3 L0
                   error(0.1) D2 D3 L0 L1
                   error(0.1) D2 D3 L0
                   error(0.1) D2 D3
                   error(0.1) D2 D3 L0 L1
                   error(0.1) D2 D3 ^ D3 D4 ^ D2 D4 L1
                   detector(0,0,0) D0
                   detector(1,0,0) D1
                   detector(2,0,0) D2
                   detector(3,0,0) D3
                   detector(4,0,0) D4
                   detector(5,0,0) D5";
        assert_beam_matches_pymatching(dem, &[0, 0, 1, 0, 1, 0]);
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn beam_defers_window_parity_to_pymatching() {
        // Each pair must have even parity in the window. PyMatching keeps
        // the D1-D2 edge of the cancelling triangle in the full model.
        let dem = "error(0.1) D0 D1
                   error(0.1) D2 D3
                   error(0.1) D4 D5
                   error(0.1) D1 D2 L0 ^ D2 D4 ^ D1 D4";
        assert_beam_matches_pymatching(dem, &[0, 1, 1, 0, 0, 0]);
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn beam_defers_zero_xor_components_to_pymatching() {
        let dem = "error(0.1) D0 D1
                   error(0.1) D1 D2 ^ D2 D3 ^ D1 D3 L0
                   detector(0,0,0) D0
                   detector(1,0,0) D1
                   detector(2,0,0) D2
                   detector(3,0,0) D3";
        assert_beam_matches_pymatching(dem, &[0, 1, 0, 1]);
    }

    #[cfg(feature = "pymatching")]
    #[test]
    fn beam_phase2_errors_use_global_indices() {
        use std::fmt::Write;
        let mut dem = String::from("error(0.1) D0 L0\n");
        for d in 0..12 {
            write!(dem, "error(0.1) D{d} D{}\ndetector(0,0,{d}) D{d}\n", d + 1).unwrap();
        }
        // D12 is isolated: end the chain at D11.
        dem = dem.replace("error(0.1) D11 D12\n", "");
        dem.push_str("detector(0,0,12) D12\n");
        for name in ["beamsearch", "beamsearch:step=3", "beamsearch:step=2,buf=1"] {
            let mut decoder = DecoderSpec::parse(name)
                .unwrap()
                .build(&DecodeModel::SingleDem(dem.clone()))
                .unwrap();
            let mut syndrome = vec![0; 13];
            syndrome[12] = 1;
            assert!(
                decoder
                    .decode_obs(&syndrome)
                    .unwrap_err()
                    .to_string()
                    .contains("detector 12 fired")
            );
        }
    }

    #[test]
    fn union_find_rejects_biased_out_of_span_shots() {
        with_timeout(|| {
            let mut decoder = build_union_find("error(1) D0\nerror(0.1) D0 D1 L0").unwrap();
            for syndrome in [[0, 0], [1, 1]] {
                assert!(matches!(
                    decoder.decode_obs(&syndrome),
                    Err(DecoderError::InvalidSyndrome(_))
                ));
            }
            assert_eq!(decoder.decode_obs(&[1, 0]).unwrap().to_u64(), Some(0));
            assert_eq!(decoder.decode_obs(&[0, 1]).unwrap().to_u64(), Some(1));
            assert!(build_union_find("detector D0").is_err());
            let mut decoder = build_union_find("error(1) D0 L0\nerror(0.1) D0 L1").unwrap();
            assert_eq!(decoder.decode_obs(&[0]).unwrap().to_u64(), Some(3));
        });
    }
}
