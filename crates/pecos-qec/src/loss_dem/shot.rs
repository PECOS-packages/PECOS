//! Joint loss assignments and group-wise posterior mixing.
//!
//! For each engine draw d, `f_d` is the absolute prior mass of its nonempty-flag
//! branches. Joint trajectory weights are multiplied by `1 / (1 - f_d)` per
//! selected draw; the shared product of other draws' `(1 - f_d)` cancels.
//! A draw with `f_d >= 1` has no finite odds representation and is rejected.
//! These catalog odds omit assignment-dependent blocked-draw survival;
//! `BlockedDrawOdds` marks any group with multiple pre-merge alternatives.
//! Dynamics groups share flags or draws, block seeds, or encounter the same
//! indexed action while lost. Refinement applies these predicates to surviving
//! joint paths before reference/swap replay. `PrunedDynamics` bounds omitted
//! interactions through `pruned_mass_upper_bound`. A failing
//! star is localised by one greedy subset pass; its groups are merged by path
//! products, then checked again. Only the mixer merges identical affine forms.
mod joint;
#[cfg(test)]
mod tests;

use super::branches::{effect, emit_normal_form};
use super::{
    Approximation, BranchId, BranchNormalForm, FalseAlarmTag, LossCatalog, LossDemError, ProbeId,
    Span, invalid,
};
use crate::DetectorErrorModel;
use crate::fault_tolerance::dem_builder::{DemOutput, DetectorDef, FaultContribution};
use joint::{CachedWalk, PathKey};
use pecos_core::BitSet;
use pecos_decoder_core::obs_mask::ObsMask;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Required shot bounds. Search and assignment caps apply separately per group.
#[derive(Debug, Clone, Copy)]
pub struct ShotLimits {
    /// Maximum root sets, joint-path alternatives, and effect-merged products
    /// per group, before the mixer combines identical affine forms.
    pub max_assignments: usize,
    /// Maximum recursive search entries per group, including representative selection.
    /// Excludes index and group construction.
    pub max_search_nodes: usize,
    /// Maximum distinct multi-root walks required by a shot, including cache hits.
    /// Walks from discarded refinement groupings count too. Single-root catalog
    /// paths do not count. Exceeding this bound produces
    /// `AssignmentError::JointWalkLimit`.
    pub max_joint_walks: usize,
    /// Maximum rank enumerated by E2's correlated emitter.
    pub max_correlated_rank: usize,
}

/// One exclusive alternative within an independent group.
#[derive(Debug, Clone)]
pub struct ShotAlternative {
    /// Catalog branch IDs identifying this alternative. A single-root alternative
    /// carries its own path's `BranchId`, so different branches of the same root
    /// remain distinguishable in both `ShotDem::assignments` and
    /// `ShotDemBuilder::assignments`. Multi-root joint paths have no catalog ID
    /// of their own and retain the catalog branches of their generating cover.
    /// Effect-merged alternatives concatenate their members' own IDs in member
    /// order. Empty for constructed forms. Mixer-only representatives stay internal.
    pub branches: Vec<BranchId>,
    /// Joint path weight times `1 / (1 - f_d)` per selected draw, before
    /// posterior normalisation for a dynamics-group alternative. An effect-merged
    /// alternative instead carries the product of its members' posteriors, equal
    /// to its own `pi`. Mixer-only classes sum these within-group weights.
    pub weight: f64,
    /// Posterior probability within this group. An effect-merged product can
    /// round to zero when its true value is below the smallest subnormal;
    /// it behaves as its negligible true value would in the mixture.
    pub pi: f64,
    /// Reduced constant and span of the jointly replayed path.
    pub normal_form: BranchNormalForm,
    /// False-alarm removals of this joint path (identical within a merged class).
    pub removals: BTreeSet<FalseAlarmTag>,
}

/// Pure mixing inputs: background with the union of removals omitted, and the
/// omitted channels' unmerged, metadata-bearing contributions. Invisible Paulis
/// need not be retained; each tag originates in exactly one uniform X/Y/Z channel.
#[derive(Debug, Clone)]
pub struct ShotBackground {
    /// Background after removing every tag that any alternative removes.
    pub dem: DetectorErrorModel,
    /// Contributions of precisely those removed tags, before merging.
    pub removed: BTreeMap<FalseAlarmTag, Vec<FaultContribution>>,
}

/// Normalised decoder input and its affine offset.
#[derive(Debug, Clone)]
pub struct ShotDem {
    /// Standard DEM, with all probabilities in (0, 1/2].
    pub dem: DetectorErrorModel,
    /// XOR into the measured syndrome before decoding.
    pub detector_bias: Vec<u8>,
    /// XOR into the decoder's observable prediction.
    pub observable_bias: ObsMask,
    /// Final independent groups with posterior probabilities, before identical
    /// affine forms are combined for mixing. Effect-coupled dynamics groups are
    /// materialised as Cartesian products, so these groups may be coarser than
    /// `ShotDemBuilder::assignments()`' dynamics grouping.
    pub assignments: Vec<Vec<ShotAlternative>>,
    /// Representation approximations, including those inherited from E2.
    pub approximations: BTreeSet<Approximation>,
    /// UPPER bound on absolute pruned prior mass, not posterior mass.
    /// Pruned keys are lower bounds on final flag sets.
    pub pruned_mass_upper_bound: f64,
    /// Sum of odds `w_b / (1 - f_d)` over distinct hidden branches, counted once
    /// per shot. A first-order upper bound on omitted relative mass; usually
    /// nonzero on ambiguous shots. See `Approximation::HiddenRoots`.
    pub hidden_root_mass: f64,
    /// Joint weights times selected-draw odds corrections for positive paths
    /// discarded because a selected root owns no flag; excludes blocked seeds.
    pub preempted_mass: f64,
    /// Probability of two or more groups departing from their representative
    /// paths, whose simultaneous effects the star check has not verified. Zero
    /// unless `Approximation::CrossGroupEffects` is set.
    pub cross_group_unverified_mass: f64,
}

/// Assignment failures are cacheable and retain the offending probe set.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AssignmentError {
    /// Distinct multi-root walks exceeded the per-shot budget, cache hits included.
    #[error(
        "joint walk limit for probes {probes:?}: max_joint_walks = {max}; \
         increase ShotLimits::max_joint_walks"
    )]
    JointWalkLimit {
        /// Group being constructed.
        probes: BTreeSet<ProbeId>,
        /// Caller-supplied per-shot cap.
        max: usize,
    },
    /// A multi-root walk exceeded the catalog's explored-path bound.
    #[error(
        "joint walk branch limit for probes {probes:?}: max_branches = {max}; \
         increase max_branches or min_branch_weight"
    )]
    JointWalkBranchLimit {
        /// Group being constructed.
        probes: BTreeSet<ProbeId>,
        /// Catalog's per-walk cap.
        max: usize,
    },
    /// Symbolic replay or weight normalization failed. Catalog underflow is
    /// reported when coverage, a cover, or a joint alternative is missing and
    /// relevant catalog range loss was recorded. At a stable refinement pass,
    /// an empty group reports underflow if any joint walk in that pass lost a
    /// shot-compatible path whose cone meets a shot probe, including walks of
    /// non-empty groups. This is conservative: pruning may be the actual cause of
    /// the empty group. Nonfinite dynamics-group totals report overflow; diagnostic
    /// mass is nonfatal.
    #[error("joint replay for probes {probes:?}: {message}")]
    Replay {
        /// Full requested flags for missing catalog coverage; the affected group's
        /// probes for cover, walk, or normalization errors; or the union of the
        /// participating groups' probes for cross-group replay. For a deferred
        /// empty-group error, these are the first empty group's probes, not
        /// necessarily the probes of the walk that recorded underflow.
        probes: BTreeSet<ProbeId>,
        /// Underlying replay diagnostic.
        message: String,
    },
    /// Cover and representative traversal exceeded the group's work budget.
    #[error(
        "search node limit for probes {probes:?}: visited {visited} nodes, max_search_nodes = {max}; increase max_search_nodes or simplify the catalog's ambiguous groups"
    )]
    SearchNodeLimit {
        /// Group's probe set.
        probes: BTreeSet<ProbeId>,
        /// Count including the first node beyond the bound.
        visited: u128,
        /// Caller-supplied per-group bound.
        max: usize,
    },
    /// A flag does not name a catalog probe.
    #[error("invalid probes {probes:?}; catalog has {probe_count} probes")]
    InvalidProbe {
        /// Requested flags.
        probes: BTreeSet<ProbeId>,
        /// Number of valid probe IDs.
        probe_count: usize,
    },
    /// No positive-weight assignment explains this flag set.
    #[error("no assignment for probes {probes:?}{}", pruning_hint(*.pruning_possible))]
    NoAssignment {
        /// Full requested flags when catalog coverage is missing; otherwise
        /// the probes of the group with no compatible cover or joint alternative.
        probes: BTreeSet<ProbeId>,
        /// Recorded pruning has flags compatible with the full shot.
        pruning_possible: bool,
    },
    /// Root sets, joint paths, or effect-merged products exceed the group's
    /// assignment bound.
    #[error("{}", assignment_limit_message(.probes, *.max, .group_sizes))]
    TooManyAssignments {
        /// Requested flags.
        probes: BTreeSet<ProbeId>,
        /// Caller-supplied cap.
        max: usize,
        /// Member path counts for an effect-merged product; empty for search caps.
        group_sizes: Vec<usize>,
    },
}

fn has_pruned_paths(dropped: &BTreeMap<BTreeSet<ProbeId>, f64>, flags: &BTreeSet<ProbeId>) -> bool {
    // Catalog pruning records positive mass; relevance depends only on the flag key.
    dropped.keys().any(|key| key.is_subset(flags))
}

fn pruning_hint(pruning_possible: bool) -> &'static str {
    if pruning_possible {
        "; min_branch_weight pruning may remove survivors; lower min_branch_weight"
    } else {
        ""
    }
}

fn assignment_limit_message(probes: &BTreeSet<ProbeId>, max: usize, sizes: &[usize]) -> String {
    if sizes.is_empty() {
        return format!(
            "at least max + 1 assignments (max = {max}) for probes {probes:?}; \
             increase ShotLimits::max_assignments"
        );
    }
    let product = sizes
        .iter()
        .try_fold(1usize, |product, &size| product.checked_mul(size))
        .map_or_else(
            || format!("more than {}", usize::MAX),
            |product| product.to_string(),
        );
    format!(
        "effect-merged product for probes {probes:?}: member group sizes {sizes:?}, \
         product size {product}; exceeds ShotLimits::max_assignments = {max}; \
         increase ShotLimits::max_assignments or reduce the group ambiguity"
    )
}

/// Failures produced by shot construction, without decoder-layer variants.
#[derive(Debug, thiserror::Error)]
pub enum ShotBuildError {
    /// Invalid probes, incompatible assignments or an exceeded search limit.
    #[error(transparent)]
    Assignment(#[from] AssignmentError),
    /// Invalid probabilities, dimensions or catalog/background data.
    #[error(transparent)]
    Dem(#[from] LossDemError),
}

pub(super) fn reduce(vector: &BitSet, span: &Span) -> Result<BitSet, LossDemError> {
    Ok(Span::new(span.width(), std::slice::from_ref(vector))?
        .quotient(span)?
        .basis()
        .first()
        .cloned()
        .unwrap_or_default())
}

/// Apply the E3 mixing rule to independent groups, then add the exact on/off
/// false-alarm marginals and normalise. This function has no catalog or engine
/// dependency. The builder represents empty flags by one group containing one
/// empty alternative at pi=1. Zero groups are also accepted as the equivalent
/// identity (background-only) input; an empty group is invalid.
/// Posterior sums are checked with a count-scaled floating-point error bound.
///
/// # Errors
/// Rejects invalid probabilities, dimensions, or missing false-alarm data.
pub fn mix_shot_dem(
    groups: &[Vec<ShotAlternative>],
    background: &ShotBackground,
    max_correlated_rank: usize,
) -> Result<ShotDem, LossDemError> {
    let (detector_width, observable_width) = dimensions(&background.dem)?;
    let width = detector_width + observable_width;
    let mut dem = background.dem.clone();
    let mut bias = BitSet::new();
    let mut approximations = BTreeSet::new();
    for (group_index, group) in groups.iter().enumerate() {
        let (total, roundoff) = group
            .iter()
            .fold((0.0_f64, 0.0_f64), |(sum, tolerance), a| {
                (sum + a.pi, tolerance + 8.0 * f64::EPSILON)
            });
        if group.is_empty()
            || group
                .iter()
                .any(|a| !a.pi.is_finite() || !(0.0..=1.0).contains(&a.pi))
            || (total - 1.0).abs() > roundoff
        {
            return Err(invalid(format!(
                "group {group_index} has total posterior mass {total} and probabilities {:?}; require finite probabilities in [0, 1] summing to one",
                group.iter().map(|a| a.pi).collect::<Vec<_>>()
            )));
        }
        let mut common = group[0].normal_form.span.clone();
        let mut reference = 0;
        for (index, alternative) in group.iter().enumerate() {
            if alternative.normal_form.span.width() != width {
                return Err(invalid(format!(
                    "group {group_index}, alternative {index}: normal-form width {} differs from background width {width}",
                    alternative.normal_form.span.width()
                )));
            }
            common = common.intersection(&alternative.normal_form.span)?;
            if alternative.pi > group[reference].pi {
                reference = index;
            }
        }
        for vector in common.basis() {
            dem.add_direct_contribution(effect(vector, detector_width)?, 0.5);
        }
        let reference_constant = reduce(
            &group[reference].normal_form.constant,
            &group[reference].normal_form.span,
        )?;
        bias ^= &reference_constant;
        for (index, alternative) in group.iter().enumerate() {
            let form = &alternative.normal_form;
            let constant = if index == reference {
                BitSet::new()
            } else {
                let mut delta = form.constant.clone();
                delta ^= &reference_constant;
                reduce(&delta, &form.span)?
            };
            approximations.extend(emit_normal_form(
                &mut dem,
                &BranchNormalForm {
                    constant,
                    span: form.span.quotient(&common)?,
                },
                alternative.pi,
                max_correlated_rank,
                detector_width,
            )?);
        }
    }
    let removals: BTreeSet<_> = groups
        .iter()
        .flatten()
        .flat_map(|a| &a.removals)
        .copied()
        .collect();
    if removals != background.removed.keys().copied().collect() {
        return Err(invalid(format!(
            "false-alarm removal tags {removals:?} differ from supplied tags {:?}",
            background.removed.keys().collect::<Vec<_>>()
        )));
    }
    for tag in removals {
        let keep: f64 = groups
            .iter()
            .map(|group| {
                group
                    .iter()
                    .filter(|a| !a.removals.contains(&tag))
                    .map(|a| a.pi)
                    .sum::<f64>()
            })
            .product();
        if keep > 0.0 && keep < 1.0 {
            approximations.insert(Approximation::FalseAlarmMixture);
        }
        for contribution in &background.removed[&tag] {
            let mut retained = contribution.clone();
            let p = contribution.probability;
            // Rationalised form of (1 - sqrt(1 - keep * (1 - (1 - 2p)^2))) / 2.
            let channel = keep * 4.0 * p * (1.0 - p);
            retained.probability = channel / (2.0 * (1.0 + (1.0 - channel).max(0.0).sqrt()));
            dem.push_contribution(retained);
        }
    }
    let mut result = normalise(&dem, &bias)?;
    result.assignments = groups.to_vec();
    result.approximations = approximations;
    Ok(result)
}

// num_detectors() counts definitions, whereas decoder coordinates use max ID + 1.
// Include implicit targets before folding, so the pure and catalog paths agree.
fn dimensions(dem: &DetectorErrorModel) -> Result<(usize, usize), LossDemError> {
    let detectors = dem
        .detectors
        .iter()
        .map(|d| d.id)
        .chain(
            dem.contributions()
                .iter()
                .flat_map(|c| c.effect.detectors.iter().copied()),
        )
        .max();
    let observables = dem
        .observables()
        .map(|o| o.id)
        .chain(
            dem.contributions()
                .iter()
                .flat_map(|c| c.effect.dem_outputs.iter().copied()),
        )
        .max();
    let width = |last: Option<u32>| -> Result<usize, LossDemError> {
        last.map_or(Ok(0), |id| {
            usize::try_from(u64::from(id) + 1)
                .map_err(|_| invalid(format!("DEM dimension {} exceeds usize", u64::from(id) + 1)))
        })
    };
    Ok((width(detectors)?, width(observables)?))
}

pub(super) fn normalise(dem: &DetectorErrorModel, bias: &BitSet) -> Result<ShotDem, LossDemError> {
    let (detector_width, observable_width) = dimensions(dem)?;
    let mut detector_bias = vec![0; detector_width];
    let mut observable_bias = ObsMask::new();
    for bit in bias {
        if bit < detector_bias.len() {
            detector_bias[bit] ^= 1;
        } else {
            observable_bias.toggle(bit - detector_bias.len());
        }
    }
    let mut normalised = dem.clone_without_contributions();
    // A source may be the only mention of the highest ID. Keep its declaration
    // when folding it, including gaps in detector and observable IDs.
    if detector_width > 0 {
        let id = u32::try_from(detector_width - 1)
            .map_err(|_| invalid(format!("detector ID {} exceeds u32", detector_width - 1)))?;
        if !normalised.detectors.iter().any(|d| d.id == id) {
            normalised.add_detector(DetectorDef::new(id));
        }
    }
    if observable_width > normalised.num_observables() {
        let id = u32::try_from(observable_width - 1).map_err(|_| {
            invalid(format!(
                "observable ID {} exceeds u32",
                observable_width - 1
            ))
        })?;
        normalised.add_observable(DemOutput::new(id));
    }
    for source in dem.contributions() {
        let mut source = source.clone();
        if !source.probability.is_finite() || !(0.0..=1.0).contains(&source.probability) {
            return Err(invalid(format!(
                "invalid mechanism probability {}",
                source.probability
            )));
        }
        if source.probability > 0.5 {
            for &d in &source.effect.detectors {
                let bit = detector_bias.get_mut(d as usize).ok_or_else(|| {
                    invalid(format!(
                        "mechanism detector {d} exceeds width {detector_width}"
                    ))
                })?;
                *bit ^= 1;
            }
            for &o in &source.effect.dem_outputs {
                observable_bias.toggle(o as usize);
            }
            source.probability = 1.0 - source.probability;
        }
        if source.probability > 0.0 {
            normalised.push_contribution(source);
        }
    }
    Ok(ShotDem {
        dem: normalised,
        detector_bias,
        observable_bias,
        assignments: Vec::new(),
        approximations: BTreeSet::new(),
        pruned_mass_upper_bound: 0.0,
        hidden_root_mass: 0.0,
        preempted_mass: 0.0,
        cross_group_unverified_mass: 0.0,
    })
}

/// Per-catalog index, borrowed immutably so its caches cannot become stale.
/// Build once and reuse for all flag patterns in a run. Connected dynamics
/// groups search distinct (root, flag-set) items for irredundant covers, under
/// per-group search and alternative caps. Effect-coupled groups are materialised
/// as bounded products; other groups remain factored. Pair compatibility, joint
/// walks and union normal forms are cached across shots; walk budgets count
/// required walks even on cache hits.
/// Surviving joint paths refine these groups on flags, seed blocking and lost
/// actions, including seed slots, to a fixed point before effect checks.
/// `Approximation::PrunedDynamics` bounds omitted pruned interactions through
/// `ShotDem::pruned_mass_upper_bound`.
#[derive(Debug)]
pub struct ShotDemBuilder<'a> {
    catalog: &'a LossCatalog,
    parts: Vec<Item<'a>>,
    by_probe: Vec<Vec<usize>>,
    nonflagging: BTreeMap<Draw, f64>,
    compatible_cache: RefCell<BTreeMap<(BranchId, BranchId), bool>>,
    coupled_cache: RefCell<BTreeMap<(usize, usize), bool>>,
    lost_actions: RefCell<BTreeMap<BranchId, BTreeSet<usize>>>,
    joint_cache: RefCell<BTreeMap<Vec<super::RootKey>, Arc<CachedWalk>>>,
    union_cache: RefCell<BTreeMap<Vec<PathKey>, BranchNormalForm>>,
}

#[cfg(test)]
thread_local! {
    pub(super) static UNION_MISSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static MERGE_ROUNDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static HIDDEN_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PAIR_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static DRAW_MASS_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static COVER_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
struct Item<'a> {
    flags: &'a BTreeSet<ProbeId>,
    branches: Vec<BranchId>,
}

type Component = BTreeSet<usize>;
type GroupCovers = (BTreeSet<ProbeId>, Vec<Vec<BranchId>>);
type Draw = (
    super::RootKind,
    Option<usize>,
    super::Location,
    super::RootPhase,
);

// Both catalog and joint-path grouping use the same overlap and connectivity
// primitives. Catalog grouping preserves the traversal order used on dev;
// refinement explicitly orders merged sets by their lowest member position.
fn overlaps<T: Ord>(left: &BTreeSet<T>, right: &BTreeSet<T>) -> bool {
    !left.is_disjoint(right)
}

fn connected_components(
    parts: &Component,
    connected: impl Fn(usize, usize) -> bool,
) -> Vec<Component> {
    let mut result: Vec<Component> = Vec::new();
    for &part in parts {
        let mut component = BTreeSet::from([part]);
        let mut index = 0;
        while index < result.len() {
            if component
                .iter()
                .any(|&a| result[index].iter().any(|&b| connected(a, b)))
            {
                component.extend(result.remove(index));
                index = 0;
            } else {
                index += 1;
            }
        }
        result.push(component);
    }
    result
}

struct Search<'a> {
    probes: &'a BTreeSet<ProbeId>,
    visited: usize,
    max_nodes: usize,
    max_assignments: usize,
}

impl Search<'_> {
    fn visit(&mut self) -> Result<(), AssignmentError> {
        if self.visited >= self.max_nodes {
            return Err(AssignmentError::SearchNodeLimit {
                probes: self.probes.clone(),
                visited: self.visited as u128 + 1,
                max: self.max_nodes,
            });
        }
        self.visited += 1;
        Ok(())
    }
}

impl<'a> ShotDemBuilder<'a> {
    /// Index flag keys and aggregate draw masses once for all subsequent shots.
    ///
    /// # Errors
    /// Rejects nonfinite, negative, or at-least-one flagging mass by draw.
    pub fn new(catalog: &'a LossCatalog) -> Result<Self, LossDemError> {
        let mut items = BTreeMap::<_, Vec<_>>::new();
        for (flags, ids) in &catalog.by_flags {
            if flags.is_empty() {
                continue;
            }
            for &id in ids {
                let branch = &catalog.roots[id.root].branches[id.branch];
                if branch.weight > 0.0 {
                    items.entry((flags, id.root)).or_default().push(id);
                }
            }
        }
        let parts: Vec<_> = items
            .into_iter()
            .map(|((flags, _), mut branches)| {
                branches.sort_unstable();
                Item { flags, branches }
            })
            .collect();
        let mut by_probe = vec![Vec::new(); catalog.outputs.probes.len()];
        for (index, part) in parts.iter().enumerate() {
            for probe in part.flags {
                if let Some(keys) = by_probe.get_mut(probe.0) {
                    keys.push(index);
                }
            }
        }
        Ok(Self {
            catalog,
            parts,
            by_probe,
            nonflagging: Self::nonflagging_mass(catalog)?,
            compatible_cache: RefCell::new(BTreeMap::new()),
            coupled_cache: RefCell::new(BTreeMap::new()),
            lost_actions: RefCell::new(BTreeMap::new()),
            joint_cache: RefCell::new(BTreeMap::new()),
            union_cache: RefCell::new(BTreeMap::new()),
        })
    }

    fn draw(&self, id: BranchId) -> Draw {
        let key = &self.catalog.roots[id.root].key;
        (key.kind, key.channel, key.location, key.phase)
    }

    fn nonflagging_mass(catalog: &LossCatalog) -> Result<BTreeMap<Draw, f64>, LossDemError> {
        #[cfg(test)]
        DRAW_MASS_EVALUATIONS.with(|c| c.set(c.get() + 1));
        let mut flagging = BTreeMap::<Draw, f64>::new();
        for entry in &catalog.roots {
            for leaf in &entry.branches {
                if !leaf.flags.is_empty() {
                    *flagging
                        .entry((
                            entry.key.kind,
                            entry.key.channel,
                            entry.key.location,
                            entry.key.phase,
                        ))
                        .or_default() += leaf.weight;
                }
            }
        }
        flagging
            .into_iter()
            .map(|(draw, mass)| {
                if !mass.is_finite() || !(0.0..1.0).contains(&mass) {
                    Err(LossDemError::InvalidDrawMass {
                        draw: format!("{draw:?}"),
                        mass,
                    })
                } else {
                    Ok((draw, 1.0 - mass))
                }
            })
            .collect()
    }

    // Histories are in Program action order. Only changes strictly BEFORE the
    // target root can suppress its draw. Events require both operands present,
    // including an I/Z partner, not just the operand labeled L.
    fn blocks(&self, branch: BranchId, root: usize) -> bool {
        let target = &self.catalog.roots[root];
        let history = &self.catalog.roots[branch.root].branches[branch.branch].lost_over_time;
        Self::history_blocks(history, target.action_index, &target.qubits)
    }

    fn history_blocks(
        history: &[super::branches::LossMoment],
        action: usize,
        qubits: &[usize],
    ) -> bool {
        let before = history.partition_point(|moment| moment.action_index < action);
        before
            .checked_sub(1)
            .is_some_and(|index| qubits.iter().any(|q| history[index].lost.contains(q)))
    }

    fn compatible(&self, left: BranchId, right: BranchId) -> bool {
        let key = (left.min(right), left.max(right));
        if let Some(&value) = self.compatible_cache.borrow().get(&key) {
            return value;
        }
        #[cfg(test)]
        PAIR_EVALUATIONS.with(|c| c.set(c.get() + 1));
        let value = !self.blocks(left, right.root) && !self.blocks(right, left.root);
        self.compatible_cache.borrow_mut().insert(key, value);
        value
    }

    fn candidates(&self, part: usize) -> impl Iterator<Item = BranchId> + '_ {
        self.parts[part].branches.iter().copied()
    }

    // Reused by catalog grouping and joint refinement; never scan a catalog
    // history again merely because its path is selected in another shot.
    fn index_lost_actions(&self, id: BranchId) {
        self.lost_actions.borrow_mut().entry(id).or_insert_with(|| {
            let branch = &self.catalog.roots[id.root].branches[id.branch];
            self.catalog
                .replay
                .program
                .lost_actions(&branch.lost_over_time)
        });
    }

    fn dynamics_coupled(&self, left: BranchId, right: BranchId) -> bool {
        for id in [left, right] {
            self.index_lost_actions(id);
        }
        let actions = self.lost_actions.borrow();
        overlaps(
            actions
                .get(&left)
                .expect("both compared branches have indexed lost actions"),
            actions
                .get(&right)
                .expect("both compared branches have indexed lost actions"),
        )
    }

    fn coupled(&self, left: usize, right: usize) -> bool {
        let key = (left.min(right), left.max(right));
        if let Some(&value) = self.coupled_cache.borrow().get(&key) {
            return value;
        }
        #[cfg(test)]
        PAIR_EVALUATIONS.with(|c| c.set(c.get() + 1));
        let value = self.candidates(left).any(|a| {
            self.candidates(right).any(|b| {
                self.draw(a) == self.draw(b)
                    || !self.compatible(a, b)
                    || self.dynamics_coupled(a, b)
            })
        });
        self.coupled_cache.borrow_mut().insert(key, value);
        value
    }

    // Physical exclusion, like shared draws, is a dependency: it must not be
    // factored across independent groups. Zero-weight candidates
    // never create either kind of dependency.
    fn components(&self, parts: &Component) -> Vec<Component> {
        connected_components(parts, |a, b| {
            overlaps(self.parts[a].flags, self.parts[b].flags) || self.coupled(a, b)
        })
    }

    // Search distinct (root, flag-set) items. Overlap is allowed; a complete
    // cover must give every item a private probe. Compatibility of item pairs
    // is necessary; enumerate finds the first jointly compatible representatives.
    fn covers(
        &self,
        remaining: &BTreeSet<ProbeId>,
        allowed: &Component,
        chosen: &mut Component,
        out: &mut BTreeMap<Vec<usize>, Vec<BranchId>>,
        search: &mut Search<'_>,
    ) -> Result<(), AssignmentError> {
        search.visit()?;
        let Some(probe) = remaining.first() else {
            #[cfg(test)]
            COVER_VISITS.with(|count| count.set(count.get() + 1));
            if !chosen.iter().all(|&part| {
                self.parts[part].flags.iter().any(|probe| {
                    chosen
                        .iter()
                        .all(|&other| part == other || !self.parts[other].flags.contains(probe))
                })
            }) {
                return Ok(());
            }
            let roots: Vec<_> = chosen
                .iter()
                .map(|&part| self.parts[part].branches[0].root)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            if out.contains_key(&roots) {
                return Ok(());
            }
            if let Some(representatives) = self.enumerate(
                &chosen.iter().copied().collect::<Vec<_>>(),
                &mut Vec::new(),
                search,
            )? {
                out.insert(roots, representatives);
                if out.len() > search.max_assignments {
                    return Err(AssignmentError::TooManyAssignments {
                        probes: search.probes.clone(),
                        max: search.max_assignments,
                        group_sizes: Vec::new(),
                    });
                }
            }
            return Ok(());
        };
        for &part in &self.by_probe[probe.0] {
            if !allowed.contains(&part) || chosen.contains(&part) {
                continue;
            }
            if chosen.iter().any(|&other| {
                !self.candidates(part).any(|a| {
                    self.candidates(other)
                        .any(|b| self.draw(a) != self.draw(b) && self.compatible(a, b))
                })
            }) {
                continue;
            }
            chosen.insert(part);
            self.covers(
                &remaining
                    .difference(self.parts[part].flags)
                    .copied()
                    .collect(),
                allowed,
                chosen,
                out,
                search,
            )?;
            chosen.remove(&part);
        }
        Ok(())
    }

    fn enumerate(
        &self,
        parts: &[usize],
        chosen: &mut Vec<BranchId>,
        search: &mut Search<'_>,
    ) -> Result<Option<Vec<BranchId>>, AssignmentError> {
        search.visit()?;
        let Some((&part, remaining)) = parts.split_first() else {
            return Ok(Some(chosen.clone()));
        };
        for id in self.candidates(part) {
            if chosen
                .iter()
                .all(|&other| self.draw(id) != self.draw(other) && self.compatible(id, other))
            {
                chosen.push(id);
                if let Some(result) = self.enumerate(remaining, chosen, search)? {
                    return Ok(Some(result));
                }
                chosen.pop();
            }
        }
        Ok(None)
    }

    /// Enumerate (root set, joint path) alternatives in dynamics groups, before
    /// effect merging. `ShotDem::assignments` instead holds the final grouping.
    /// Single-root entries retain each path's own catalog branch ID, even when
    /// their forms merge at the mixer input. The empty flag set has exactly one
    /// empty assignment.
    ///
    /// # Errors
    /// Invalid probes, no assignment, or exceeded search, assignment or walk caps;
    /// also retains symbolic replay failures and actionable loss-weight underflow
    /// (no retained explanation for a group) as `AssignmentError::Replay`.
    /// Catalog relevance is conservative: accumulated flags must fit the shot,
    /// and a missing probe must already be flagged or reachable from the vanished
    /// path's lost qubits through future noisy pairs with positive spread. This
    /// bound ignores recovery, reload, and own-event blocking. Once covers exist,
    /// joint and catalog range loss can hide connectors: their accumulated flags
    /// must fit the shot and their cone need only meet any shot probe. Pending
    /// seeds need not lie in that cone. At a refinement fixed point, any such
    /// joint underflow in any walk of the pass makes an empty group's error
    /// `Replay`, regardless of group order. Its pruning hint also uses every
    /// group's compatible pruning evidence from that final pass.
    pub fn assignments(
        &self,
        flags: &BTreeSet<ProbeId>,
        limits: ShotLimits,
    ) -> Result<Vec<Vec<Vec<BranchId>>>, AssignmentError> {
        Ok(self
            .selected(flags, limits)?
            .groups
            .into_iter()
            .map(|group| group.into_iter().map(|a| a.branches).collect())
            .collect())
    }

    fn catalog_pruned(&self, flags: &BTreeSet<ProbeId>) -> bool {
        has_pruned_paths(&self.catalog.report.dropped_mass_by_flags, flags)
    }

    // Catalog pruning/range loss can remove the candidates before grouping.
    // `missing` needs catalog coverage or a compatible cover; it is the full
    // shot when a connector could rescue an empty joint group. See
    // RangeLoss::possible_probes for the conservative forward-cone bound.
    fn no_catalog_assignment(
        &self,
        probes: &BTreeSet<ProbeId>,
        missing: &BTreeSet<ProbeId>,
        flags: &BTreeSet<ProbeId>,
        outcome: &str,
        joint_pruned: bool,
    ) -> AssignmentError {
        let pruning_possible = joint_pruned || self.catalog_pruned(flags);
        if self.catalog.underflows.values().any(|losses| {
            losses
                .iter()
                .any(|loss| loss.can_explain(&self.catalog.replay.program, flags, missing))
        }) {
            return joint::underflow_error(
                probes,
                &format!(
                    "{outcome}; a relevant catalog path underflowed{}",
                    pruning_hint(pruning_possible)
                ),
            );
        }
        AssignmentError::NoAssignment {
            probes: probes.clone(),
            pruning_possible,
        }
    }

    fn shot_components(
        &self,
        flags: &BTreeSet<ProbeId>,
    ) -> Result<Vec<Component>, AssignmentError> {
        if flags.iter().any(|p| p.0 >= self.by_probe.len()) {
            return Err(AssignmentError::InvalidProbe {
                probes: flags.clone(),
                probe_count: self.by_probe.len(),
            });
        }
        let parts: Component = flags
            .iter()
            .flat_map(|p| &self.by_probe[p.0])
            .copied()
            .filter(|&part| self.parts[part].flags.is_subset(flags))
            .collect();
        let covered: BTreeSet<_> = parts
            .iter()
            .flat_map(|&p| self.parts[p].flags)
            .copied()
            .collect();
        if covered != *flags {
            // Grouping has not run. A connector that never reaches an uncovered
            // probe cannot supply the missing catalog coverage needed to start.
            return Err(self.no_catalog_assignment(
                flags,
                &flags.difference(&covered).copied().collect(),
                flags,
                "no catalog explanation for a requested probe",
                false,
            ));
        }
        let components = if flags.is_empty() {
            vec![Component::new()]
        } else {
            self.components(&parts)
        };
        Ok(components)
    }

    // Reuse the same cover search after joint dynamics join components.
    fn root_sets(
        &self,
        component: &Component,
        flags: &BTreeSet<ProbeId>,
        limits: ShotLimits,
    ) -> Result<GroupCovers, AssignmentError> {
        let probes = component
            .iter()
            .flat_map(|&p| self.parts[p].flags)
            .copied()
            .collect();
        let mut out = BTreeMap::new();
        let mut search = Search {
            probes: &probes,
            visited: 0,
            max_nodes: limits.max_search_nodes,
            max_assignments: limits.max_assignments,
        };
        self.covers(
            &probes,
            component,
            &mut Component::new(),
            &mut out,
            &mut search,
        )?;
        if out.is_empty() {
            // An outside-only branch cannot repair coverage or globally
            // compatible representatives (enumerate enforces shared draws and
            // seed blocking). A compatible cover always has an irredundant
            // subcover with a private probe per member. Thus adding another
            // component cannot repair any of these failures: restricting its
            // cover back here would already give a valid subcover. A vanished
            // branch must reach this component to replace one of its members.
            return Err(self.no_catalog_assignment(
                &probes,
                &probes,
                flags,
                "no catalog explanation for a requested probe",
                false,
            ));
        }
        Ok((probes, out.into_values().collect()))
    }

    fn alternative(&self, branches: Vec<BranchId>) -> Result<ShotAlternative, LossDemError> {
        let mut weight = 1.0;
        let mut constant = BitSet::new();
        let mut vectors = Vec::new();
        let mut removals = BTreeSet::new();
        for id in &branches {
            let branch = &self.catalog.roots[id.root].branches[id.branch];
            weight *= branch.weight / self.nonflagging[&self.draw(*id)];
            constant ^= &branch.normal_form.constant;
            vectors.extend_from_slice(branch.normal_form.span.basis());
            removals.extend(&branch.false_alarm_removals);
        }
        let span = Span::new(
            self.catalog.num_detectors + self.catalog.num_observables,
            &vectors,
        )?;
        Ok(ShotAlternative {
            branches,
            weight,
            pi: 0.0,
            normal_form: BranchNormalForm {
                constant: reduce(&constant, &span)?,
                span,
            },
            removals,
        })
    }

    /// Construct a normalised DEM for one flag pattern.
    ///
    /// # Errors
    /// Returns assignment errors or invalid affine/background inputs. A group
    /// with no positive explanation after relevant path underflow returns
    /// `AssignmentError::Replay`; vanished catalog or joint paths do not prevent
    /// construction when surviving weights normalize. A nonfinite dynamics-group
    /// weight total also returns `Replay`.
    pub fn build(
        &self,
        flags: &BTreeSet<ProbeId>,
        limits: ShotLimits,
    ) -> Result<ShotDem, ShotBuildError> {
        let mut selected = self.selected(flags, limits)?;
        let (merged, representatives) = self.coarsen(&mut selected, limits)?;
        let groups = &selected.groups;
        let blocked_draw_odds = groups.iter().any(|group| group.len() > 1);
        let removals = groups
            .iter()
            .flatten()
            .flat_map(|a| &a.removals)
            .copied()
            .collect();
        let background = self.catalog.shot_background(&removals)?;
        let mut result = mix_shot_dem(&merged, &background, limits.max_correlated_rank)?;
        result.assignments = selected.groups;
        result
            .approximations
            .extend(self.catalog.report.approximated.values().flatten().copied());
        if !flags.is_empty() {
            result
                .approximations
                .insert(Approximation::LosslessBackground);
        }
        result.hidden_root_mass = selected.hidden_root_mass;
        result.preempted_mass = selected.preempted_mass;
        if result.hidden_root_mass > 0.0 {
            result.approximations.insert(Approximation::HiddenRoots);
        }
        if result.preempted_mass > 0.0 {
            result.approximations.insert(Approximation::PreemptedLoss);
        }
        if result
            .assignments
            .iter()
            .filter(|group| group.len() > 1)
            .count()
            >= 2
        {
            result
                .approximations
                .insert(Approximation::CrossGroupEffects);
            let pis: Vec<_> = result
                .assignments
                .iter()
                .zip(&representatives)
                .map(|(g, &r)| g[r].pi)
                .collect();
            let all: f64 = pis.iter().product();
            let single: f64 = pis
                .iter()
                .enumerate()
                .map(|(i, &pi)| {
                    (1.0 - pi)
                        * pis
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| *j != i)
                            .map(|(_, p)| p)
                            .product::<f64>()
                })
                .sum();
            result.cross_group_unverified_mass = (1.0 - all - single).max(0.0);
        }
        if blocked_draw_odds {
            result.approximations.insert(Approximation::BlockedDrawOdds);
        }
        result
            .approximations
            .insert(Approximation::UnflaggedBackground);
        // Both catalog and joint pruning can hide edges that would join groups.
        // Bound both against the full shot's flags, including omitted paths
        // that reached beyond their original group's probes.
        if selected.pruning_possible || self.catalog_pruned(flags) {
            result.approximations.insert(Approximation::PrunedDynamics);
        }
        result.pruned_mass_upper_bound = selected.pruned_mass
            + self
                .catalog
                .report
                .dropped_mass_by_flags
                .iter()
                .filter(|(key, _)| key.is_subset(flags))
                .map(|(_, mass)| mass)
                .sum::<f64>();
        Ok(result)
    }
}
