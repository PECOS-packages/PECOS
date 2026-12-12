//! Cached joint trajectories and the cross-group star replay.
mod coarsen;
#[cfg(test)]
mod tests;
use super::{
    AssignmentError, BranchId, BranchNormalForm, GroupCovers, LossDemError, ProbeId,
    ShotAlternative, ShotDemBuilder, ShotLimits, Span, connected_components, overlaps,
    pruning_hint, reduce,
};
use crate::loss_dem::RootKey;
use crate::loss_dem::trajectory::{Path, RangeLoss};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PathKey {
    Empty,
    Catalog(BranchId),
    Joint(Vec<RootKey>, usize),
}

#[derive(Debug)]
pub(super) struct CachedWalk {
    paths: Vec<(Path, BranchNormalForm)>,
    dropped_mass_by_flags: BTreeMap<BTreeSet<ProbeId>, f64>,
    underflows: Vec<RangeLoss>,
    lost_actions: OnceLock<Vec<BTreeSet<usize>>>,
}

pub(super) struct Selection {
    pub groups: Vec<Vec<ShotAlternative>>,
    paths: Vec<Vec<Vec<PathKey>>>,
    probes: Vec<BTreeSet<ProbeId>>,
    pub hidden_root_mass: f64,
    pub preempted_mass: f64,
    pub pruned_mass: f64,
    pub pruning_possible: bool,
}

#[derive(Default)]
struct Dynamics {
    flags: BTreeSet<ProbeId>,
    roots: BTreeSet<usize>,
    actions: BTreeSet<usize>,
    blocked: BTreeSet<usize>,
}

impl Dynamics {
    fn coupled(&self, other: &Self) -> bool {
        overlaps(&self.flags, &other.flags)
            || overlaps(&self.actions, &other.actions)
            || overlaps(&self.blocked, &other.roots)
            || overlaps(&other.blocked, &self.roots)
    }

    fn retain(
        &mut self,
        builder: &ShotDemBuilder<'_>,
        path: &Path,
        actions: &BTreeSet<usize>,
        seeds: &[BranchId],
        roots: &BTreeSet<usize>,
    ) {
        self.actions.extend(actions);
        // All non-seed insertions occur at indexed actions while lost.
        // lost_actions excludes the unindexed seed slots, so add just those.
        self.actions.extend(
            seeds
                .iter()
                .map(|id| builder.catalog.roots[id.root].action_index),
        );
        self.blocked
            .extend(roots.difference(&self.roots).copied().filter(|&root| {
                let target = &builder.catalog.roots[root];
                ShotDemBuilder::history_blocks(&path.history, target.action_index, &target.qubits)
            }));
    }
}

struct Pass {
    selected: Selection,
    dynamics: Vec<Dynamics>,
    empty_probes: Option<BTreeSet<ProbeId>>,
    walks: Vec<Arc<CachedWalk>>,
}

impl Pass {
    fn finish(
        self,
        builder: &ShotDemBuilder<'_>,
        flags: &BTreeSet<ProbeId>,
    ) -> Result<Selection, AssignmentError> {
        let Some(probes) = self.empty_probes else {
            return Ok(self.selected);
        };
        // Only a stable pass reports the error, after every group's walks have
        // contributed their shot-compatible pruning and underflow evidence.
        let joint_pruned = self.selected.pruning_possible;
        if self
            .walks
            .iter()
            .flat_map(|walk| &walk.underflows)
            .any(|loss| loss.can_explain(&builder.catalog.replay.program, flags, flags))
        {
            let pruning = pruning_hint(joint_pruned || builder.catalog_pruned(flags));
            Err(underflow_error(
                &probes,
                &format!(
                    "group {probes:?} has no positive alternatives in joint replay; \
                     a shot-compatible joint path in this refinement pass underflowed{pruning}"
                ),
            ))
        } else {
            // Covers exist here. A vanished catalog connector can require a
            // larger joint walk even without reaching this empty group's probes.
            let outcome = "no positive joint path; no catalog explanation for the \
                           missing joint alternatives";
            Err(builder.no_catalog_assignment(&probes, flags, flags, outcome, joint_pruned))
        }
    }
}

fn replay_error(probes: &BTreeSet<ProbeId>, error: &LossDemError) -> AssignmentError {
    AssignmentError::Replay {
        probes: probes.clone(),
        message: error.to_string(),
    }
}

pub(super) fn underflow_error(probes: &BTreeSet<ProbeId>, outcome: &str) -> AssignmentError {
    AssignmentError::Replay {
        probes: probes.clone(),
        message: format!(
            "positive loss weight underflow: {outcome}; use a probability model with \
             representable path weights or a wider-range weight representation"
        ),
    }
}

// Retained weights are positive. Only overflow can invalidate their sum.
fn weight_total(
    alternatives: &[ShotAlternative],
    probes: &BTreeSet<ProbeId>,
) -> Result<f64, AssignmentError> {
    let total: f64 = alternatives.iter().map(|a| a.weight).sum();
    if !total.is_finite() {
        return Err(AssignmentError::Replay {
            probes: probes.clone(),
            message: format!(
                "assignment weight total {total} is nonfinite; reduce the group complexity \
                 or correct the catalog branch weights to avoid overflow"
            ),
        });
    }
    Ok(total)
}

impl ShotDemBuilder<'_> {
    fn joint_walk(
        &self,
        roots: &[RootKey],
        probes: &BTreeSet<ProbeId>,
    ) -> Result<Arc<CachedWalk>, AssignmentError> {
        if let Some(walk) = self.joint_cache.borrow().get(roots) {
            return Ok(Arc::clone(walk));
        }
        let inputs = &self.catalog.replay;
        let seeds = roots
            .iter()
            .map(|key| {
                inputs
                    .program
                    .roots
                    .iter()
                    .find(|seed| seed.key == *key)
                    .ok_or_else(|| AssignmentError::Replay {
                        probes: probes.clone(),
                        message: format!("catalog root {key:?} has no replay seed"),
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let crate::loss_dem::trajectory::WalkResult {
            paths,
            dropped,
            underflows,
            ..
        } = inputs
            .program
            .walk(
                &seeds,
                inputs.min_branch_weight,
                inputs.max_branches,
                inputs.options,
            )
            // The walk's only fallible operation enforces the explored-path cap.
            .map_err(|_| AssignmentError::JointWalkBranchLimit {
                probes: probes.clone(),
                max: inputs.max_branches,
            })?;
        let paths = paths
            .into_iter()
            .filter(|path| path.weight > 0.0)
            .map(|path| {
                let form = inputs
                    .context
                    .normal_form(&inputs.program, &path, inputs.options)
                    .map_err(|e| replay_error(probes, &e))?;
                Ok((path, form))
            })
            .collect::<Result<_, AssignmentError>>()?;
        let walk = Arc::new(CachedWalk {
            paths,
            dropped_mass_by_flags: dropped,
            underflows,
            lost_actions: OnceLock::new(),
        });
        self.joint_cache
            .borrow_mut()
            .insert(roots.to_vec(), Arc::clone(&walk));
        Ok(walk)
    }

    pub(super) fn selected(
        &self,
        flags: &BTreeSet<ProbeId>,
        limits: ShotLimits,
    ) -> Result<Selection, AssignmentError> {
        let mut components = self.shot_components(flags)?;
        // Count distinct required walks across every refinement, including cache
        // hits. select_groups rebuilds diagnostics for each pass; only the final
        // grouping's diagnostics are returned.
        let mut walked = BTreeSet::new();
        let mut covers = BTreeMap::<super::Component, GroupCovers>::new();
        loop {
            // Complete this pass's cover searches before any walks, preserving
            // cover/search errors ahead of replay errors and walk budgets.
            let root_sets = components
                .iter()
                .map(|component| {
                    if let Some(found) = covers.get(component) {
                        return Ok(found.clone());
                    }
                    let found = self.root_sets(component, flags, limits)?;
                    covers.insert(component.clone(), found.clone());
                    Ok(found)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let pass = self.select_groups(root_sets, flags, limits, &mut walked)?;
            if components.len() == 1 {
                return pass.finish(self, flags);
            }
            let mut joined = connected_components(&(0..components.len()).collect(), |a, b| {
                pass.dynamics[a].coupled(&pass.dynamics[b])
            });
            if joined.len() == components.len() {
                return pass.finish(self, flags);
            }
            joined.sort_by_key(|members| members.first().copied());
            // Join each whole connected set, preserving ascending member order.
            // Reuse the same component/cover search: re-walking can expose more
            // flags, blocking histories or shared actions in the next pass.
            components = joined
                .iter()
                .map(|members| {
                    members
                        .iter()
                        .flat_map(|&i| &components[i])
                        .copied()
                        .collect()
                })
                .collect();
        }
    }

    fn select_groups(
        &self,
        root_sets: Vec<GroupCovers>,
        flags: &BTreeSet<ProbeId>,
        limits: ShotLimits,
        walked: &mut BTreeSet<Vec<RootKey>>,
    ) -> Result<Pass, AssignmentError> {
        let mut dynamics: Vec<_> = root_sets
            .iter()
            .filter(|_| root_sets.len() > 1)
            .map(|(probes, covers)| Dynamics {
                flags: probes.clone(),
                roots: covers.iter().flatten().map(|id| id.root).collect(),
                ..Dynamics::default()
            })
            .collect();
        let roots = dynamics
            .iter()
            .flat_map(|group| &group.roots)
            .copied()
            .collect();
        let mut empty_probes = None;
        let mut walks = Vec::new();
        let mut result = Selection {
            groups: Vec::new(),
            paths: Vec::new(),
            probes: Vec::new(),
            hidden_root_mass: 0.0,
            preempted_mass: 0.0,
            pruned_mass: 0.0,
            pruning_possible: false,
        };
        let mut hidden = BTreeSet::new();
        for (group, (probes, covers)) in root_sets.into_iter().enumerate() {
            let mut group_dynamics = dynamics.get_mut(group);
            let mut alternatives = Vec::new();
            let mut joint_pruned = false;
            let mut paths = Vec::new();
            let mut hidden_checked = BTreeSet::new();
            for cover in covers {
                let before = alternatives.len();
                if cover.len() <= 1 {
                    if let Some(id) = cover.first() {
                        // All same-root paths matching this group's flags remain exclusive.
                        for (branch, leaf) in
                            self.catalog.roots[id.root].branches.iter().enumerate()
                        {
                            if leaf.weight > 0.0 && leaf.flags == probes {
                                let id = BranchId {
                                    root: id.root,
                                    branch,
                                };
                                let alternative = self
                                    .alternative(vec![id])
                                    .map_err(|e| replay_error(&probes, &e))?;
                                if let Some(group_dynamics) = &mut group_dynamics {
                                    let path = self.catalog.paths.get(&id).ok_or_else(|| {
                                        AssignmentError::Replay {
                                            probes: probes.clone(),
                                            message: format!(
                                                "catalog branch {id:?} has no replay path"
                                            ),
                                        }
                                    })?;
                                    self.index_lost_actions(id);
                                    let actions = self.lost_actions.borrow();
                                    group_dynamics.retain(
                                        self,
                                        path,
                                        actions.get(&id).expect(
                                            "the selected catalog path has indexed actions",
                                        ),
                                        &[id],
                                        &roots,
                                    );
                                }
                                alternatives.push(alternative);
                                paths.push(vec![PathKey::Catalog(id)]);
                            }
                        }
                    } else {
                        alternatives.push(
                            self.alternative(Vec::new())
                                .map_err(|e| replay_error(&probes, &e))?,
                        );
                        paths.push(vec![PathKey::Empty]);
                    }
                } else {
                    let seeds: Vec<_> = cover
                        .iter()
                        .map(|id| self.catalog.roots[id.root].key.clone())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    if walked.insert(seeds.clone()) && walked.len() > limits.max_joint_walks {
                        return Err(AssignmentError::JointWalkLimit {
                            probes,
                            max: limits.max_joint_walks,
                        });
                    }
                    let walk = self.joint_walk(&seeds, &probes)?;
                    // A pruned path could have connected this group to another
                    // requested probe. Match refinement's full-shot flag scope.
                    let mut pruned_mass = 0.0;
                    for (_, mass) in walk
                        .dropped_mass_by_flags
                        .iter()
                        .filter(|(key, _)| key.is_subset(flags))
                    {
                        // Only later-prior multiplication can turn a recorded
                        // positive pruned mass into zero; the key still counts.
                        joint_pruned = true;
                        pruned_mass += mass;
                    }
                    result.pruned_mass += pruned_mass;
                    let odds: f64 = cover
                        .iter()
                        .map(|&id| 1.0 / self.nonflagging[&self.draw(id)])
                        .product();
                    for (index, (path, form)) in walk.paths.iter().enumerate() {
                        // An otherwise skipped path can connect this group to
                        // another requested probe. Observe it before requiring
                        // exact group flags or enforcing non-preemption.
                        if path.flags.is_subset(flags)
                            && let Some(group_dynamics) = &mut group_dynamics
                        {
                            group_dynamics.flags.extend(&path.flags);
                        }
                        if path.flags != probes {
                            continue;
                        }
                        if seeds
                            .iter()
                            .any(|root| !path.flag_owners.values().any(|owner| owner == root))
                        {
                            result.preempted_mass += path.weight * odds;
                            continue;
                        }
                        alternatives.push(ShotAlternative {
                            branches: cover.clone(),
                            weight: path.weight * odds,
                            pi: 0.0,
                            normal_form: form.clone(),
                            removals: path.removals.clone(),
                        });
                        if let Some(group_dynamics) = &mut group_dynamics {
                            let actions = walk.lost_actions.get_or_init(|| {
                                walk.paths
                                    .iter()
                                    .map(|(path, _)| {
                                        self.catalog.replay.program.lost_actions(&path.history)
                                    })
                                    .collect()
                            });
                            group_dynamics.retain(
                                self,
                                path,
                                actions
                                    .get(index)
                                    .expect("cached actions align with cached joint paths"),
                                &cover,
                                &roots,
                            );
                        }
                        paths.push(vec![PathKey::Joint(seeds.clone(), index)]);
                    }
                    walks.push(walk);
                }
                if alternatives.len() > limits.max_assignments {
                    return Err(AssignmentError::TooManyAssignments {
                        probes,
                        max: limits.max_assignments,
                        group_sizes: Vec::new(),
                    });
                }
                for alternative in &alternatives[before..] {
                    if !hidden_checked.insert(alternative.branches.clone()) {
                        continue;
                    }
                    #[cfg(test)]
                    super::HIDDEN_CHECKS.with(|count| count.set(count.get() + 1));
                    for item in &self.parts {
                        if !item.flags.is_subset(&probes) {
                            continue;
                        }
                        for &id in &item.branches {
                            if alternative.branches.iter().all(|&other| {
                                id.root != other.root
                                    && self.draw(id) != self.draw(other)
                                    && self.compatible(id, other)
                            }) {
                                hidden.insert(id);
                            }
                        }
                    }
                }
            }
            result.pruning_possible |= joint_pruned;
            if alternatives.is_empty() {
                // Cross-group flags can require a merge even with no exact
                // local alternative. At the fixed point, all walks' evidence
                // determines the error kind and hint, regardless of group order.
                empty_probes.get_or_insert_with(|| probes.clone());
            } else {
                let total = weight_total(&alternatives, &probes)?;
                for alternative in &mut alternatives {
                    alternative.pi = alternative.weight / total;
                }
            }
            result.probes.push(probes);
            result.groups.push(alternatives);
            result.paths.push(paths);
        }
        result.hidden_root_mass = hidden
            .into_iter()
            .map(|id| {
                self.catalog.roots[id.root].branches[id.branch].weight
                    / self.nonflagging[&self.draw(id)]
            })
            .fold(0.0, |total, mass| total + mass);
        Ok(Pass {
            selected: result,
            dynamics,
            empty_probes,
            walks,
        })
    }

    fn union_form(
        &self,
        mut keys: Vec<PathKey>,
        probes: &BTreeSet<ProbeId>,
    ) -> Result<BranchNormalForm, AssignmentError> {
        // Different dynamics groups have disjoint insertion actions; sorting
        // preserves Path::union and shares entries across group coarsening.
        keys.sort_unstable();
        if let Some(form) = self.union_cache.borrow().get(&keys) {
            return Ok(form.clone());
        }
        #[cfg(test)]
        super::UNION_MISSES.with(|n| n.set(n.get() + 1));
        let cache = self.joint_cache.borrow();
        let empty = Path::empty(1.0);
        let paths = keys
            .iter()
            .map(|key| match key {
                PathKey::Empty => Ok(&empty),
                PathKey::Catalog(id) => {
                    self.catalog
                        .paths
                        .get(id)
                        .ok_or_else(|| AssignmentError::Replay {
                            probes: probes.clone(),
                            message: format!("catalog branch {id:?} has no replay path"),
                        })
                }
                PathKey::Joint(roots, index) => Ok(&cache
                    .get(roots)
                    .expect("a selected joint path has a cached walk")
                    .paths
                    .get(*index)
                    .expect("a selected joint path index belongs to its cached walk")
                    .0),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let union = Path::union(paths);
        let inputs = &self.catalog.replay;
        let form = inputs
            .context
            .normal_form(&inputs.program, &union, inputs.options)
            .map_err(|e| replay_error(probes, &e))?;
        self.union_cache.borrow_mut().insert(keys, form.clone());
        Ok(form)
    }

    // Only this subset's paths participate: omitted groups are physically absent.
    // Fewer than two groups pass by definition, without replaying anything.
    fn check_star(
        &self,
        selected: &Selection,
        subset: &[usize],
        references: &[usize],
    ) -> Result<bool, AssignmentError> {
        if subset.len() < 2 {
            return Ok(true);
        }
        let probes = subset
            .iter()
            .flat_map(|&g| &selected.probes[g])
            .copied()
            .collect();
        let check = |choices: &[usize]| {
            let keys: Vec<_> = subset
                .iter()
                .flat_map(|&g| selected.paths[g][choices[g]].iter().cloned())
                .collect();
            let joint = self.union_form(keys, &probes)?;
            let mut constant = joint.constant;
            let mut vectors = Vec::new();
            for &g in subset {
                let form = &selected.groups[g][choices[g]].normal_form;
                constant ^= &form.constant;
                vectors.extend_from_slice(form.span.basis());
            }
            let span = Span::new(
                self.catalog.num_detectors + self.catalog.num_observables,
                &vectors,
            )
            .map_err(|e| replay_error(&probes, &e))?;
            Ok(joint.span == span
                && reduce(&constant, &span)
                    .map_err(|e| replay_error(&probes, &e))?
                    .is_empty())
        };
        if !check(references)? {
            return Ok(false);
        }
        for &g in subset {
            for i in 0..selected.groups[g].len() {
                if i == references[g] {
                    continue;
                }
                let mut choices = references.to_vec();
                choices[g] = i;
                if !check(&choices)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

// Only the mixer sees merged classes. Public alternatives and path identities
// stay intact, so the star includes every member of the reference class too.
pub(super) fn merge(groups: &[Vec<ShotAlternative>]) -> (Vec<Vec<ShotAlternative>>, Vec<usize>) {
    let mut merged = Vec::new();
    let mut references = Vec::new();
    for group in groups {
        let mut classes: Vec<ShotAlternative> = Vec::new();
        let mut representatives: Vec<usize> = Vec::new();
        for (index, alternative) in group.iter().enumerate() {
            if let Some(class) = classes.iter().position(|class| {
                class.normal_form.constant == alternative.normal_form.constant
                    && class.normal_form.span == alternative.normal_form.span
                    && class.removals == alternative.removals
            }) {
                classes[class].weight += alternative.weight;
                if alternative.weight > group[representatives[class]].weight {
                    representatives[class] = index;
                    classes[class].branches.clone_from(&alternative.branches);
                }
            } else {
                classes.push(alternative.clone());
                representatives.push(index);
            }
        }
        // Compute class posteriors from their summed weights, with one
        // normalization after regrouping. Summing rounded path quotients can
        // otherwise give a sole class a probability slightly greater than one.
        let total: f64 = classes.iter().map(|class| class.weight).sum();
        for class in &mut classes {
            class.pi = class.weight / total;
        }
        let mut reference = 0;
        for index in 1..classes.len() {
            if classes[index].pi > classes[reference].pi {
                reference = index;
            }
        }
        references.push(representatives[reference]);
        merged.push(classes);
    }
    (merged, references)
}
