//! Cached joint trajectories and the cross-group star replay.
use super::{
    AssignmentError, BranchId, BranchNormalForm, LossDemError, ProbeId, ShotAlternative,
    ShotDemBuilder, ShotLimits, Span, reduce,
};
use crate::loss_dem::RootKey;
use crate::loss_dem::trajectory::{Path, RangeLoss, WalkError};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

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
}

pub(super) struct Selection {
    pub groups: Vec<Vec<ShotAlternative>>,
    paths: Vec<Vec<PathKey>>,
    pub hidden_root_mass: f64,
    pub preempted_mass: f64,
    pub pruned_mass: f64,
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
            "positive loss weight underflow in group {probes:?}: {outcome}; use a probability model with representable path weights or a wider-range weight representation"
        ),
    }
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
            .map_err(|error| match error {
                WalkError::BranchLimit(_) => AssignmentError::JointWalkBranchLimit {
                    probes: probes.clone(),
                    max: inputs.max_branches,
                },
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
        let root_sets = self.root_sets(flags, limits)?;
        let mut result = Selection {
            groups: Vec::new(),
            paths: Vec::new(),
            hidden_root_mass: 0.0,
            preempted_mass: 0.0,
            pruned_mass: 0.0,
        };
        let mut walked = BTreeSet::new();
        let mut hidden = BTreeSet::new();
        for (probes, covers) in root_sets {
            let mut alternatives = Vec::new();
            let mut underflowed = false;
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
                                alternatives.push(alternative);
                                paths.push(PathKey::Catalog(id));
                            }
                        }
                    } else {
                        alternatives.push(
                            self.alternative(Vec::new())
                                .map_err(|e| replay_error(&probes, &e))?,
                        );
                        paths.push(PathKey::Empty);
                    }
                } else {
                    let roots: Vec<_> = cover
                        .iter()
                        .map(|id| self.catalog.roots[id.root].key.clone())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    if walked.insert(roots.clone()) && walked.len() > limits.max_joint_walks {
                        return Err(AssignmentError::JointWalkLimit {
                            probes,
                            max: limits.max_joint_walks,
                        });
                    }
                    let walk = self.joint_walk(&roots, &probes)?;
                    underflowed |= walk.underflows.iter().any(|loss| loss.relevant(&probes));
                    // This walk already belongs to one dynamics group: flags
                    // outside its probes cannot explain a retained alternative.
                    result.pruned_mass += walk
                        .dropped_mass_by_flags
                        .iter()
                        .filter(|(key, _)| key.is_subset(&probes))
                        .fold(0.0, |total, (_, mass)| total + mass);
                    let odds: f64 = cover
                        .iter()
                        .map(|&id| 1.0 / self.nonflagging[&self.draw(id)])
                        .product();
                    for (index, (path, form)) in walk.paths.iter().enumerate() {
                        if path.flags != probes {
                            continue;
                        }
                        if roots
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
                        paths.push(PathKey::Joint(roots.clone(), index));
                    }
                }
                if alternatives.len() > limits.max_assignments {
                    return Err(AssignmentError::TooManyAssignments {
                        probes,
                        max: limits.max_assignments,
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
            if alternatives.is_empty() {
                if underflowed {
                    return Err(underflow_error(&probes, "no positive alternatives"));
                }
                return Err(AssignmentError::NoAssignment { probes });
            }
            let total: f64 = alternatives.iter().map(|a| a.weight).sum();
            // All retained weights are positive and their odds corrections are
            // >=1, so a nonempty sum cannot be nonpositive. Overflow can remain.
            if !total.is_finite() {
                return Err(AssignmentError::Replay {
                    probes,
                    message: format!(
                        "assignment weight total {total} is nonfinite; reduce the group complexity or correct the catalog branch weights to avoid overflow"
                    ),
                });
            }
            for alternative in &mut alternatives {
                alternative.pi = alternative.weight / total;
            }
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
        Ok(result)
    }

    fn union_form(
        &self,
        keys: &[PathKey],
        probes: &BTreeSet<ProbeId>,
    ) -> Result<BranchNormalForm, AssignmentError> {
        if let Some(form) = self.union_cache.borrow().get(keys) {
            return Ok(form.clone());
        }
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
        self.union_cache
            .borrow_mut()
            .insert(keys.to_vec(), form.clone());
        Ok(form)
    }

    pub(super) fn check_star(
        &self,
        flags: &BTreeSet<ProbeId>,
        selected: &Selection,
        references: &[usize],
    ) -> Result<(), AssignmentError> {
        let check = |choices: &[usize]| {
            let keys: Vec<_> = selected
                .paths
                .iter()
                .zip(choices)
                .map(|(g, &i)| g[i].clone())
                .collect();
            let joint = self.union_form(&keys, flags)?;
            let mut constant = joint.constant;
            let mut vectors = Vec::new();
            for (group, &index) in selected.groups.iter().zip(choices) {
                constant ^= &group[index].normal_form.constant;
                vectors.extend_from_slice(group[index].normal_form.span.basis());
            }
            let span = Span::new(
                self.catalog.num_detectors + self.catalog.num_observables,
                &vectors,
            )
            .map_err(|e| replay_error(flags, &e))?;
            if joint.span != span
                || !reduce(&constant, &span)
                    .map_err(|e| replay_error(flags, &e))?
                    .is_empty()
            {
                return Err(AssignmentError::CoupledEffects {
                    probes: flags.clone(),
                });
            }
            Ok(())
        };
        check(references)?;
        for (g, group) in selected.groups.iter().enumerate() {
            for i in 0..group.len() {
                if i == references[g] {
                    continue;
                }
                let mut choices = references.to_vec();
                choices[g] = i;
                check(&choices)?;
            }
        }
        Ok(())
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
