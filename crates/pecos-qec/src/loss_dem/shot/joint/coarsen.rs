//! Localise each failed star with one greedy pass, then merge and re-check.
use super::{AssignmentError, Selection, ShotAlternative, ShotDemBuilder, ShotLimits, merge};
use std::collections::BTreeSet;

impl ShotDemBuilder<'_> {
    pub(in crate::loss_dem::shot) fn coarsen(
        &self,
        selected: &mut Selection,
        limits: ShotLimits,
    ) -> Result<(Vec<Vec<ShotAlternative>>, Vec<usize>), AssignmentError> {
        loop {
            let (classes, references) = merge(&selected.groups);
            let mut kept: Vec<_> = (0..selected.groups.len()).collect();
            if self.check_star(selected, &kept, &references)? {
                return Ok((classes, references));
            }
            // One pass, ascending current-group index. A failure is preserved at
            // every removal; a singleton passes, so at least two groups remain.
            for g in 0..selected.groups.len() {
                let trial: Vec<_> = kept.iter().copied().filter(|&i| i != g).collect();
                if !self.check_star(selected, &trial, &references)? {
                    kept = trial;
                }
            }
            #[cfg(test)]
            super::super::MERGE_ROUNDS.with(|n| n.set(n.get() + 1));
            self.merge_subset(selected, &kept, limits)?;
        }
    }

    fn merge_subset(
        &self,
        selected: &mut Selection,
        members: &[usize],
        limits: ShotLimits,
    ) -> Result<(), AssignmentError> {
        let probes: BTreeSet<_> = members
            .iter()
            .flat_map(|&g| &selected.probes[g])
            .copied()
            .collect();
        let size = members.iter().try_fold(1usize, |size, &g| {
            size.checked_mul(selected.groups[g].len())
        });
        let Some(size) = size.filter(|&size| size <= limits.max_assignments) else {
            return Err(AssignmentError::TooManyAssignments {
                probes,
                max: limits.max_assignments,
                group_sizes: members.iter().map(|&g| selected.groups[g].len()).collect(),
            });
        };
        let mut alternatives = Vec::with_capacity(size);
        let mut paths = Vec::with_capacity(size);
        let mut choices = vec![0; members.len()];
        for _ in 0..size {
            // Scaling each member to its posterior preserves class ratios and
            // avoids multiplying extreme raw odds. Nested merges use pi too.
            let mut pi = 1.0;
            let mut branches = Vec::new();
            let mut removals = BTreeSet::new();
            let mut keys = Vec::new();
            for (&g, &i) in members.iter().zip(&choices) {
                let alternative = &selected.groups[g][i];
                pi *= alternative.pi;
                branches.extend_from_slice(&alternative.branches);
                removals.extend(&alternative.removals);
                keys.extend_from_slice(&selected.paths[g][i]);
            }
            let normal_form = self.union_form(keys.clone(), &probes)?;
            alternatives.push(ShotAlternative {
                branches,
                weight: pi,
                pi,
                normal_form,
                removals,
            });
            paths.push(keys);
            // Row-major mixed radix: last member varies fastest.
            for (digit, &g) in choices.iter_mut().zip(members).rev() {
                *digit += 1;
                if *digit < selected.groups[g].len() {
                    break;
                }
                *digit = 0;
            }
        }
        let first = *members
            .first()
            .expect("a failing subset contains at least two groups");
        selected.groups[first] = alternatives;
        selected.paths[first] = paths;
        selected.probes[first] = probes;
        for &g in members.iter().skip(1).rev() {
            selected.groups.remove(g);
            selected.paths.remove(g);
            selected.probes.remove(g);
        }
        Ok(())
    }
}
