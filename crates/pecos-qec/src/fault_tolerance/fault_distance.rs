// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the
// License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
// either express or implied. See the License for the specific language governing permissions and
// limitations under the License.

//! Fault-distance searches for detector error models.
//!
//! The general-purpose search uses the connected-cluster approach of Dumer, Kovalev and Pryadko
//! ([arXiv:1405.0348](https://arxiv.org/abs/1405.0348),
//! [arXiv:1611.07164](https://arxiv.org/abs/1611.07164)), surveyed in
//! [arXiv:2603.22532](https://arxiv.org/abs/2603.22532): a minimum-weight
//! undetectable observable-flipping set is connected in the graph whose nodes are fault
//! mechanisms and whose edges join mechanisms that share a detector. Growing only connected
//! clusters avoids the blind subset enumeration used by the reference implementation.

use super::dem_builder::{DetectorErrorModel, FaultMechanism};
use pecos_core::BitSet;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Result of a unit-weight mechanism-distance calculation, including one minimum-size witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultDistanceResult {
    /// Minimum number of fault mechanisms in an undetectable logical error.
    pub distance: usize,
    /// Witnessing mechanism indices, sorted ascending.
    ///
    /// For a detector error model these index [`DetectorErrorModel::to_mechanisms`]; for a binary
    /// code-distance problem they are qubit-column indices.
    pub mechanism_indices: Vec<usize>,
}

/// Error returned when a requested fault-distance algorithm does not apply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaultDistanceError {
    /// The graphlike search was given mechanisms that flip more than two detectors.
    HyperedgesPresent {
        /// Number of hyperedge mechanisms in the detector error model.
        count: usize,
    },
}

impl fmt::Display for FaultDistanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HyperedgesPresent { count } => write!(
                f,
                "graphlike fault-distance search requires every mechanism to flip at most 2 detectors; found {count} hyperedge mechanism(s)"
            ),
        }
    }
}

impl std::error::Error for FaultDistanceError {}

/// Projects DEM target lists to XOR effects without changing original mechanism indices.
pub(crate) fn mechanisms_from_dem(dem: &DetectorErrorModel) -> Vec<FaultMechanism> {
    let (mechanisms, _coordinates) = dem.to_mechanisms();
    mechanisms
        .into_iter()
        .map(|(_probability, detectors, observables)| {
            // Fault distance is unit-weight: mechanism probabilities are deliberately ignored.
            // DEM target lists are XOR toggles. Cancel duplicates without merging or dropping
            // mechanisms, preserving the original to_mechanisms witness indices.
            FaultMechanism::from_unsorted_parity(detectors, observables)
        })
        .collect()
}

fn detector_incidence(mechanisms: &[FaultMechanism]) -> BTreeMap<u32, Vec<usize>> {
    let mut incidence: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (mechanism_index, mechanism) in mechanisms.iter().enumerate() {
        for &detector in &mechanism.detectors {
            incidence.entry(detector).or_default().push(mechanism_index);
        }
    }
    incidence
}

/// Removes mechanisms that contain a detector unique among the remaining mechanisms.
///
/// Once such a mechanism is removed, its other detectors may become unique, so the queue runs to
/// a fixpoint. The returned mask uses the original mechanism indices.
fn peel_unique_detector_mechanisms(
    mechanisms: &[FaultMechanism],
    incidence: &BTreeMap<u32, Vec<usize>>,
) -> Vec<bool> {
    let mut active = vec![true; mechanisms.len()];
    let mut remaining_counts: BTreeMap<u32, usize> = incidence
        .iter()
        .map(|(&detector, mechanism_indices)| (detector, mechanism_indices.len()))
        .collect();
    let mut unique_detectors: VecDeque<u32> = remaining_counts
        .iter()
        .filter_map(|(&detector, &count)| (count == 1).then_some(detector))
        .collect();

    while let Some(detector) = unique_detectors.pop_front() {
        if remaining_counts.get(&detector) != Some(&1) {
            continue;
        }
        let Some(mechanism_index) = incidence[&detector]
            .iter()
            .copied()
            .find(|&index| active[index])
        else {
            continue;
        };

        active[mechanism_index] = false;
        for &affected_detector in &mechanisms[mechanism_index].detectors {
            let count = remaining_counts
                .get_mut(&affected_detector)
                .expect("every mechanism detector is present in the incidence map");
            *count -= 1;
            if *count == 1 {
                unique_detectors.push_back(affected_detector);
            }
        }
    }

    active
}

// QEDist hardcodes 16 attempts in even_methods.inc:62.
const EVEN_REPAIR_ATTEMPTS: usize = 16;
// QEDist's profile uses even-repairs=4 (the option accepts 0..8).
const EVEN_REPAIR_CAP: usize = 4;
const EVEN_KERNEL_MAX_DETECTORS: usize = 4096;
// Tuned by measurement: split sparse root sets and amortize state setup across root chunks.
const SPLIT_ROOTS_PER_THREAD: usize = 16;
// Tuned by measurement: retain enough consecutive chunks for work stealing.
const CHUNKS_PER_THREAD: usize = 8;
// Tuned by measurement: the minimum witness sits at low roots, which must all finish.
const SPLIT_FRONT_PER_THREAD: usize = 2;
// Tuned by measurement: >=10x growth per weight lets the next weight repay rayon's 0.1-0.3 ms fixed overhead.
const PARALLEL_AFTER: Duration = Duration::from_micros(200);

#[derive(Clone, Copy)]
struct SearchCancellation<'a> {
    watermark: &'a AtomicUsize,
    key: usize,
}

impl SearchCancellation<'_> {
    fn cancelled(self) -> bool {
        self.key > self.watermark.load(Ordering::Relaxed)
    }
}

// Only a complete node may be undone and reused. Abandoned nodes retain partial exclusions.
enum PreparedNode {
    Complete,
    Children,
    Abandoned,
}

/// Kernel parity, [arXiv:2611.21709](https://arxiv.org/abs/2611.21709): solve
/// `XOR(a[d], d in detectors[m]) = 1` for every mechanism using dense detector indices.
/// A contradictory row proves that the detector kernel contains an odd-weight set.
fn even_kernel(num_detectors: usize, detectors: &[Vec<usize>]) -> bool {
    let mut basis: Vec<Option<(BitSet, bool)>> = vec![None; num_detectors];
    for incident in detectors {
        // An empty row reduces to 0 = 1 below: a detector-free mechanism is an odd kernel set.
        let mut row = BitSet::with_capacity(num_detectors);
        for &detector in incident {
            row.insert(detector);
        }
        let mut rhs = true;
        loop {
            let Some(pivot) = row.iter().next() else {
                if rhs {
                    return false;
                }
                break;
            };
            if let Some((basis_row, basis_rhs)) = &basis[pivot] {
                row ^= basis_row;
                rhs ^= basis_rhs;
            } else {
                basis[pivot] = Some((row, rhs));
                break;
            }
        }
    }
    true
}

// Both caps only omit valid pruning opportunities; completeness does not require all relations.
const NEUTRAL_RELATION_CAP: usize = 1_000_000;
const NEUTRAL_NEIGHBOUR_CAP: usize = 20_000_000;

#[derive(Debug)]
struct NeutralRelations {
    partners: Vec<Vec<usize>>,
    #[cfg(test)]
    members: Vec<Vec<usize>>,
}

impl NeutralRelations {
    fn validated(problem: &ConnectedClusterProblem<'_>, relations: &[Vec<usize>]) -> Self {
        for relation in relations {
            assert!(
                matches!(relation.len(), 2 | 3)
                    && relation.windows(2).all(|pair| pair[0] < pair[1])
                    && relation
                        .iter()
                        .all(|&m| problem.active.get(m) == Some(&true)),
                "invalid neutral relation: {relation:?}"
            );
            // Recompute independently of signature lookup, using the problem's actual tables.
            let mut detectors = BTreeSet::new();
            let mut outputs = BTreeSet::new();
            for &m in relation {
                for (parity, column) in [
                    (&mut detectors, &problem.detectors[m]),
                    (&mut outputs, &problem.outputs[m]),
                ] {
                    for &id in column {
                        if !parity.insert(id) {
                            parity.remove(&id);
                        }
                    }
                }
            }
            assert!(
                detectors.is_empty() && outputs.is_empty(),
                "non-neutral relation: {relation:?}"
            );
        }
        Self {
            partners: neutral_partners(problem.mechanisms.len(), relations),
            #[cfg(test)]
            members: relations.to_vec(),
        }
    }

    fn discover(problem: &ConnectedClusterProblem<'_>) -> Self {
        let keys = neutral_mechanism_keys(problem, neutral_member_key);
        Self::discover_with_keys(problem, &keys)
    }

    #[cfg(test)]
    fn discover_with_key_function(
        problem: &ConnectedClusterProblem<'_>,
        member_key: impl Fn(usize, bool) -> u64,
    ) -> Self {
        let keys = neutral_mechanism_keys(problem, member_key);
        Self::discover_with_keys(problem, &keys)
    }

    fn discover_with_keys(problem: &ConnectedClusterProblem<'_>, keys: &[u64]) -> Self {
        let eligible = |m: usize| {
            problem.active[m] && !(problem.detectors[m].is_empty() && problem.outputs[m].is_empty())
        };
        let mut signatures: Vec<_> = keys
            .iter()
            .enumerate()
            .filter_map(|(m, &key)| eligible(m).then_some((key, m)))
            .collect();
        signatures.sort_unstable();
        let mut relations = Vec::new();
        // Emit pairs by mechanism index, pairing each exact class with its first member.
        for (m, &key) in keys.iter().enumerate() {
            if !eligible(m) {
                continue;
            }
            let first = neutral_key_matches(&signatures, key)
                .iter()
                .take_while(|&&(_, candidate)| candidate < m)
                .find(|&&(_, candidate)| {
                    problem.detectors[candidate] == problem.detectors[m]
                        && problem.outputs[candidate] == problem.outputs[m]
                });
            if let Some(&(_, first)) = first {
                relations.push(vec![first, m]);
                if relations.len() == NEUTRAL_RELATION_CAP {
                    return Self::validated(problem, &relations);
                }
            }
        }
        let mut seen = HashSet::new();
        let mut neighbours = vec![usize::MAX; problem.mechanisms.len()];
        let mut attempts = 0;
        // Emit in index/incidence order, then candidate index order; the index is for lookup only.
        'triples: for c in 0..problem.mechanisms.len() {
            if !problem.active[c] {
                continue;
            }
            for &detector in &problem.detectors[c] {
                for &a in &problem.incidence[detector] {
                    // Budget every incidence visit, including skipped and repeated neighbours.
                    if attempts == NEUTRAL_NEIGHBOUR_CAP {
                        break 'triples;
                    }
                    attempts += 1;
                    if a <= c || !problem.active[a] || neighbours[a] == c {
                        continue;
                    }
                    neighbours[a] = c;
                    for &(_, b) in neutral_key_matches(&signatures, keys[c] ^ keys[a]) {
                        if b == a
                            || b == c
                            || !sorted_xor_equals(
                                &problem.detectors[c],
                                &problem.detectors[a],
                                &problem.detectors[b],
                            )
                            || !sorted_xor_equals(
                                &problem.outputs[c],
                                &problem.outputs[a],
                                &problem.outputs[b],
                            )
                        {
                            continue;
                        }
                        let mut relation = [a, b, c];
                        relation.sort_unstable();
                        if seen.insert(relation) {
                            relations.push(relation.to_vec());
                            if relations.len() == NEUTRAL_RELATION_CAP {
                                break 'triples;
                            }
                        }
                    }
                }
            }
        }
        Self::validated(problem, &relations)
    }
}

// Two selected members violate either a validated pair or a validated triple.
fn neutral_partners(mechanism_count: usize, relations: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut partners = vec![Vec::new(); mechanism_count];
    for relation in relations {
        for &m in relation {
            partners[m].extend(relation.iter().copied().filter(|&p| p != m));
        }
    }
    for partners in &mut partners {
        partners.sort_unstable();
        partners.dedup();
    }
    partners
}

// Dense ids originate from u32 ids: detectors use [0, 2^32), outputs use [2^32, 2^33).
fn neutral_member_key(index: usize, output: bool) -> u64 {
    let input = u64::try_from(index).expect("dense id fits u64") + (u64::from(output) << 32);
    pecos_random::nth_derived_seed(0, input)
}

fn neutral_mechanism_keys(
    problem: &ConnectedClusterProblem<'_>,
    member_key: impl Fn(usize, bool) -> u64,
) -> Vec<u64> {
    let detectors: Vec<_> = (0..problem.incidence.len())
        .map(|d| member_key(d, false))
        .collect();
    let outputs: Vec<_> = (0..problem.output_ids.len())
        .map(|o| member_key(o, true))
        .collect();
    problem
        .detectors
        .iter()
        .zip(&problem.outputs)
        .map(|(ds, os)| {
            ds.iter()
                .map(|&d| detectors[d])
                .chain(os.iter().map(|&o| outputs[o]))
                .fold(0, |key, member| key ^ member)
        })
        .collect()
}

fn neutral_key_matches(signatures: &[(u64, usize)], key: u64) -> &[(u64, usize)] {
    let start = signatures.partition_point(|&(candidate, _)| candidate < key);
    let end = start + signatures[start..].partition_point(|&(candidate, _)| candidate == key);
    &signatures[start..end]
}

// Compare against a streaming merge-XOR; key collisions must never reach validation.
fn sorted_xor_equals(left: &[usize], right: &[usize], expected: &[usize]) -> bool {
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        let value = match left[i].cmp(&right[j]) {
            std::cmp::Ordering::Less => {
                let value = left[i];
                i += 1;
                value
            }
            std::cmp::Ordering::Greater => {
                let value = right[j];
                j += 1;
                value
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
                continue;
            }
        };
        if expected.get(k) != Some(&value) {
            return false;
        }
        k += 1;
    }
    let tail = if i == left.len() {
        &right[j..]
    } else {
        &left[i..]
    };
    expected[k..] == *tail
}

#[cfg(test)]
#[derive(Default, Debug)]
struct SearchStats {
    degree: usize,
    zero_available: usize,
    packing: usize,
    weighted: usize,
    proposed: usize,
    even: usize,
    even_children: usize,
    neutral: usize,
    nodes: usize,
}

struct ConnectedClusterSearch<'a> {
    problem: &'a ConnectedClusterProblem<'a>,
    logical_target: LogicalTarget,
    target_weight: usize,
    stop_at_first: bool,
    best: Option<Vec<usize>>,
    prefix_bound: usize,
    cancellation: Option<SearchCancellation<'a>>,
    cluster: Vec<usize>,
    relations: Option<&'a NeutralRelations>,
    selected: Vec<bool>,
    // Sparse parities: indexed detectors toggle in O(1); short output lists stay sorted.
    unsatisfied: Vec<usize>,
    // Each detector's index in `unsatisfied`, or usize::MAX when it is satisfied.
    unsatisfied_position: Vec<usize>,
    outputs: Vec<usize>,
    available: Vec<bool>,
    available_counts: Vec<usize>,
    // Node preparation scratch is shared; only the frozen child decisions survive recursion.
    ordered_detectors: Vec<usize>,
    packing_marks: Vec<u32>,
    packing_stamp: u32,
    loads: Vec<usize>,
    loads_touched: Vec<usize>,
    load_changes: Vec<(usize, usize)>,
    overloaded: Vec<usize>,
    children: Vec<Vec<(usize, bool)>>,
    #[cfg(test)]
    visited: Option<BTreeSet<Vec<usize>>>,
    #[cfg(test)]
    branches: Option<Vec<(Vec<usize>, usize)>>,
    #[cfg(test)]
    stats: SearchStats,
    #[cfg(test)]
    even_repairs: bool,
    #[cfg(test)]
    even_attempts: Option<Vec<(usize, Vec<usize>)>>,
}

impl<'a> ConnectedClusterSearch<'a> {
    fn new(
        problem: &'a ConnectedClusterProblem<'a>,
        target_weight: usize,
        logical_target: LogicalTarget,
    ) -> Self {
        let detector_count = problem.incidence.len();
        let mechanism_count = problem.mechanisms.len();
        let max_candidates = problem.incidence.iter().map(Vec::len).max().unwrap_or(0);
        let max_unsatisfied = detector_count.min(target_weight.saturating_mul(problem.max_degree));
        let relations = (target_weight >= 3).then(|| problem.neutral_relations());
        #[cfg(test)]
        let relations = relations.filter(|_| problem.neutral_pruning);
        Self {
            problem,
            logical_target,
            target_weight,
            stop_at_first: false,
            best: None,
            prefix_bound: 0,
            cancellation: None,
            cluster: Vec::with_capacity(target_weight),
            relations,
            selected: vec![false; mechanism_count],
            unsatisfied: Vec::with_capacity(max_unsatisfied),
            unsatisfied_position: vec![usize::MAX; detector_count],
            outputs: Vec::with_capacity(problem.output_ids.len()),
            available: problem.active.clone(),
            available_counts: problem
                .incidence
                .iter()
                .map(|indices| indices.iter().filter(|&&m| problem.active[m]).count())
                .collect(),
            ordered_detectors: Vec::with_capacity(max_unsatisfied),
            packing_marks: vec![0; mechanism_count],
            packing_stamp: 0,
            loads: vec![0; mechanism_count],
            loads_touched: Vec::with_capacity(mechanism_count),
            load_changes: Vec::new(),
            overloaded: Vec::new(),
            // Size every frame once; preparing a node never reallocates its candidate list.
            children: (1..target_weight)
                .map(|_| Vec::with_capacity(max_candidates))
                .collect(),
            #[cfg(test)]
            visited: None,
            #[cfg(test)]
            branches: None,
            #[cfg(test)]
            stats: SearchStats::default(),
            #[cfg(test)]
            even_repairs: true,
            #[cfg(test)]
            even_attempts: None,
        }
    }

    #[cfg(test)]
    fn run(&mut self, seeds: Option<&[usize]>) -> Option<Vec<usize>> {
        for seed in 0..self.problem.mechanisms.len() {
            if !self.problem.active[seed] {
                continue;
            }
            // Disable every passed active index, including non-seeds, so every extension is
            // larger than this root. Inactive roots stay skipped: peeled columns are zero on
            // ker(H), a symmetry-invariant set, so a peeled orbit minimum has no witness orbit.
            self.set_available(seed, false);
            if seeds.is_some_and(|seeds| seeds.binary_search(&seed).is_err()) {
                continue;
            }
            self.cluster.push(seed);
            self.toggle(seed);
            self.extend();
            if self.stop_at_first && self.best.is_some() {
                return self.best.take();
            }
            self.toggle(seed);
            self.cluster.pop();

            // Exhaust the first successful seed: later seeds cannot improve its sorted witness.
            if self.best.is_some() {
                break;
            }
        }
        self.best.take()
    }

    fn set_available(&mut self, mechanism: usize, available: bool) {
        debug_assert_ne!(self.available[mechanism], available);
        self.available[mechanism] = available;
        for &detector in &self.problem.detectors[mechanism] {
            if available {
                self.available_counts[detector] += 1;
            } else {
                self.available_counts[detector] -= 1;
            }
        }
    }

    fn toggle(&mut self, mechanism: usize) {
        self.selected[mechanism] = !self.selected[mechanism];
        for &detector in &self.problem.detectors[mechanism] {
            Self::toggle_indexed(
                &mut self.unsatisfied,
                &mut self.unsatisfied_position,
                detector,
            );
        }
        for &output in &self.problem.outputs[mechanism] {
            Self::toggle_sorted(&mut self.outputs, output);
        }
    }

    fn toggle_indexed(list: &mut Vec<usize>, positions: &mut [usize], id: usize) {
        let position = positions[id];
        if position == usize::MAX {
            positions[id] = list.len();
            list.push(id);
        } else {
            list.swap_remove(position);
            if position < list.len() {
                positions[list[position]] = position;
            }
            positions[id] = usize::MAX;
        }
    }

    #[cfg(any(test, kani))]
    fn set_unsatisfied(&mut self, detectors: &[usize]) {
        self.unsatisfied.clear();
        self.unsatisfied_position.fill(usize::MAX);
        for &detector in detectors {
            Self::toggle_indexed(
                &mut self.unsatisfied,
                &mut self.unsatisfied_position,
                detector,
            );
        }
    }

    // Sorting the short output parity list preserves its exact order through backtracking.
    fn toggle_sorted(parity: &mut Vec<usize>, id: usize) {
        match parity.binary_search(&id) {
            Ok(position) => {
                parity.remove(position);
            }
            Err(position) => parity.insert(position, id),
        }
    }

    /// Degree bound (a), [arXiv:2611.21709](https://arxiv.org/abs/2611.21709):
    /// b additions touch at most b * maxdeg detectors, so |U| > b * maxdeg is impossible.
    fn degree_impossible(&self, budget: usize) -> bool {
        self.unsatisfied.len() > budget.saturating_mul(self.problem.max_degree)
    }

    /// Choose the least available degree, ties by detector id; a zero degree cannot be closed.
    /// See [arXiv:2611.21709](https://arxiv.org/abs/2611.21709).
    fn branch_detector(&mut self) -> Option<usize> {
        self.ordered_detectors.clear();
        let mut best = None;
        for &detector in &self.unsatisfied {
            let degree = self.available_counts[detector];
            if degree == 0 {
                #[cfg(test)]
                {
                    self.stats.zero_available += 1;
                }
                return None;
            }
            if best.is_none_or(|previous| {
                (degree, detector) < (self.available_counts[previous], previous)
            }) {
                best = Some(detector);
            }
            self.ordered_detectors.push(detector);
        }
        best
    }

    /// Packing bound (b), [arXiv:2611.21709](https://arxiv.org/abs/2611.21709):
    /// pairwise disjoint available neighborhoods require distinct additions, so packing <= b.
    fn packing_impossible(&mut self, budget: usize) -> bool {
        // Advance on every call, including when the state was retained or returned to the pool.
        if self.packing_stamp == u32::MAX {
            self.packing_marks.fill(0);
            self.packing_stamp = 1;
        } else {
            self.packing_stamp += 1;
        }
        let mut count = 0;
        for &detector in &self.ordered_detectors {
            let incident = &self.problem.incidence[detector];
            if incident
                .iter()
                .any(|&m| self.available[m] && self.packing_marks[m] == self.packing_stamp)
            {
                continue;
            }
            count += 1;
            if count > budget {
                break;
            }
            for &m in incident {
                if self.available[m] {
                    self.packing_marks[m] = self.packing_stamp;
                }
            }
        }
        count > budget
    }

    /// Weighted bound (c), D = 2, [arXiv:2611.21709](https://arxiv.org/abs/2611.21709):
    /// every completion C hits each u in U, so `sum(w_u) <= sum(load(m), m in C) <= 2b`.
    /// Nonnegative weights are implicit in the load increments. Zero available degrees have
    /// already been rejected. Two passes reach the fixpoint: loads only grow and `w_u <= 2`.
    fn weighted_total(&mut self) -> usize {
        debug_assert_eq!(self.loads_touched, [] as [usize; 0]);
        let mut total = 0;
        for _ in 0..2 {
            let mut changed = false;
            for &detector in &self.ordered_detectors {
                let incident = &self.problem.incidence[detector];
                if incident
                    .iter()
                    .any(|&m| self.available[m] && self.loads[m] >= 2)
                {
                    continue;
                }
                changed = true;
                total += 1;
                for &m in incident {
                    if self.available[m] {
                        if self.loads[m] == 0 {
                            self.loads_touched.push(m);
                        }
                        self.loads[m] += 1;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        total
    }

    /// Satisfied-check terms, [arXiv:2611.21709](https://arxiv.org/abs/2611.21709):
    /// add an unsatisfied term, repairing overloaded v with `sum(x[u], u != v) - x[v] >= 0`
    /// at a satisfied check. Failed attempts roll back; successful terms keep loads <= 2.
    fn even_repair_total(&mut self, budget: usize, mut total: usize) -> usize {
        #[cfg(test)]
        if !self.even_repairs {
            return total;
        }
        let count = self.ordered_detectors.len();
        for (attempts, &detector) in self.ordered_detectors.iter().enumerate() {
            if attempts == EVEN_REPAIR_ATTEMPTS
                || total + (EVEN_REPAIR_ATTEMPTS - attempts).min(count - attempts)
                    <= budget.saturating_mul(2)
            {
                break;
            }
            self.load_changes.clear();
            self.overloaded.clear();
            // Incidence rows are duplicate-free: each tentative increment is exactly one.
            // Collect overloads before writing so over-cap attempts need no rollback.
            for &m in &self.problem.incidence[detector] {
                if self.available[m] && self.loads[m] >= 2 {
                    self.overloaded.push(m);
                    if self.overloaded.len() > EVEN_REPAIR_CAP {
                        break;
                    }
                }
            }
            let mut success = self.overloaded.len() <= EVEN_REPAIR_CAP;
            if success {
                for &m in &self.problem.incidence[detector] {
                    if self.available[m] {
                        self.load_changes.push((m, self.loads[m]));
                        if self.loads[m] == 0 {
                            self.loads_touched.push(m);
                        }
                        self.loads[m] += 1;
                    }
                }
            }
            for &v in &self.overloaded {
                if !success {
                    break;
                }
                let repair = self.problem.detectors[v].iter().copied().find(|&e| {
                    self.unsatisfied_position[e] == usize::MAX
                        && self.problem.incidence[e]
                            .iter()
                            .all(|&u| u == v || !self.available[u] || self.loads[u] < 2)
                });
                let Some(repair) = repair else {
                    success = false;
                    break;
                };
                for &u in &self.problem.incidence[repair] {
                    if self.available[u] {
                        self.load_changes.push((u, self.loads[u]));
                        if u == v {
                            self.loads[u] -= 1;
                        } else {
                            if self.loads[u] == 0 {
                                self.loads_touched.push(u);
                            }
                            self.loads[u] += 1;
                        }
                    }
                }
            }
            if success {
                total += 1;
            } else {
                for &(m, previous) in self.load_changes.iter().rev() {
                    self.loads[m] = previous;
                }
            }
            #[cfg(test)]
            if let Some(attempts) = &mut self.even_attempts {
                attempts.push((total, self.loads.clone()));
            }
            if total > budget.saturating_mul(2) {
                break;
            }
        }
        total
    }

    fn clear_loads(&mut self) {
        // Record every zero-to-positive load, including repairs. Rollback can leave duplicate
        // entries; clearing is idempotent and keeps sibling scratch independent.
        for m in self.loads_touched.drain(..) {
            self.loads[m] = 0;
        }
    }

    /// Proposed-addition bound (d), [arXiv:2611.21709](https://arxiv.org/abs/2611.21709):
    /// fixing m in C requires `sum(w_u) - load(m) <= 2(b - 1)`. Freeze every flag before
    /// recursion overwrites the loads. Skipped children still become sibling-excluded.
    fn prepare_children(&mut self, detector: usize, budget: usize) -> bool {
        #[cfg(test)]
        let mut weighted_only = None;
        let total = if self.unsatisfied.len() > budget {
            self.ordered_detectors
                .sort_unstable_by_key(|&d| (self.available_counts[d], d));
            if self.packing_impossible(budget) {
                #[cfg(test)]
                {
                    self.stats.packing += 1;
                }
                return false;
            }
            let total = self.weighted_total();
            if total > budget.saturating_mul(2) {
                self.clear_loads();
                #[cfg(test)]
                {
                    self.stats.weighted += 1;
                }
                return false;
            }
            #[cfg(test)]
            {
                weighted_only = Some((total, self.loads.clone()));
            }
            let total = self.even_repair_total(budget, total);
            if total > budget.saturating_mul(2) {
                self.clear_loads();
                #[cfg(test)]
                {
                    self.stats.even += 1;
                }
                return false;
            }
            Some(total)
        } else {
            None
        };
        let children = &mut self.children[self.cluster.len() - 1];
        children.clear();
        for &m in &self.problem.incidence[detector] {
            if self.available[m] {
                let impossible = total.is_some_and(|total| {
                    debug_assert!(self.loads[m] <= total);
                    total - self.loads[m] > (budget - 1).saturating_mul(2)
                });
                #[cfg(test)]
                if impossible
                    && weighted_only.as_ref().is_some_and(|(total, loads)| {
                        total - loads[m] <= (budget - 1).saturating_mul(2)
                    })
                {
                    self.stats.even_children += 1;
                }
                children.push((m, impossible));
            }
        }
        // All child flags are frozen before clearing the certificate or entering a child.
        self.clear_loads();
        true
    }

    /// Move only the changed active prefix; inactive mechanisms were never available.
    fn move_prefix(&mut self, bound: usize) {
        for index in self.prefix_bound..bound {
            if self.problem.active[index] {
                self.set_available(index, false);
            }
        }
        for index in (bound..self.prefix_bound).rev() {
            if self.problem.active[index] {
                self.set_available(index, true);
            }
        }
        self.prefix_bound = bound;
    }

    /// Prepare a node once, including the cancellation check and all pruning/witness logic.
    fn prepare_node(&mut self) -> PreparedNode {
        if self.cancellation.is_some_and(SearchCancellation::cancelled) {
            return PreparedNode::Abandoned;
        }
        #[cfg(test)]
        {
            self.stats.nodes += 1;
        }
        #[cfg(test)]
        if let Some(visited) = &mut self.visited {
            let mut key = self.cluster.clone();
            key.sort_unstable();
            assert!(visited.insert(key.clone()), "duplicate cluster: {key:?}");
        }
        // Neutral overlap: QEDist native_circuit/README.txt rule 4; arXiv:2611.21709.
        // The parent passed this check, or is empty/a singleton at a root/split child.
        // Only a partner of the newest member can introduce a violation.
        let neutral = self.relations.is_some_and(|relations| {
            let newest = *self
                .cluster
                .last()
                .expect("a prepared node has a nonempty cluster");
            let violated = relations.partners[newest].iter().any(|&p| self.selected[p]);
            #[cfg(test)]
            assert_eq!(
                violated,
                relations.members.iter().any(|relation| {
                    relation.iter().filter(|&&m| self.selected[m]).count() >= 2
                }),
                "neutral partner check for cluster {:?}",
                self.cluster
            );
            violated
        });
        if neutral {
            #[cfg(test)]
            {
                self.stats.neutral += 1;
            }
            return PreparedNode::Complete;
        }
        if self.unsatisfied.is_empty() {
            if self.cluster.len() == self.target_weight {
                self.consider_witness();
                if self.stop_at_first && self.best.is_some() {
                    return PreparedNode::Abandoned;
                }
            }
            // A detector-free proper prefix is a closed component. Either it flips the target,
            // or removing it leaves a lighter target-flipping witness: support irreducibility
            // in DKP (arXiv:1405.0348, arXiv:1611.07164; also arXiv:1412.6172), surveyed in
            // arXiv:2603.22532.
            return PreparedNode::Complete;
        }
        let budget = self.target_weight - self.cluster.len();
        if budget == 0 {
            return PreparedNode::Complete;
        }
        if self.degree_impossible(budget) {
            #[cfg(test)]
            {
                self.stats.degree += 1;
            }
            return PreparedNode::Complete;
        }
        let Some(detector) = self.branch_detector() else {
            return PreparedNode::Complete;
        };
        #[cfg(test)]
        if let Some(branches) = &mut self.branches {
            branches.push((self.cluster.clone(), detector));
        }
        if !self.prepare_children(detector, budget) {
            return PreparedNode::Complete;
        }

        PreparedNode::Children
    }

    /// Inherited sibling exclusion: Appendix A of
    /// [arXiv:2610.06820](https://arxiv.org/abs/2610.06820), refined in
    /// [arXiv:2611.21709](https://arxiv.org/abs/2611.21709).
    /// Each connected set has at most one construction branch (some are pruned or unreachable).
    /// Returns false when the state was abandoned and must not be reused.
    fn extend(&mut self) -> bool {
        match self.prepare_node() {
            PreparedNode::Complete => true,
            PreparedNode::Children => self.extend_children(),
            PreparedNode::Abandoned => false,
        }
    }

    // The caller disables this candidate and all earlier siblings before entering this step.
    fn extend_child(&mut self, candidate: usize, impossible: bool) -> bool {
        if impossible {
            #[cfg(test)]
            {
                self.stats.proposed += 1;
            }
            return true;
        }
        self.cluster.push(candidate);
        self.toggle(candidate);
        if !self.extend() {
            return false;
        }
        self.toggle(candidate);
        self.cluster.pop();
        true
    }

    fn extend_children(&mut self) -> bool {
        // Let z be a minimum witness with smallest index seed and nonempty S subset z the
        // current cluster. Every proper nonempty subset of z has nonzero syndrome: a target-
        // flipping subset is lighter, and removing a non-flipping subset gives a lighter z.
        // Any unsatisfied detector therefore touches an odd, nonzero number of z \ S.
        // All of z \ S remains available on its branch: earlier sibling candidates precede
        // the first member of z \ S at that detector, hence are outside z. Thus each minimum
        // witness is reached exactly once, regardless of which unsatisfied detector is chosen.
        let depth = self.cluster.len() - 1;
        for index in 0..self.children[depth].len() {
            let (candidate, impossible) = self.children[depth][index];
            self.set_available(candidate, false);
            if !self.extend_child(candidate, impossible) {
                return false;
            }
            // Retain the candidate's exclusion for all later siblings, explored or skipped.
        }
        // Undo exactly in reverse order, including proposed additions that were skipped.
        for index in (0..self.children[depth].len()).rev() {
            self.set_available(self.children[depth][index].0, true);
        }
        true
    }

    fn consider_witness(&mut self) {
        if !self
            .outputs
            .iter()
            .any(|&output| self.logical_target.matches(self.problem.output_ids[output]))
        {
            return;
        }
        let cancellation = self.cancellation;
        #[cfg(test)]
        let cancellation = cancellation.filter(|_| !self.problem.suppress_witness_publication);
        if let Some(cancellation) = cancellation {
            cancellation
                .watermark
                .fetch_min(cancellation.key, Ordering::Relaxed);
        }
        let mut candidate = self.cluster.clone();
        candidate.sort_unstable();
        if self
            .best
            .as_ref()
            .is_none_or(|current| candidate < *current)
        {
            self.best = Some(candidate);
        }
    }
}

#[derive(Clone, Copy)]
enum LogicalTarget {
    AnyBelow(u32),
    Observable(u32),
}

impl LogicalTarget {
    fn matches(self, output: u32) -> bool {
        match self {
            Self::AnyBelow(limit) => output < limit,
            Self::Observable(observable) => output == observable,
        }
    }
}

/// States are checked out only while executing sequential search work, never across a nested
/// parallel iterator. Returning a state requires ownership and a completed undo path.
struct SearchPool<'a> {
    problem: &'a ConnectedClusterProblem<'a>,
    weight: usize,
    logical_target: LogicalTarget,
    stop_at_first: bool,
    watermark: &'a AtomicUsize,
    states: Mutex<Vec<ConnectedClusterSearch<'a>>>,
    #[cfg(test)]
    nodes: AtomicUsize,
}

impl<'a> SearchPool<'a> {
    fn checkout(&self, root: usize, key: usize) -> ConnectedClusterSearch<'a> {
        let mut states = self.states.lock().expect("search pool lock");
        let nearest = states
            .iter()
            .enumerate()
            .min_by_key(|(_, state)| state.prefix_bound.abs_diff(root + 1))
            .map(|(index, _)| index);
        let state = nearest.map(|index| states.swap_remove(index));
        drop(states);
        let mut state = state.unwrap_or_else(|| {
            ConnectedClusterSearch::new(self.problem, self.weight, self.logical_target)
        });
        state.stop_at_first = self.stop_at_first;
        self.start_root(&mut state, root, key);
        state
    }

    fn start_root(&self, state: &mut ConnectedClusterSearch<'a>, root: usize, key: usize) {
        debug_assert!(!state.selected[root]);
        debug_assert_eq!(state.cluster, [] as [usize; 0]);
        state.move_prefix(root + 1);
        state.cancellation = Some(SearchCancellation {
            watermark: self.watermark,
            key,
        });
        state.cluster.push(root);
        state.toggle(root);
    }

    fn put(&self, state: ConnectedClusterSearch<'a>) {
        debug_assert_eq!(state.cluster, [] as [usize; 0]);
        debug_assert!(state.best.is_none());
        self.states.lock().expect("search pool lock").push(state);
    }

    // Consume the state: only the clean path can hand ownership back to the caller/pool.
    fn finish(
        &self,
        mut state: ConnectedClusterSearch<'a>,
        clean: bool,
    ) -> (Option<Vec<usize>>, Option<ConnectedClusterSearch<'a>>) {
        #[cfg(test)]
        self.nodes
            .fetch_add(std::mem::take(&mut state.stats.nodes), Ordering::Relaxed);
        let best = state.best.take();
        if clean {
            debug_assert!(!self.stop_at_first || best.is_none());
            let root = state.cluster.pop().expect("root is still present");
            state.toggle(root);
            // Every reused state (pooled or retained) must have undone all selections.
            debug_assert!(state.selected.iter().all(|&selected| !selected));
            (best, Some(state))
        } else {
            (best, None)
        }
    }

    fn cancelled(&self, key: usize) -> bool {
        key > self.watermark.load(Ordering::Relaxed)
    }

    fn child_unit(
        &self,
        root: usize,
        root_key: usize,
        children: &[(usize, bool)],
        index: usize,
    ) -> Option<Vec<usize>> {
        let key = if self.stop_at_first {
            root_key.saturating_add(index)
        } else {
            root_key
        };
        if self.cancelled(key) {
            return None;
        }
        let mut state = self.checkout(root, key);
        for &(candidate, _) in &children[..=index] {
            state.set_available(candidate, false);
        }
        let (candidate, impossible) = children[index];
        let clean = state.extend_child(candidate, impossible);
        if clean {
            for &(candidate, _) in children[..=index].iter().rev() {
                state.set_available(candidate, true);
            }
        }
        let (best, state) = self.finish(state, clean);
        if let Some(state) = state {
            self.put(state);
        }
        best
    }

    fn root_chunk(&self, roots: &[(usize, usize)], split: bool) -> Option<Vec<usize>> {
        let mut retained = None;
        let mut best = None;
        for &(root, key) in roots {
            if self.cancelled(key) {
                break;
            }
            let mut state = if let Some(mut state) = retained.take() {
                self.start_root(&mut state, root, key);
                state
            } else {
                self.checkout(root, key)
            };
            let clean = if split {
                match state.prepare_node() {
                    PreparedNode::Complete => true,
                    PreparedNode::Abandoned => false,
                    PreparedNode::Children if state.children[0].len() > 1 => {
                        let children = state.children[0].clone();
                        let (_, state) = self.finish(state, true);
                        self.put(state.expect("prepared root is clean"));
                        let units = (0..children.len()).into_par_iter();
                        best = if self.stop_at_first {
                            units.find_map_first(|index| {
                                self.child_unit(root, key, &children, index)
                            })
                        } else {
                            units
                                .filter_map(|index| self.child_unit(root, key, &children, index))
                                .min()
                        };
                        if best.is_some() {
                            break;
                        }
                        continue;
                    }
                    PreparedNode::Children => state.extend_children(),
                }
            } else {
                state.extend()
            };
            (best, retained) = self.finish(state, clean);
            if best.is_some() || retained.is_none() {
                break;
            }
        }
        if let Some(state) = retained {
            self.put(state);
        }
        best
    }
}

struct ConnectedClusterProblem<'a> {
    mechanisms: &'a [FaultMechanism],
    incidence: Vec<Vec<usize>>,
    detectors: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    output_ids: Vec<u32>,
    active: Vec<bool>,
    max_degree: usize,
    even_kernel: OnceLock<bool>,
    relations: OnceLock<NeutralRelations>,
    #[cfg(test)]
    searched_weights: Mutex<Vec<usize>>,
    #[cfg(test)]
    parallel_nodes: AtomicUsize,
    #[cfg(test)]
    split_roots: Option<bool>,
    #[cfg(test)]
    split_front: Option<usize>,
    // Ordered dispatch: first root, cancellation key, chunk length, split flag.
    #[cfg(test)]
    parallel_units: Mutex<Vec<(usize, usize, usize, bool)>>,
    #[cfg(test)]
    suppress_witness_publication: bool,
    #[cfg(test)]
    neutral_pruning: bool,
    #[cfg(test)]
    parallel_after: Option<Duration>,
    #[cfg(test)]
    searched_dispatches: Mutex<Vec<(usize, bool)>>,
}

impl<'a> ConnectedClusterProblem<'a> {
    fn new(mechanisms: &'a [FaultMechanism]) -> Self {
        debug_assert!(
            mechanisms.iter().all(|mechanism| {
                mechanism.detectors.windows(2).all(|pair| pair[0] < pair[1])
                    && mechanism
                        .dem_outputs
                        .windows(2)
                        .all(|pair| pair[0] < pair[1])
            }),
            "connected-cluster mechanisms must have strictly increasing, duplicate-free detector and output ids; normalise with from_unsorted_parity"
        );
        let incidence = detector_incidence(mechanisms);
        let active = peel_unique_detector_mechanisms(mechanisms, &incidence);
        // Ordered maps preserve the detector-id tie break when remapping to dense indices.
        let detector_indices: BTreeMap<_, _> =
            incidence.keys().enumerate().map(|(i, &d)| (d, i)).collect();
        let output_ids: Vec<_> = mechanisms
            .iter()
            .flat_map(|m| m.dem_outputs.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let output_indices: BTreeMap<_, _> = output_ids
            .iter()
            .enumerate()
            .map(|(i, &o)| (o, i))
            .collect();
        let max_degree = mechanisms
            .iter()
            .zip(&active)
            .filter(|(_, active)| **active)
            .map(|(m, _)| m.detectors.len())
            .max()
            .unwrap_or(0);
        Self {
            mechanisms,
            incidence: incidence.into_values().collect(),
            detectors: mechanisms
                .iter()
                .map(|m| m.detectors.iter().map(|d| detector_indices[d]).collect())
                .collect(),
            outputs: mechanisms
                .iter()
                .map(|m| m.dem_outputs.iter().map(|o| output_indices[o]).collect())
                .collect(),
            output_ids,
            active,
            max_degree,
            even_kernel: OnceLock::new(),
            relations: OnceLock::new(),
            #[cfg(test)]
            searched_weights: Mutex::new(Vec::new()),
            #[cfg(test)]
            parallel_nodes: AtomicUsize::new(0),
            #[cfg(test)]
            split_roots: None,
            #[cfg(test)]
            split_front: None,
            #[cfg(test)]
            parallel_units: Mutex::new(Vec::new()),
            #[cfg(test)]
            suppress_witness_publication: false,
            #[cfg(test)]
            neutral_pruning: true,
            #[cfg(test)]
            parallel_after: None,
            #[cfg(test)]
            searched_dispatches: Mutex::new(Vec::new()),
        }
    }

    fn neutral_relations(&self) -> &NeutralRelations {
        self.relations
            .get_or_init(|| NeutralRelations::discover(self))
    }

    #[cfg(test)]
    fn supply_neutral_relations(&self, relations: &[Vec<usize>]) {
        self.relations
            .set(NeutralRelations::validated(self, relations))
            .expect("neutral relations have not been built yet");
    }

    /// Execute exact-weight work in root order, preserving either exhaustive minima or DFS
    /// first witnesses at weights <= the distance. Above it, a heavier witness may be pruned
    /// (returning None). Weight skipping remains the responsibility of the caller.
    fn search_weight(
        &self,
        weight: usize,
        logical_target: LogicalTarget,
        seeds: Option<&[usize]>,
        stop_at_first: bool,
        parallel: bool,
    ) -> Option<Vec<usize>> {
        #[cfg(test)]
        self.searched_dispatches
            .lock()
            .expect("searched dispatches lock")
            .push((weight, parallel));
        let roots: Vec<_> = if let Some(seeds) = seeds {
            seeds
                .iter()
                .copied()
                .filter(|&root| self.active[root])
                .collect()
        } else {
            self.active
                .iter()
                .enumerate()
                .filter_map(|(root, &active)| active.then_some(root))
                .collect()
        };
        let (split, chunk_size) = if parallel {
            let threads = rayon::current_num_threads();
            let split = roots.len() <= SPLIT_ROOTS_PER_THREAD.saturating_mul(threads);
            #[cfg(test)]
            let split = self.split_roots.unwrap_or(split);
            let chunk_size = (roots.len() / CHUNKS_PER_THREAD.saturating_mul(threads)).max(1);
            (split, chunk_size)
        } else {
            (false, roots.len().max(1))
        };
        let front = if parallel && !split {
            let front = SPLIT_FRONT_PER_THREAD.saturating_mul(rayon::current_num_threads());
            #[cfg(test)]
            let front = self.split_front.unwrap_or(front);
            front.min(roots.len())
        } else {
            0
        };
        // Child indices are below the mechanism count. Saturation preserves order even if the
        // conceptual key space overflows usize; equal keys merely forgo some cancellation.
        let stride = if (split || front > 0) && stop_at_first {
            self.mechanisms.len().max(1)
        } else {
            1
        };
        let roots: Vec<_> = roots
            .into_iter()
            .enumerate()
            .map(|(rank, root)| (root, rank.saturating_mul(stride)))
            .collect();
        let watermark = AtomicUsize::new(usize::MAX);
        let pool = SearchPool {
            problem: self,
            weight,
            logical_target,
            stop_at_first,
            watermark: &watermark,
            states: Mutex::new(Vec::new()),
            #[cfg(test)]
            nodes: AtomicUsize::new(0),
        };
        let best = if parallel {
            let units: Vec<_> = roots[..front]
                .chunks(1)
                .map(|chunk| (chunk, true))
                .chain(
                    roots[front..]
                        .chunks(chunk_size)
                        .map(|chunk| (chunk, split)),
                )
                .collect();
            #[cfg(test)]
            {
                *self.parallel_units.lock().expect("parallel units lock") = units
                    .iter()
                    .map(|(chunk, split)| (chunk[0].0, chunk[0].1, chunk.len(), *split))
                    .collect();
            }
            units
                .into_par_iter()
                .find_map_first(|(chunk, split)| pool.root_chunk(chunk, split))
        } else {
            // Even a single parallel chunk would inject work from a non-worker caller.
            // Run the entire root list here, retaining one state throughout the chunk.
            pool.root_chunk(&roots, false)
        };
        #[cfg(test)]
        self.parallel_nodes
            .store(pool.nodes.load(Ordering::Relaxed), Ordering::Relaxed);
        best
    }

    fn skip_weight(&self, weight: usize) -> bool {
        weight >= 3
            && weight % 2 == 1
            && *self.even_kernel.get_or_init(|| {
                // Limit the dense basis to 4096 x 64 words (about 2 MB).
                self.incidence.len() <= EVEN_KERNEL_MAX_DETECTORS
                    && even_kernel(self.incidence.len(), &self.detectors)
            })
    }

    /// Searches one exact weight. Results are guaranteed only at weights <= the distance;
    /// above it, a heavier witness may be pruned (returning None) or a different witness returned.
    /// See [arXiv:2611.21709](https://arxiv.org/abs/2611.21709).
    fn first_witness_at_weight(
        &self,
        weight: usize,
        logical_target: LogicalTarget,
        parallel: bool,
    ) -> Option<Vec<usize>> {
        (weight != 0 && weight <= self.mechanisms.len()).then_some(())?;
        #[cfg(test)]
        self.searched_weights
            .lock()
            .expect("searched weights lock")
            .push(weight);
        self.search_weight(weight, logical_target, None, false, parallel)
    }

    fn distance(
        &self,
        max_weight: usize,
        logical_target: LogicalTarget,
    ) -> Option<FaultDistanceResult> {
        let parallel_after = PARALLEL_AFTER;
        #[cfg(test)]
        let parallel_after = self.parallel_after.unwrap_or(parallel_after);
        let mut parallel = false;
        for weight in 1..=max_weight.min(self.mechanisms.len()) {
            if self.skip_weight(weight) {
                continue;
            }
            if weight >= 3 {
                self.neutral_relations();
            }
            let started = Instant::now();
            let witness = self.first_witness_at_weight(weight, logical_target, parallel);
            parallel = started.elapsed() >= parallel_after;
            if let Some(mechanism_indices) = witness {
                return Some(FaultDistanceResult {
                    distance: weight,
                    mechanism_indices,
                });
            }
        }
        None
    }

    fn distance_with_seeds(
        &self,
        num_outputs: u32,
        max_weight: usize,
        seeds: &[usize],
    ) -> Option<FaultDistanceResult> {
        let parallel_after = PARALLEL_AFTER;
        #[cfg(test)]
        let parallel_after = self.parallel_after.unwrap_or(parallel_after);
        let mut parallel = false;
        for weight in 1..=max_weight.min(self.mechanisms.len()) {
            if self.skip_weight(weight) {
                continue;
            }
            if weight >= 3 {
                self.neutral_relations();
            }
            let started = Instant::now();
            let witness = self.search_weight(
                weight,
                LogicalTarget::AnyBelow(num_outputs),
                Some(seeds),
                true,
                parallel,
            );
            parallel = started.elapsed() >= parallel_after;
            if let Some(mechanism_indices) = witness {
                return Some(FaultDistanceResult {
                    distance: weight,
                    mechanism_indices,
                });
            }
        }
        None
    }
}

pub(crate) fn connected_cluster_mechanism_distance(
    mechanisms: &[FaultMechanism],
    num_outputs: u32,
    max_weight: usize,
) -> Option<FaultDistanceResult> {
    ConnectedClusterProblem::new(mechanisms)
        .distance(max_weight, LogicalTarget::AnyBelow(num_outputs))
}

/// Searches only the supplied ascending roots, returning the first minimum-weight witness.
/// Callers must establish root coverage (for example, via verified permutation symmetries).
pub(crate) fn connected_cluster_mechanism_distance_with_seeds(
    mechanisms: &[FaultMechanism],
    num_outputs: u32,
    max_weight: usize,
    seeds: &[usize],
) -> Option<FaultDistanceResult> {
    debug_assert!(seeds.windows(2).all(|pair| pair[0] < pair[1]));
    debug_assert!(seeds.iter().all(|&seed| seed < mechanisms.len()));
    let problem = ConnectedClusterProblem::new(mechanisms);
    problem.distance_with_seeds(num_outputs, max_weight, seeds)
}

/// Exact-weight test entry point. Results are guaranteed only at weights <= the distance;
/// above it, a heavier witness may be pruned (returning None) or a different witness returned.
/// See [arXiv:2611.21709](https://arxiv.org/abs/2611.21709).
#[cfg(test)]
pub(crate) fn connected_cluster_mechanism_distance_at_weight(
    mechanisms: &[FaultMechanism],
    num_outputs: u32,
    weight: usize,
) -> Option<FaultDistanceResult> {
    ConnectedClusterProblem::new(mechanisms)
        .first_witness_at_weight(weight, LogicalTarget::AnyBelow(num_outputs), true)
        .map(|mechanism_indices| FaultDistanceResult {
            distance: weight,
            mechanism_indices,
        })
}

#[derive(Clone, Copy)]
struct GraphEdge {
    neighbor: usize,
    mechanism_index: usize,
}

fn update_best(best: &mut Option<FaultDistanceResult>, mut mechanism_indices: Vec<usize>) {
    mechanism_indices.sort_unstable();
    let candidate = FaultDistanceResult {
        distance: mechanism_indices.len(),
        mechanism_indices,
    };
    if best.as_ref().is_none_or(|current| {
        (candidate.distance, &candidate.mechanism_indices)
            < (current.distance, &current.mechanism_indices)
    }) {
        *best = Some(candidate);
    }
}

/// Computes the exact fault distance of a graphlike detector error model.
///
/// A graphlike mechanism flips at most two detectors. The search returns an error when any
/// hyperedge is present; it never drops unsupported mechanisms or silently changes algorithms.
/// This check is unconditional and happens before any distance-one shortcut, so a DEM containing
/// a hyperedge is rejected predictably even when it also contains a detector-free logical
/// mechanism. Probabilities are ignored because distance counts mechanisms with unit weight.
///
/// A mechanism with no detectors and at least one observable is handled first because it proves
/// distance one without requiring any graph construction.
///
/// # Errors
///
/// Returns [`FaultDistanceError::HyperedgesPresent`] with the number of mechanisms that flip more
/// than two detectors.
pub fn graphlike_fault_distance(
    dem: &DetectorErrorModel,
) -> Result<Option<FaultDistanceResult>, FaultDistanceError> {
    let mechanisms = mechanisms_from_dem(dem);
    let hyperedge_count = mechanisms
        .iter()
        .filter(|mechanism| mechanism.is_hyperedge())
        .count();
    if hyperedge_count != 0 {
        return Err(FaultDistanceError::HyperedgesPresent {
            count: hyperedge_count,
        });
    }

    if let Some(mechanism_index) = mechanisms
        .iter()
        .position(|mechanism| mechanism.detectors.is_empty() && !mechanism.dem_outputs.is_empty())
    {
        return Ok(Some(FaultDistanceResult {
            distance: 1,
            mechanism_indices: vec![mechanism_index],
        }));
    }

    let detector_ids: BTreeSet<u32> = mechanisms
        .iter()
        .flat_map(|mechanism| mechanism.detectors.iter().copied())
        .collect();
    let detector_nodes: BTreeMap<u32, usize> = detector_ids
        .into_iter()
        .enumerate()
        .map(|(node, detector)| (detector, node))
        .collect();
    let boundary = detector_nodes.len();
    let mut adjacency = vec![Vec::new(); boundary + 1];

    for (mechanism_index, mechanism) in mechanisms.iter().enumerate() {
        let endpoints = match mechanism.detectors.as_slice() {
            [] => continue,
            [detector] => (detector_nodes[detector], boundary),
            [first, second] => (detector_nodes[first], detector_nodes[second]),
            _ => unreachable!("hyperedges were rejected before graph construction"),
        };
        adjacency[endpoints.0].push(GraphEdge {
            neighbor: endpoints.1,
            mechanism_index,
        });
        adjacency[endpoints.1].push(GraphEdge {
            neighbor: endpoints.0,
            mechanism_index,
        });
    }

    let observables: BTreeSet<u32> = mechanisms
        .iter()
        .flat_map(|mechanism| mechanism.dem_outputs.iter().copied())
        .collect();
    let num_states = adjacency.len() * 2;
    let mut best = None;

    for observable in observables {
        for start_node in 0..adjacency.len() {
            let start = start_node * 2;
            let target = start + 1;

            // `pecos-num::Graph` stores f64 weights, while its path APIs return either distances
            // or a path, not both. These nodes are also synthetic parity states, so local
            // unweighted BFS gives the exact distance and witness directly without materializing
            // a weighted graph. Every detector and the boundary must be a root: detector-rooted
            // searches find odd-parity cycles in components with no boundary edge.
            let mut distance = vec![usize::MAX; num_states];
            let mut predecessor: Vec<Option<(usize, usize)>> = vec![None; num_states];
            let mut queue = VecDeque::from([start]);
            distance[start] = 0;

            while let Some(state) = queue.pop_front() {
                if state == target {
                    break;
                }
                let node = state / 2;
                let parity = state % 2;
                for edge in &adjacency[node] {
                    let toggles_observable = mechanisms[edge.mechanism_index]
                        .dem_outputs
                        .binary_search(&observable)
                        .is_ok();
                    let next_parity = parity ^ usize::from(toggles_observable);
                    let next_state = edge.neighbor * 2 + next_parity;
                    if distance[next_state] == usize::MAX {
                        distance[next_state] = distance[state] + 1;
                        predecessor[next_state] = Some((state, edge.mechanism_index));
                        queue.push_back(next_state);
                    }
                }
            }

            if distance[target] == usize::MAX {
                continue;
            }

            let mut witness = Vec::with_capacity(distance[target]);
            let mut state = target;
            while state != start {
                let Some((previous, mechanism_index)) = predecessor[state] else {
                    break;
                };
                witness.push(mechanism_index);
                state = previous;
            }
            if state != start {
                continue;
            }
            debug_assert_eq!(witness.len(), distance[target]);
            update_best(&mut best, witness);
        }
    }

    Ok(best)
}

fn first_witness_of_weight(mechanisms: &[FaultMechanism], weight: usize) -> Option<Vec<usize>> {
    if weight == 0 || weight > mechanisms.len() {
        return None;
    }

    let mut indices: Vec<usize> = (0..weight).collect();
    loop {
        let effect = indices
            .iter()
            .fold(FaultMechanism::new(), |effect, &index| {
                effect.xor(&mechanisms[index])
            });
        if effect.detectors.is_empty() && !effect.dem_outputs.is_empty() {
            return Some(indices);
        }

        let position = (0..weight)
            .rev()
            .find(|&position| indices[position] < mechanisms.len() - weight + position)?;
        indices[position] += 1;
        for next in (position + 1)..weight {
            indices[next] = indices[next - 1] + 1;
        }
    }
}

/// Exhaustively computes fault distance up to `max_weight` for any detector error model.
///
/// This simple reference implementation is used to validate
/// [`connected_cluster_fault_distance`]. It supports hyperedges and ignores mechanism
/// probabilities. It examines mechanism subsets in increasing size and returns the first
/// detector-free subset whose XOR flips at least one observable. Its cost is combinatorial: in the
/// worst case it checks
/// `sum(binomial(num_mechanisms, weight), weight=1..max_weight)` subsets, so callers must choose an
/// explicit search budget.
#[must_use]
pub fn exhaustive_fault_distance(
    dem: &DetectorErrorModel,
    max_weight: usize,
) -> Option<FaultDistanceResult> {
    let mechanisms = mechanisms_from_dem(dem);
    for weight in 1..=max_weight.min(mechanisms.len()) {
        if let Some(mechanism_indices) = first_witness_of_weight(&mechanisms, weight) {
            return Some(FaultDistanceResult {
                distance: weight,
                mechanism_indices,
            });
        }
    }
    None
}

/// Computes per-observable exact fault distances up to `max_weight` using connected-cluster
/// pruning.
///
/// This is the preferred general-purpose search for real detector error models. It supports
/// hyperedges and ignores mechanism probabilities. Before searching, it repeatedly peels every
/// mechanism containing a detector that occurs in no other remaining mechanism, because such a
/// detector cannot cancel in an undetectable set.
///
/// Connected subsets are enumerated without duplicates using a deterministic Redelmeier-style
/// scheme. The smallest mechanism index is the cluster seed, extensions are restricted to larger
/// indices, and a candidate explored or skipped at one recursion level is excluded from later sibling
/// branches. Thus every connected set has one seed and at most one construction branch;
/// pruned or unreachable sets have none (Appendix A of [arXiv:2610.06820](https://arxiv.org/abs/2610.06820)
/// and [arXiv:2611.21709](https://arxiv.org/abs/2611.21709)). Search is
/// by increasing weight, with the lexicographically smallest original-index witness retained at
/// each weight. Entry `i` is restricted to witnesses that flip observable `i`, and is `None` when
/// no such witness is found through `max_weight`.
///
/// # Panics
///
/// Panics if the observable count exceeds the `u32` id space.
#[must_use]
pub fn per_observable_fault_distances(
    dem: &DetectorErrorModel,
    max_weight: usize,
) -> Vec<Option<FaultDistanceResult>> {
    let mechanisms = mechanisms_from_dem(dem);
    let problem = ConnectedClusterProblem::new(&mechanisms);

    (0..u32::try_from(dem.num_observables()).expect("observable count fits in the u32 id space"))
        .map(|observable| problem.distance(max_weight, LogicalTarget::Observable(observable)))
        .collect()
}

/// Computes exact fault distance up to `max_weight` using connected-cluster pruning.
///
/// The result is the minimum of [`per_observable_fault_distances`], ordered first by distance and
/// then by the lexicographic mechanism-index witness. It is `None` only when no observable has a
/// witness through `max_weight`.
///
/// # Panics
///
/// Panics if the observable count exceeds the `u32` id space.
#[must_use]
pub fn connected_cluster_fault_distance(
    dem: &DetectorErrorModel,
    max_weight: usize,
) -> Option<FaultDistanceResult> {
    let mechanisms = mechanisms_from_dem(dem);
    let num_outputs =
        u32::try_from(dem.num_observables()).expect("observable count fits in the u32 id space");
    connected_cluster_mechanism_distance(&mechanisms, num_outputs, max_weight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DemOutput;

    const PARALLEL_MODES: [(&str, bool, Option<usize>); 4] = [
        ("whole-root", false, Some(0)),
        // Split mode ignores the front override; the override is set to exercise that.
        ("all-split", true, Some(1)),
        ("front-1", false, Some(1)),
        ("front-3", false, Some(3)),
    ];

    // Capture exact traversal identities, including searches above the minimum distance.
    #[test]
    fn neutral_search_identity_baseline() {
        let mut actual = Vec::new();
        for (case, dem) in seeded_search_dems().iter().enumerate() {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            for (target_id, target) in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)]
                .into_iter()
                .enumerate()
            {
                for weight in 1..=7.min(mechanisms.len()) {
                    let mut search = ConnectedClusterSearch::new(&problem, weight, target);
                    let witness = search.run(None);
                    actual.push(format!(
                        "(seeded/{case}/{target_id}, {weight}, {}, {}, {witness:?})",
                        search.stats.nodes, search.stats.neutral
                    ));
                }
            }
        }
        // The strict/lazy fixture and the supplied-triple production-path fixture.
        for supplied in [false, true] {
            let mechanisms = if supplied {
                vec![
                    FaultMechanism::from_unsorted_parity([10, 11], []),
                    FaultMechanism::from_unsorted_parity([10, 12], []),
                    FaultMechanism::from_unsorted_parity([11, 12], []),
                    FaultMechanism::from_unsorted_parity([0], [0]),
                    FaultMechanism::from_unsorted_parity([0, 1], []),
                    FaultMechanism::from_unsorted_parity([1], []),
                ]
            } else {
                vec![
                    FaultMechanism::from_unsorted_parity([0], [0]),
                    FaultMechanism::from_unsorted_parity([0, 1], []),
                    FaultMechanism::from_unsorted_parity([1], []),
                    FaultMechanism::from_unsorted_parity([1], []),
                ]
            };
            let problem = ConnectedClusterProblem::new(&mechanisms);
            if supplied {
                problem.supply_neutral_relations(&[vec![0, 1, 2]]);
            }
            // A single worker makes split traversal counts deterministic even with a witness.
            let workers = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            workers.install(|| {
                for split in [false, true] {
                    for weight in 1..=mechanisms.len() {
                        let watermark = AtomicUsize::new(usize::MAX);
                        let pool = SearchPool {
                            problem: &problem,
                            weight,
                            logical_target: LogicalTarget::Observable(0),
                            stop_at_first: false,
                            watermark: &watermark,
                            states: Mutex::new(Vec::new()),
                            nodes: AtomicUsize::new(0),
                        };
                        let roots: Vec<_> = problem
                            .active
                            .iter()
                            .enumerate()
                            .filter_map(|(m, &active)| active.then_some((m, m)))
                            .collect();
                        let witness = pool.root_chunk(&roots, split);
                        let neutral: usize = pool
                            .states
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|state| state.stats.neutral)
                            .sum();
                        actual.push(format!(
                            "(production/{supplied}/{split}, {weight}, {}, {neutral}, {witness:?})",
                            pool.nodes.load(Ordering::Relaxed)
                        ));
                    }
                }
            });
        }
        // Values captured with the incremental overlap counters (#1813): the line count,
        // node and neutral sums, and FNV-1a over each line plus a newline, in traversal order.
        // A per-node change that keeps pruning identical must keep all four.
        let mut nodes = 0_usize;
        let mut neutral = 0_usize;
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for line in &actual {
            let mut fields = line.split(", ").skip(2);
            nodes += fields.next().unwrap().parse::<usize>().unwrap();
            neutral += fields.next().unwrap().parse::<usize>().unwrap();
            for byte in line.bytes().chain(std::iter::once(b'\n')) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        assert_eq!(actual.len(), 7048);
        assert_eq!(nodes, 115_488);
        assert_eq!(neutral, 4087);
        assert_eq!(hash, 0xffcd_a57e_a461_d646);
    }

    #[test]
    fn branch_trace_identity_baseline() {
        // Values captured on dev 32b71b302 (sorted unsatisfied list): FNV-1a over every
        // (cluster, branch detector) pair of every seeded search in traversal order, then its
        // witness. A per-node change that keeps the traversal identical must keep both.
        let mut count = 0_usize;
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |line: String| {
            for byte in line.bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        for dem in &seeded_search_dems() {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                for weight in 1..=7.min(mechanisms.len()) {
                    let mut search = ConnectedClusterSearch::new(&problem, weight, target);
                    search.branches = Some(Vec::new());
                    let witness = search.run(None);
                    for (cluster, detector) in search.branches.take().unwrap() {
                        count += 1;
                        feed(format!("{cluster:?} {detector}\n"));
                    }
                    feed(format!("{witness:?}\n"));
                }
            }
        }
        assert_eq!(count, 50_259);
        assert_eq!(hash, 0x5319_59bd_0a95_5f71);
    }

    fn assert_neutral_clean(search: &ConnectedClusterSearch<'_>) {
        assert_eq!(search.cluster, [] as [usize; 0]);
        assert!(search.selected.iter().all(|&selected| !selected));
        assert_eq!(search.unsatisfied, [] as [usize; 0]);
        assert!(search.unsatisfied_position.iter().all(|&p| p == usize::MAX));
    }

    fn assert_neutral_witness(
        mechanisms: &[FaultMechanism],
        witness: &[usize],
        weight: usize,
        target: LogicalTarget,
    ) {
        assert_eq!(witness.len(), weight);
        assert!(witness.windows(2).all(|pair| pair[0] < pair[1]));
        let effect = witness.iter().fold(FaultMechanism::new(), |effect, &m| {
            effect.xor(&mechanisms[m])
        });
        assert!(effect.detectors.is_empty());
        assert!(effect.dem_outputs.iter().any(|&o| target.matches(o)));
    }

    fn relation_members(relations: &NeutralRelations) -> Vec<Vec<usize>> {
        relations.members.clone()
    }

    #[test]
    fn neutral_partners_match_brute_force_comembership() {
        let relations = [vec![0, 2], vec![0, 1, 2], vec![1, 3, 4], vec![0, 4]];
        let partners = neutral_partners(6, &relations);
        let expected: Vec<Vec<_>> = (0..6)
            .map(|m| {
                (0..6)
                    .filter(|&p| {
                        p != m && relations.iter().any(|r| r.contains(&m) && r.contains(&p))
                    })
                    .collect()
            })
            .collect();
        assert_eq!(partners, expected);
        assert_eq!(partners[5], [] as [usize; 0]);
        assert_eq!(partners[0], [1, 2, 4]);
        assert!(
            partners
                .iter()
                .all(|ps| ps.windows(2).all(|pair| pair[0] < pair[1]))
        );
    }

    #[test]
    fn neutral_partner_random_depth_first_walk_matches_majority_recount() {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        let members = [vec![0, 1], vec![1, 2, 3], vec![0, 3, 4]];
        let mut rng = SmallRng::seed_from_u64(0xCC00_0A11_5EED_0042);
        for mechanism_count in 5..=8 {
            let partners = neutral_partners(mechanism_count, &members);
            let mut selected = vec![false; mechanism_count];
            let mut stack = Vec::new();
            let mut violated = false;
            let mut joins = [0; 2];
            for _ in 0..10_000 {
                let unselected: Vec<_> = (0..mechanism_count).filter(|&m| !selected[m]).collect();
                if violated || unselected.is_empty() || (!stack.is_empty() && rng.random_bool(0.5))
                {
                    let newest = stack.pop().expect("only a nonempty stack can leave");
                    selected[newest] = false;
                    violated = false;
                } else {
                    let newest = unselected[rng.random_range(0..unselected.len())];
                    stack.push(newest);
                    selected[newest] = true;
                    let actual = partners[newest].iter().any(|&p| selected[p]);
                    violated = members
                        .iter()
                        .any(|relation| relation.iter().filter(|&&m| selected[m]).count() >= 2);
                    assert_eq!(actual, violated, "cluster {stack:?}");
                    joins[usize::from(actual)] += 1;
                }
            }
            assert!(joins.iter().all(|&count| count >= 100), "joins: {joins:?}");
        }
    }

    #[test]
    fn neutral_pruning_preserves_seeded_witnesses() {
        let mut prunes = 0;
        for (case, dem) in seeded_search_dems().iter().enumerate() {
            let mechanisms = mechanisms_from_dem(dem);
            let on = ConnectedClusterProblem::new(&mechanisms);
            let mut off = ConnectedClusterProblem::new(&mechanisms);
            off.neutral_pruning = false;
            for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                let mut distance = None;
                for weight in 1..=7.min(mechanisms.len()) {
                    let mut off_search = ConnectedClusterSearch::new(&off, weight, target);
                    let expected = off_search.run(None);
                    assert_neutral_clean(&off_search);
                    if expected.is_some() && distance.is_none() {
                        distance = Some(weight);
                    }
                    let mut on_search = ConnectedClusterSearch::new(&on, weight, target);
                    let actual = on_search.run(None);
                    assert_neutral_clean(&on_search);
                    if distance.is_none_or(|d| weight <= d) {
                        assert_eq!(actual, expected, "case {case}, weight {weight}");
                        assert!(on_search.stats.nodes <= off_search.stats.nodes);
                        prunes += on_search.stats.neutral;
                    } else if let Some(witness) = actual {
                        assert_neutral_witness(&mechanisms, &witness, weight, target);
                    }
                }
                assert_eq!(on.distance(7, target), off.distance(7, target));
            }
        }
        assert!(prunes > 0);
        println!("neutral corpus prunes: {prunes}");
    }

    #[test]
    fn neutral_pruning_is_strict() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert_eq!(
            problem.distance(4, LogicalTarget::AnyBelow(1)),
            Some(FaultDistanceResult {
                distance: 3,
                mechanism_indices: vec![0, 1, 2],
            })
        );
    }

    #[test]
    fn neutral_pruning_fires_at_distance() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([10, 11], []),
            FaultMechanism::from_unsorted_parity([10, 12], []),
            FaultMechanism::from_unsorted_parity([11, 12], []),
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        problem.supply_neutral_relations(&[vec![0, 1, 2]]);
        let target = LogicalTarget::Observable(0);
        assert_eq!(
            problem.distance(6, target),
            Some(FaultDistanceResult {
                distance: 3,
                mechanism_indices: vec![3, 4, 5],
            })
        );
        let mut search = ConnectedClusterSearch::new(&problem, 3, target);
        assert_eq!(search.run(None), Some(vec![3, 4, 5]));
        assert!(search.stats.neutral > 0);
        assert_neutral_clean(&search);

        let mut off = ConnectedClusterProblem::new(&mechanisms);
        off.neutral_pruning = false;
        assert_eq!(
            problem.search_weight(3, target, None, false, false),
            off.search_weight(3, target, None, false, false)
        );
        let on_nodes = problem.parallel_nodes.load(Ordering::Relaxed);
        let off_nodes = off.parallel_nodes.load(Ordering::Relaxed);
        assert!(
            on_nodes < off_nodes,
            "SearchPool nodes: {on_nodes} >= {off_nodes}"
        );
        println!("neutral SearchPool nodes: on={on_nodes}, off={off_nodes}");
    }

    #[test]
    fn neutral_discovery_validates_pairs_and_triples() {
        let dem = seeded_search_dems().pop().unwrap();
        let mechanisms = mechanisms_from_dem(&dem);
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let relations = problem.neutral_relations();
        let members = relation_members(relations);
        NeutralRelations::validated(&problem, &members);
        let n = mechanisms.len();
        assert!(members.contains(&vec![n - 3, n - 2, n - 1]));
        println!(
            "chain corpus DEM: {} pairs, {} triples",
            members
                .iter()
                .filter(|relation| relation.len() == 2)
                .count(),
            members
                .iter()
                .filter(|relation| relation.len() == 3)
                .count()
        );

        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([], []),
            FaultMechanism::from_unsorted_parity([], []),
            FaultMechanism::from_unsorted_parity([99], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert!(!problem.active[6]);
        assert_eq!(
            relation_members(problem.neutral_relations()),
            [vec![0, 1], vec![0, 2]]
        );
    }

    #[test]
    fn neutral_discovery_keeps_all_signature_matches() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert_eq!(
            relation_members(problem.neutral_relations()),
            [vec![2, 3], vec![0, 1, 2], vec![0, 1, 3]]
        );
        assert_eq!(
            problem.neutral_relations().partners,
            [vec![1, 2, 3], vec![0, 2, 3], vec![0, 1, 3], vec![0, 1, 2]]
        );
    }

    #[test]
    fn neutral_discovery_matches_brute_force_triples() {
        let mut dems = seeded_search_dems();
        // The smallest member can be detector-free; three detector-free members are not enumerated.
        dems.push(dem_from_effects(&[
            (vec![], vec![0]),
            (vec![0], vec![0]),
            (vec![0], vec![]),
        ]));
        dems.push(dem_from_effects(&[
            (vec![], vec![0]),
            (vec![], vec![1]),
            (vec![], vec![0, 1]),
        ]));
        let mut triples = 0;
        for (case, dem) in dems.iter().enumerate() {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let eligible: Vec<_> = mechanisms
                .iter()
                .enumerate()
                .filter_map(|(m, mechanism)| {
                    (problem.active[m]
                        && !(mechanism.detectors.is_empty() && mechanism.dem_outputs.is_empty()))
                    .then_some(m)
                })
                .collect();
            let mut expected = BTreeSet::new();
            for (i, &a) in eligible.iter().enumerate() {
                for (j, &b) in eligible.iter().enumerate().skip(i + 1) {
                    for &c in eligible.iter().skip(j + 1) {
                        if [a, b, c]
                            .iter()
                            .all(|&m| mechanisms[m].detectors.is_empty())
                        {
                            continue;
                        }
                        let effect = mechanisms[a].xor(&mechanisms[b]).xor(&mechanisms[c]);
                        if effect.detectors.is_empty() && effect.dem_outputs.is_empty() {
                            expected.insert(vec![a, b, c]);
                        }
                    }
                }
            }
            let emitted: Vec<_> = relation_members(problem.neutral_relations())
                .into_iter()
                .filter(|relation| relation.len() == 3)
                .collect();
            let actual: BTreeSet<_> = emitted.iter().cloned().collect();
            assert_eq!(emitted.len(), actual.len(), "case {case}: duplicate triple");
            assert_eq!(actual, expected, "case {case}");
            triples += actual.len();
        }
        assert!(triples > 0);
        println!(
            "neutral triple equality: {} cases, {triples} triples",
            dems.len()
        );
    }

    #[test]
    fn neutral_discovery_preserves_order_under_key_collisions() {
        let mut dems = seeded_search_dems();
        // Include the detector-free edge cases from the brute-force discovery corpus.
        dems.push(dem_from_effects(&[
            (vec![], vec![0]),
            (vec![0], vec![0]),
            (vec![0], vec![]),
        ]));
        dems.push(dem_from_effects(&[
            (vec![], vec![0]),
            (vec![], vec![1]),
            (vec![], vec![0, 1]),
        ]));
        let mut relations = 0;
        for (case, dem) in dems.iter().enumerate() {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let expected = relation_members(problem.neutral_relations());
            relations += expected.len();
            // Zero forces every nonempty signature into key 0; two bits create mixed buckets.
            for mask in [0, 3] {
                let actual =
                    NeutralRelations::discover_with_key_function(&problem, |id, output| {
                        neutral_member_key(id, output) & mask
                    });
                assert_eq!(
                    relation_members(&actual),
                    expected,
                    "case {case}, mask {mask}"
                );
            }
        }
        assert!(relations > 0);
        println!(
            "neutral collision order: {} cases, {relations} relations, two collision functions",
            dems.len()
        );
    }

    #[test]
    fn neutral_collision_buckets_keep_exact_signature_classes() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
            FaultMechanism::from_unsorted_parity([], []),
            FaultMechanism::from_unsorted_parity([], []),
            FaultMechanism::from_unsorted_parity([99], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert!(!problem.active[10]);
        let expected = vec![
            vec![0, 2],
            vec![1, 3],
            vec![0, 4],
            vec![1, 5],
            vec![1, 6, 7],
            vec![3, 6, 7],
            vec![5, 6, 7],
        ];
        assert_eq!(relation_members(problem.neutral_relations()), expected);
        let collisions = NeutralRelations::discover_with_key_function(&problem, |_, _| 0);
        assert_eq!(relation_members(&collisions), expected);
    }

    #[test]
    fn neutral_streaming_xor_matches_exhaustive_parities() {
        let signatures: Vec<Vec<usize>> = (0_u8..16)
            .map(|mask| (0..4).filter(|&id| mask & (1 << id) != 0).collect())
            .collect();
        for (left, left_signature) in signatures.iter().enumerate() {
            for (right, right_signature) in signatures.iter().enumerate() {
                for (expected, expected_signature) in signatures.iter().enumerate() {
                    assert_eq!(
                        sorted_xor_equals(left_signature, right_signature, expected_signature),
                        left ^ right == expected,
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "non-neutral relation: [0, 1]")]
    fn neutral_validator_rejects_non_neutral_detectors() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        ConnectedClusterProblem::new(&mechanisms).supply_neutral_relations(&[vec![0, 1]]);
    }

    #[test]
    #[should_panic(expected = "non-neutral relation: [0, 1]")]
    fn neutral_validator_rejects_non_neutral_outputs() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
        ];
        ConnectedClusterProblem::new(&mechanisms).supply_neutral_relations(&[vec![0, 1]]);
    }

    #[test]
    #[should_panic(expected = "invalid neutral relation: [0, 2]")]
    fn neutral_validator_rejects_inactive_member() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        ConnectedClusterProblem::new(&mechanisms).supply_neutral_relations(&[vec![0, 2]]);
    }

    fn supply_neutral_indices(indices: &[usize]) {
        let mechanisms: [FaultMechanism; 4] =
            std::array::from_fn(|_| FaultMechanism::from_unsorted_parity([0], []));
        ConnectedClusterProblem::new(&mechanisms).supply_neutral_relations(&[indices.to_vec()]);
    }

    #[test]
    #[should_panic(expected = "invalid neutral relation: [1, 0]")]
    fn neutral_validator_rejects_unsorted_indices() {
        supply_neutral_indices(&[1, 0]);
    }

    #[test]
    #[should_panic(expected = "invalid neutral relation: [0, 0]")]
    fn neutral_validator_rejects_duplicate_indices() {
        supply_neutral_indices(&[0, 0]);
    }

    #[test]
    #[should_panic(expected = "invalid neutral relation: [0]")]
    fn neutral_validator_rejects_size_one() {
        supply_neutral_indices(&[0]);
    }

    #[test]
    #[should_panic(expected = "invalid neutral relation: [0, 1, 2, 3]")]
    fn neutral_validator_rejects_size_four() {
        supply_neutral_indices(&[0, 1, 2, 3]);
    }

    #[test]
    fn neutral_relations_are_lazy_and_weight_gated() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0], [0]),
            FaultMechanism::from_unsorted_parity([0, 1], []),
            FaultMechanism::from_unsorted_parity([1], []),
            FaultMechanism::from_unsorted_parity([1], []),
        ];
        let target = LogicalTarget::Observable(0);
        for seeded in [false, true] {
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let all = [0, 1, 2, 3];
            let distance = |weight| {
                if seeded {
                    problem.distance_with_seeds(1, weight, &all)
                } else {
                    problem.distance(weight, target)
                }
            };
            assert!(distance(2).is_none());
            assert!(problem.relations.get().is_none());
            assert_eq!(distance(3).unwrap().distance, 3);
            assert!(problem.relations.get().is_some());
            let search = ConnectedClusterSearch::new(&problem, 2, target);
            assert!(search.relations.is_none());
        }
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let search = ConnectedClusterSearch::new(&problem, 3, target);
        assert!(search.relations.is_some());
        assert!(problem.relations.get().is_some());
    }

    #[test]
    fn neutral_parallel_matches_unpruned_minimum_searches() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for dem in seeded_search_dems() {
                    let mechanisms = mechanisms_from_dem(&dem);
                    let all: Vec<_> = (0..mechanisms.len()).collect();
                    let mut on = ConnectedClusterProblem::new(&mechanisms);
                    let mut off = ConnectedClusterProblem::new(&mechanisms);
                    off.neutral_pruning = false;
                    for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                        let bound = off.distance(7, target).map_or(7, |result| result.distance);
                        for (mode, split, front) in PARALLEL_MODES {
                            on.split_roots = Some(split);
                            on.split_front = front;
                            off.split_roots = Some(split);
                            off.split_front = front;
                            for weight in 1..=bound.min(mechanisms.len()) {
                                for seeds in [None, Some(all.as_slice())] {
                                    for first in [false, true] {
                                        for parallel in [false, true] {
                                            assert_eq!(
                                                on.search_weight(
                                                    weight, target, seeds, first, parallel
                                                ),
                                                off.search_weight(
                                                    weight, target, seeds, first, parallel
                                                ),
                                                "mode {mode}, threads {threads}"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    fn brute_neutral_distance(
        mechanisms: &[FaultMechanism],
        target: LogicalTarget,
    ) -> Option<usize> {
        for weight in 1..=mechanisms.len() {
            for mask in 1_usize..1 << mechanisms.len() {
                if mask.count_ones() as usize != weight {
                    continue;
                }
                let effect = mechanisms
                    .iter()
                    .enumerate()
                    .filter(|(m, _)| mask & (1 << m) != 0)
                    .fold(FaultMechanism::new(), |effect, (_, mechanism)| {
                        effect.xor(mechanism)
                    });
                if effect.detectors.is_empty()
                    && effect.dem_outputs.iter().any(|&o| target.matches(o))
                {
                    return Some(weight);
                }
            }
        }
        None
    }

    #[test]
    fn neutral_random_mechanisms_match_brute_force() {
        use rand::rngs::SmallRng;
        use rand::seq::SliceRandom;
        use rand::{RngExt, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(0xCC04_5EED_0042_0001);
        let mut nontrivial = [0; 2];
        for case in 0..1024 {
            let detector_count = rng.random_range(4..=7);
            let base_count = rng.random_range(6..=9);
            let mut mechanisms: Vec<_> = (0..base_count)
                .map(|_| {
                    let mut detectors: Vec<_> = (0..detector_count).collect();
                    detectors.shuffle(&mut rng);
                    detectors.truncate(rng.random_range(1..=3));
                    let outputs: Vec<_> = (0..2).filter(|_| rng.random_bool(0.15)).collect();
                    FaultMechanism::from_unsorted_parity(detectors, outputs)
                })
                .collect();
            mechanisms.push(mechanisms[rng.random_range(0..base_count)].clone());
            let a = rng.random_range(0..base_count);
            let b = (a + rng.random_range(1..base_count)) % base_count;
            mechanisms.push(FaultMechanism::from_unsorted_parity(
                mechanisms[a]
                    .detectors
                    .iter()
                    .chain(&mechanisms[b].detectors)
                    .copied(),
                mechanisms[a]
                    .dem_outputs
                    .iter()
                    .chain(&mechanisms[b].dem_outputs)
                    .copied(),
            ));
            if case % 4 == 0 {
                // Differ only in output 1, leaving Observable(0) without a planted weight-2 witness.
                let m = rng.random_range(0..base_count);
                mechanisms.push(FaultMechanism::from_unsorted_parity(
                    mechanisms[m].detectors.iter().copied(),
                    mechanisms[m].dem_outputs.iter().copied().chain([1]),
                ));
            }
            mechanisms.shuffle(&mut rng);
            assert!(mechanisms.len() <= 12);
            let on = ConnectedClusterProblem::new(&mechanisms);
            let mut off = ConnectedClusterProblem::new(&mechanisms);
            off.neutral_pruning = false;
            let all: Vec<_> = (0..mechanisms.len()).collect();
            for (index, (target, outputs)) in [
                (LogicalTarget::AnyBelow(2), 2),
                (LogicalTarget::Observable(0), 1),
            ]
            .into_iter()
            .enumerate()
            {
                let expected = brute_neutral_distance(&mechanisms, target);
                if let Some(distance) = expected.filter(|&distance| distance >= 3) {
                    let mut saves_nodes = false;
                    for weight in 1..=distance {
                        let mut on_search = ConnectedClusterSearch::new(&on, weight, target);
                        let mut off_search = ConnectedClusterSearch::new(&off, weight, target);
                        assert_eq!(on_search.run(None), off_search.run(None));
                        assert_neutral_clean(&on_search);
                        assert_neutral_clean(&off_search);
                        assert!(on_search.stats.nodes <= off_search.stats.nodes);
                        saves_nodes |= on_search.stats.nodes < off_search.stats.nodes;
                    }
                    nontrivial[index] += usize::from(saves_nodes);
                }
                let actual = on.distance(mechanisms.len(), target);
                assert_eq!(actual, off.distance(mechanisms.len(), target));
                let seeded = on.distance_with_seeds(outputs, mechanisms.len(), &all);
                assert_eq!(
                    seeded,
                    off.distance_with_seeds(outputs, mechanisms.len(), &all)
                );
                for result in [actual, seeded] {
                    assert_eq!(result.as_ref().map(|r| r.distance), expected, "case {case}");
                    if let Some(result) = result {
                        assert_neutral_witness(
                            &mechanisms,
                            &result.mechanism_indices,
                            result.distance,
                            target,
                        );
                    }
                }
            }
        }
        assert!(
            nontrivial.iter().all(|&count| count >= 100),
            "random cases saving nodes, per target: {nontrivial:?}"
        );
        println!(
            "random cases saving nodes at distance >= 3 (AnyBelow(2), Observable(0)): {nontrivial:?}"
        );
    }

    /// Boundary regression, not the universal K1 contracts: this is the reachable
    /// state after root 0 of a weight-three witness. The other two columns exactly
    /// cover U, with packing 2, weighted total 4, and child residual 2 at budget 2.
    #[test]
    fn pruning_accepts_tight_cover() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0, 1, 2], [0]),
            FaultMechanism::from_unsorted_parity([0], []),
            FaultMechanism::from_unsorted_parity([1, 2], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 3, LogicalTarget::AnyBelow(1));
        search.set_available(0, false);
        search.cluster.push(0);
        // The parity state produced by root 0; toggle_indexed is proved separately under cfg(kani).
        search.set_unsatisfied(&[0, 1, 2]);
        search.outputs = vec![0];
        let detector = search
            .branch_detector()
            .expect("all available degrees are one");
        assert_eq!(search.ordered_detectors.len(), 3);
        for (d, &detector) in search.ordered_detectors.iter().enumerate() {
            assert_eq!(detector, d);
        }
        search.ordered_detectors = vec![0, 1, 2];
        assert!(search.prepare_children(detector, 2));
        assert_eq!(search.children[0].len(), 1);
        assert_eq!(search.children[0][0], (1, false));
    }

    /// Passing a root excludes it even when it is not a selected seed. Empty mechanisms
    /// isolate this bookkeeping invariant, which output-only minimum-distance checks can miss.
    #[test]
    fn run_excludes_passed_roots() {
        let mechanisms = [FaultMechanism::from_unsorted_parity([], [])];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        for seeds in [&[][..], &[0][..]] {
            let mut search = ConnectedClusterSearch::new(&problem, 1, LogicalTarget::AnyBelow(0));
            assert!(search.run(Some(seeds)).is_none());
            assert!(search.available.iter().all(|&available| !available));
        }
    }

    #[test]
    fn symmetry_seed_walk_disables_nonseeds() {
        let mechanisms = [
            FaultMechanism::from_unsorted([0], [0]),
            FaultMechanism::from_unsorted([0], []),
            FaultMechanism::from_unsorted([0], []),
        ];
        assert_eq!(
            connected_cluster_mechanism_distance(&mechanisms, 1, 3)
                .unwrap()
                .distance,
            2
        );
        // Passing indices 0 and 1 must forbid them even though neither starts a subtree.
        // Leaving them enabled could find the genuine witness {0, 2} from root 2. This guards
        // the root convention and avoids redundant work; it is not a witness-soundness check.
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(&mechanisms, 1, 3, &[2]),
            None
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "normalise with from_unsorted_parity")]
    fn connected_cluster_rejects_duplicate_detectors() {
        connected_cluster_mechanism_distance(&[FaultMechanism::from_unsorted([3, 3], [0])], 1, 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "normalise with from_unsorted_parity")]
    fn connected_cluster_rejects_duplicate_outputs() {
        connected_cluster_mechanism_distance(&[FaultMechanism::from_unsorted([3], [0, 0])], 1, 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "normalise with from_unsorted_parity")]
    fn connected_cluster_rejects_unsorted_ids() {
        let mut mechanism = FaultMechanism::from_unsorted([1, 3], [0]);
        mechanism.detectors.swap(0, 1);
        connected_cluster_mechanism_distance(&[mechanism], 1, 1);
    }

    #[test]
    fn connected_cluster_sparse_parities_have_exact_undo() {
        let mechanisms = vec![
            FaultMechanism::from_unsorted([0, 4], [0, 2]),
            FaultMechanism::from_unsorted([1, 4], [1, 2]),
            FaultMechanism::from_unsorted([0, 1, 2, 3, 5], [0, 3]),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 4, LogicalTarget::AnyBelow(4));
        let mut effect = FaultMechanism::new();
        let mut snapshots = Vec::new();
        let sequence = [0, 1, 2, 1];
        for m in sequence {
            snapshots.push((sorted_unsatisfied(&search), search.outputs.clone()));
            search.toggle(m);
            effect = effect.xor(&mechanisms[m]);
            // Every detector/output id in these mechanisms is also its dense index.
            let detectors: Vec<_> = effect.detectors.iter().map(|&d| d as usize).collect();
            let outputs: Vec<_> = effect.dem_outputs.iter().map(|&o| o as usize).collect();
            assert_eq!(sorted_unsatisfied(&search), detectors);
            assert_eq!(search.outputs, outputs);
            assert_unsatisfied_positions(&search);
        }
        for (m, (detectors, outputs)) in sequence.into_iter().zip(snapshots).rev() {
            search.toggle(m);
            assert_eq!(sorted_unsatisfied(&search), detectors);
            assert_eq!(search.outputs, outputs);
            assert_unsatisfied_positions(&search);
        }
    }

    fn sorted_unsatisfied(search: &ConnectedClusterSearch<'_>) -> Vec<usize> {
        let mut detectors = search.unsatisfied.clone();
        detectors.sort_unstable();
        detectors
    }

    fn assert_unsatisfied_positions(search: &ConnectedClusterSearch<'_>) {
        assert_eq!(
            search.unsatisfied_position.len(),
            search.problem.incidence.len()
        );
        for (position, &detector) in search.unsatisfied.iter().enumerate() {
            assert_eq!(search.unsatisfied_position[detector], position);
        }
        for (detector, &position) in search.unsatisfied_position.iter().enumerate() {
            assert_eq!(
                position,
                search
                    .unsatisfied
                    .iter()
                    .position(|&d| d == detector)
                    .unwrap_or(usize::MAX)
            );
        }
    }

    #[test]
    fn indexed_parity_random_walk_matches_selected_recount() {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = SmallRng::seed_from_u64(0xCC00_0A11_5EED_0043);
        for dem in seeded_search_dems().iter().take(8) {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let mut search = ConnectedClusterSearch::new(&problem, 7, LogicalTarget::AnyBelow(3));
            for _ in 0..10_000 {
                search.toggle(rng.random_range(0..mechanisms.len()));
                let mut parity = vec![false; problem.incidence.len()];
                for (m, &selected) in search.selected.iter().enumerate() {
                    if selected {
                        for &detector in &problem.detectors[m] {
                            parity[detector] = !parity[detector];
                        }
                    }
                }
                let expected: Vec<_> = (0..parity.len()).filter(|&d| parity[d]).collect();
                assert_eq!(sorted_unsatisfied(&search), expected);
                assert_unsatisfied_positions(&search);
            }
        }
    }

    fn sparse_grid_mechanisms(rows: u32, columns: u32) -> Vec<FaultMechanism> {
        let detector = |row, column| row * columns + column;
        let mut mechanisms = Vec::new();
        for row in 0..rows {
            mechanisms.push(FaultMechanism::from_unsorted([detector(row, 0)], [0]));
            for column in 0..columns {
                let here = detector(row, column);
                if column + 1 < columns {
                    mechanisms.push(FaultMechanism::from_unsorted(
                        [here, detector(row, column + 1)],
                        [],
                    ));
                }
                if row + 1 < rows {
                    mechanisms.push(FaultMechanism::from_unsorted(
                        [here, detector(row + 1, column)],
                        [],
                    ));
                }
            }
            mechanisms.push(FaultMechanism::from_unsorted(
                [detector(row, columns - 1)],
                [],
            ));
        }
        mechanisms
    }

    #[test]
    #[ignore = "release timing probe for large sparse connected-cluster searches"]
    fn connected_cluster_sparse_grid_timing_probe() {
        use std::time::{Duration, Instant};

        for (rows, columns, max_weight) in
            [(1_000, 5, 6), (4_000, 5, 6), (16_000, 5, 6), (8_000, 7, 4)]
        {
            let mechanisms = sparse_grid_mechanisms(rows, columns);
            let expected = (columns == 5).then(|| FaultDistanceResult {
                distance: 6,
                // The lexicographically first left-to-right path is the top grid row.
                mechanism_indices: vec![0, 1, 3, 5, 7, 10],
            });
            let mut best = Duration::MAX;
            for _ in 0..5 {
                let started = Instant::now();
                let result = connected_cluster_mechanism_distance(&mechanisms, 1, max_weight);
                best = best.min(started.elapsed());
                assert_eq!(result, expected);
            }
            println!(
                "grid={rows}x{columns} mechanisms={} max_weight={max_weight} best_of_5_ns={}",
                mechanisms.len(),
                best.as_nanos(),
            );
        }
    }

    #[test]
    fn connected_cluster_visits_each_set_once() {
        let dem = dem_from_effects(&[
            (vec![10], vec![]),
            (vec![10, 30], vec![0]),
            (vec![10, 30], vec![1]),
        ]);
        let mechanisms = mechanisms_from_dem(&dem);
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 3, LogicalTarget::AnyBelow(2));
        search.visited = Some(BTreeSet::new());
        search.run(None);
    }

    /// Compare the exact witness, including weights above the minimum, and count every node
    /// when no witness can trigger either the watermark or ordered iterator short-circuiting.
    #[test]
    fn parallel_search_matches_sequential_and_node_counts() {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        let dems = seeded_search_dems();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test thread pool");
            pool.install(|| {
                let mut rng = SmallRng::seed_from_u64(0xCC00_A11C_5EED_0042);
                for (case, dem) in dems.iter().enumerate() {
                    let mechanisms = mechanisms_from_dem(dem);
                    let all: Vec<_> = (0..mechanisms.len()).collect();
                    let subset: Vec<_> = all.iter().copied().filter(|_| rng.random_bool(0.5)).collect();
                    let mut problem = ConnectedClusterProblem::new(&mechanisms);
                    for (mode, split, front) in PARALLEL_MODES {
                        problem.split_roots = Some(split);
                        problem.split_front = front;
                        for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                            for weight in 1..=7.min(mechanisms.len()) {
                                for seeds in [None, Some(&[][..]), Some(all.as_slice()), Some(subset.as_slice())] {
                                    for stop_at_first in [false, true] {
                                        let mut sequential = ConnectedClusterSearch::new(&problem, weight, target);
                                        sequential.stop_at_first = stop_at_first;
                                        let expected = sequential.run(seeds);
                                        for parallel in [false, true] {
                                            let actual = problem.search_weight(weight, target, seeds, stop_at_first, parallel);
                                            assert_eq!(actual, expected,
                                                "case {case}, weight {weight}, seeds {seeds:?}, first {stop_at_first}, mode {mode}, threads {threads}, parallel {parallel}");
                                            if expected.is_none() {
                                                assert_eq!(problem.parallel_nodes.load(Ordering::Relaxed), sequential.stats.nodes,
                                                    "node count: case {case}, weight {weight}, seeds {seeds:?}, first {stop_at_first}, mode {mode}, threads {threads}, parallel {parallel}");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn parallel_default_dispatch_splits_front_roots() {
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("test thread pool");
        workers.install(|| {
            let mechanisms = sparse_grid_mechanisms(4, 5);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let active: Vec<_> = problem
                .active
                .iter()
                .enumerate()
                .filter_map(|(root, &active)| active.then_some(root))
                .collect();
            // Dropping two early roots makes ranks differ from root indices, and the root count
            // differ from the mechanism count, so a key or stride built from either fails.
            let subset: Vec<_> = active
                .iter()
                .copied()
                .filter(|&root| root != 1 && root != 3)
                .collect();
            let target = LogicalTarget::AnyBelow(1);
            for seeds in [None, Some(subset.as_slice())] {
                let roots = seeds.unwrap_or(&active);
                assert!(roots.len() > SPLIT_ROOTS_PER_THREAD * 2);
                let front = SPLIT_FRONT_PER_THREAD * 2;
                assert!(front > 0 && front < roots.len());
                let chunk_size = (roots.len() / (CHUNKS_PER_THREAD * 2)).max(1);
                for stop_at_first in [false, true] {
                    for weight in [5, 6] {
                        let mut sequential = ConnectedClusterSearch::new(&problem, weight, target);
                        sequential.stop_at_first = stop_at_first;
                        let expected = sequential.run(seeds);
                        assert_eq!(
                            problem.search_weight(weight, target, seeds, stop_at_first, true),
                            expected
                        );
                        let stride = if stop_at_first { mechanisms.len() } else { 1 };
                        let expected_units: Vec<_> = (0..front)
                            .map(|rank| (roots[rank], rank * stride, 1, true))
                            .chain((front..roots.len()).step_by(chunk_size).map(|rank| {
                                (
                                    roots[rank],
                                    rank * stride,
                                    chunk_size.min(roots.len() - rank),
                                    false,
                                )
                            }))
                            .collect();
                        assert_eq!(*problem.parallel_units.lock().unwrap(), expected_units);
                        if expected.is_none() {
                            assert_eq!(
                                problem.parallel_nodes.load(Ordering::Relaxed),
                                sequential.stats.nodes
                            );
                        }
                    }
                }
            }
        });
    }

    fn check_parallel_witness_order(
        mechanisms: &[FaultMechanism],
        weight: usize,
        first: &[usize],
        minimum: &[usize],
        root_children: &[(usize, bool)],
        within_unit: bool,
    ) {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test thread pool");
            pool.install(|| {
                let mut problem = ConnectedClusterProblem::new(mechanisms);
                let target = LogicalTarget::AnyBelow(1);
                for (mode, split, front) in PARALLEL_MODES {
                    problem.split_roots = Some(split);
                    problem.split_front = front;
                    for seeds in [None, Some(&[0][..])] {
                        for stop_at_first in [false, true] {
                            let mut sequential =
                                ConnectedClusterSearch::new(&problem, weight, target);
                            sequential.stop_at_first = stop_at_first;
                            let expected = sequential.run(seeds);
                            assert_eq!(
                                expected.as_deref(),
                                Some(if stop_at_first { first } else { minimum })
                            );
                            for parallel in [false, true] {
                                // Keep both competing witnesses visible to a minimum reducer,
                                // even when child units execute on the same worker.
                                problem.suppress_witness_publication =
                                    parallel && !within_unit && (split || front.is_some_and(|n| n > 0)) && stop_at_first;
                                let actual =
                                    problem.search_weight(weight, target, seeds, stop_at_first, parallel);
                                problem.suppress_witness_publication = false;
                                assert_eq!(
                                    actual, expected,
                                    "first {stop_at_first}, mode {mode}, threads {threads}, parallel {parallel}"
                                );
                            }
                        }
                    }
                }
                // Verify the actual split, and, for T2b, both witness orders within unit zero.
                for stop_at_first in [false, true] {
                    let mut unit = ConnectedClusterSearch::new(&problem, weight, target);
                    unit.stop_at_first = stop_at_first;
                    unit.move_prefix(1);
                    unit.cluster.push(0);
                    unit.toggle(0);
                    assert!(matches!(unit.prepare_node(), PreparedNode::Children));
                    assert_eq!(unit.children[0], root_children);
                    if within_unit {
                        let (candidate, impossible) = root_children[0];
                        unit.set_available(candidate, false);
                        unit.extend_child(candidate, impossible);
                        assert_eq!(
                            unit.best.as_deref(),
                            Some(if stop_at_first { first } else { minimum })
                        );
                    }
                }
            });
        }
    }

    #[test]
    fn parallel_first_child_order_differs_from_lexicographic_order() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0, 1], [0]),
            FaultMechanism::from_unsorted_parity([1, 3], []),
            FaultMechanism::from_unsorted_parity([0, 2], []),
            FaultMechanism::from_unsorted_parity([0, 3], []),
            FaultMechanism::from_unsorted_parity([1, 2], []),
        ];
        check_parallel_witness_order(
            &mechanisms,
            3,
            &[0, 2, 4],
            &[0, 1, 3],
            &[(2, false), (3, false)],
            false,
        );
    }

    #[test]
    fn parallel_unit_minimum_differs_from_first_witness() {
        let mechanisms = [
            FaultMechanism::from_unsorted_parity([0, 4], [0]),
            FaultMechanism::from_unsorted_parity([1, 4], []),
            FaultMechanism::from_unsorted_parity([1, 3], []),
            FaultMechanism::from_unsorted_parity([0, 2], []),
            FaultMechanism::from_unsorted_parity([0, 3], []),
            FaultMechanism::from_unsorted_parity([1, 2], []),
            // Give detector 4 a second child while keeping its degree below detector 0's.
            // Also keep the degree tie at unit zero, so its DFS branches on detector 0.
            FaultMechanism::from_unsorted_parity([0, 1, 4], []),
        ];
        check_parallel_witness_order(
            &mechanisms,
            4,
            &[0, 1, 3, 5],
            &[0, 1, 2, 4],
            &[(1, false), (6, false)],
            true,
        );
    }

    #[test]
    fn adaptive_weight_entry_points_match_sequential() {
        let grid = sparse_grid_mechanisms(4, 9);
        // This four-edge chain has an even kernel: weight three is skipped between two and four.
        let chain = vec![
            FaultMechanism::from_unsorted([10], [0]),
            FaultMechanism::from_unsorted([10, 900], []),
            FaultMechanism::from_unsorted([900, 1000], []),
            FaultMechanism::from_unsorted([1000], []),
        ];
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("test thread pool");
            pool.install(|| {
                for (mechanisms, max_weight, distance, searched_weights) in [
                    (&grid, 8, None, (1..=8).collect::<Vec<_>>()),
                    (&grid, 10, Some(10), (1..=10).collect()),
                    (&chain, 4, Some(4), vec![1, 2, 4]),
                ] {
                    let oracle = ConnectedClusterProblem::new(mechanisms);
                    let target = LogicalTarget::AnyBelow(1);
                    for seeds in [None, Some(&[0][..])] {
                        // The oracle searches every weight, independently of the skip certificate.
                        let expected = (1..=max_weight).find_map(|weight| {
                            let mut search = ConnectedClusterSearch::new(&oracle, weight, target);
                            search.stop_at_first = seeds.is_some();
                            search
                                .run(seeds)
                                .map(|mechanism_indices| FaultDistanceResult {
                                    distance: weight,
                                    mechanism_indices,
                                })
                        });
                        assert_eq!(expected.as_ref().map(|result| result.distance), distance);
                        for threshold in [Duration::ZERO, Duration::MAX] {
                            let mut problem = ConnectedClusterProblem::new(mechanisms);
                            problem.parallel_after = Some(threshold);
                            let actual = if let Some(seeds) = seeds {
                                problem.distance_with_seeds(1, max_weight, seeds)
                            } else {
                                problem.distance(max_weight, target)
                            };
                            assert_eq!(actual, expected);
                            // Both entry points start inline. Zero forces every subsequent
                            // searched weight onto rayon; MAX keeps all of them inline.
                            // The grid skips no weights; the chain's trace must omit weight three.
                            let dispatches: Vec<_> = searched_weights
                                .iter()
                                .enumerate()
                                .map(|(index, &weight)| (weight, index != 0 && threshold.is_zero()))
                                .collect();
                            assert_eq!(
                                *problem
                                    .searched_dispatches
                                    .lock()
                                    .expect("searched dispatches lock"),
                                dispatches,
                                "seeds {seeds:?}, threshold {threshold:?}, threads {threads}"
                            );
                        }
                    }
                }
            });
        }
    }

    fn seeded_search_dems() -> Vec<DetectorErrorModel> {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        let mut rng = SmallRng::seed_from_u64(0xCC00_157A_5EED_0042);
        let mut dems = Vec::new();
        for _ in 0..384 {
            let detector_count = rng.random_range(4..=9);
            let effects: Vec<_> = (0..rng.random_range(6..=11))
                .map(|_| {
                    let detectors = (0..detector_count)
                        .filter(|_| rng.random_bool(0.4))
                        .take(4)
                        // Sparse ids test that dense indexing does not change ordering.
                        .map(|d| 10 + 101 * d)
                        .collect();
                    let outputs = (0..3).filter(|_| rng.random_bool(0.4)).collect();
                    (detectors, outputs)
                })
                .collect();
            dems.push(dem_from_effects(&effects));
        }
        // A length-n open chain has just one nonempty detector-free subset: all n edges.
        // Add a disjoint, nonlogical hyperedge cycle that survives peeling without shortening it.
        for case in 0..128 {
            let length = 5 + case % 3;
            let mut effects = vec![(vec![10], vec![0, 2])];
            for d in 1..length - 1 {
                effects.push((vec![10 + 101 * (d - 1), 10 + 101 * d], vec![]));
            }
            effects.push((vec![10 + 101 * (length - 2)], vec![]));
            let ids = [
                10_000 + case * 4,
                10_001 + case * 4,
                10_002 + case * 4,
                10_003 + case * 4,
            ];
            effects.extend([
                (vec![ids[0], ids[1], ids[2]], vec![]),
                (vec![ids[0], ids[1], ids[3]], vec![]),
                (vec![ids[2], ids[3]], vec![]),
            ]);
            dems.push(dem_from_effects(&effects));
        }
        dems
    }

    /// Enumerate original mechanism-index subsets in weight/lexicographic order. In particular,
    /// `observable_slice` is not an oracle for witnesses: it merges and renumbers mechanisms.
    fn brute_observable_distance(
        mechanisms: &[FaultMechanism],
        observable: u32,
        max_weight: usize,
    ) -> Option<FaultDistanceResult> {
        for weight in 1..=max_weight.min(mechanisms.len()) {
            let mut indices: Vec<_> = (0..weight).collect();
            loop {
                let effect = indices.iter().fold(FaultMechanism::new(), |effect, &m| {
                    effect.xor(&mechanisms[m])
                });
                if effect.detectors.is_empty() && effect.dem_outputs.contains(&observable) {
                    return Some(FaultDistanceResult {
                        distance: weight,
                        mechanism_indices: indices,
                    });
                }
                let Some(position) = (0..weight)
                    .rev()
                    .find(|&p| indices[p] < mechanisms.len() - weight + p)
                else {
                    break;
                };
                indices[position] += 1;
                for next in position + 1..weight {
                    indices[next] = indices[next - 1] + 1;
                }
            }
        }
        None
    }

    #[test]
    fn even_repairs_preserve_seeded_witnesses() {
        let mut on_nodes = 0;
        let mut off_nodes = 0;
        let mut even_prunes = 0;
        let mut new_child_flags = 0;
        for (case, dem) in seeded_search_dems().iter().enumerate() {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                for weight in 1..=7.min(mechanisms.len()) {
                    let mut on = ConnectedClusterSearch::new(&problem, weight, target);
                    let mut off = ConnectedClusterSearch::new(&problem, weight, target);
                    off.even_repairs = false;
                    assert_eq!(on.run(None), off.run(None), "case {case}, weight {weight}");
                    on_nodes += on.stats.nodes;
                    off_nodes += off.stats.nodes;
                    even_prunes += on.stats.even;
                    new_child_flags += on.stats.even_children;
                    assert!(on.loads.iter().all(|&load| load == 0));
                    assert_eq!(on.loads_touched, [] as [usize; 0]);
                }
            }
            assert_eq!(
                problem.distance(7, LogicalTarget::AnyBelow(3)),
                exhaustive_fault_distance(dem, 7),
                "case {case}"
            );
            assert_eq!(
                problem.distance(7, LogicalTarget::Observable(1)),
                brute_observable_distance(&mechanisms, 1, 7),
                "case {case}"
            );
        }
        println!(
            "even repairs: nodes on={on_nodes}, off={off_nodes}, even prunes={even_prunes}, new child flags={new_child_flags}"
        );
        assert!(even_prunes > 0);
        assert!(new_child_flags > 0);
        assert!(on_nodes < off_nodes);
    }

    #[test]
    fn packing_stamp_wraparound_discards_stale_marks() {
        let mechanisms = [
            FaultMechanism::from_unsorted([0], []),
            FaultMechanism::from_unsorted([0], []),
            FaultMechanism::from_unsorted([1], []),
            FaultMechanism::from_unsorted([1], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        search.ordered_detectors = vec![0];
        assert!(!search.packing_impossible(1));
        assert_eq!(search.packing_stamp, 1);
        assert_eq!(search.packing_marks, [1, 1, 0, 0]);

        // Both disjoint rows must count. Stale stamp-1 marks would skip row 0 after wrapping,
        // incorrectly accepting a one-mechanism budget for this two-mechanism cover.
        search.packing_stamp = u32::MAX;
        search.ordered_detectors = vec![0, 1];
        let mut fresh = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        fresh.ordered_detectors = vec![0, 1];
        let expected = fresh.packing_impossible(1);
        assert!(expected);
        assert_eq!(search.packing_impossible(1), expected);
        assert_eq!(search.packing_stamp, 1);
        assert_eq!(search.packing_impossible(1), expected);
        assert_eq!(search.packing_stamp, 2);
    }

    #[test]
    fn even_repairs_reject_unsatisfied_checks() {
        // The only available column closes both rows. Treating either unsatisfied row as
        // a satisfied repair would raise the total to 3 and incorrectly reject budget 1.
        let mechanisms = [
            FaultMechanism::from_unsorted([0, 1], []),
            FaultMechanism::from_unsorted([0, 1], [0]),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        search.set_available(1, false);
        search.set_unsatisfied(&[0, 1]);
        search.ordered_detectors = vec![0, 1];
        let total = search.weighted_total();
        assert_eq!(total, 2);
        assert_eq!(search.loads, [2, 0]);
        assert_eq!(search.even_repair_total(1, total), 2);
        assert_eq!(search.loads, [2, 0]);
        search.clear_loads();
        assert_eq!(search.loads, [0, 0]);
    }

    #[test]
    fn even_repairs_keep_success_and_rollback_failed_attempts() {
        // Unsatisfied rows 0,1,2 form a triangle on a,b,c. The weighted pass counts each
        // once: A=3=2b-1 and loads a=b=c=2. Satisfied rows 3={a,d}, 4={b,e}, 5={a,c}
        // let row 0 succeed, then block rows 1 and 2 specifically at the fits test for c.
        let mechanisms = [
            FaultMechanism::from_unsorted([0, 2, 3, 5], []), // a
            FaultMechanism::from_unsorted([0, 1, 4], []),    // b
            FaultMechanism::from_unsorted([1, 2, 5], []),    // c
            FaultMechanism::from_unsorted([3], []),          // d: touched only by repairs
            FaultMechanism::from_unsorted([4], []),          // e: touched only by repairs
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 3, LogicalTarget::AnyBelow(1));
        search.available.fill(true);
        search.set_unsatisfied(&[0, 1, 2]);
        search.ordered_detectors = vec![0, 1, 2];
        search.even_attempts = Some(Vec::new());
        let total = search.weighted_total();
        assert_eq!(total, 3);
        assert_eq!(search.loads, [2, 2, 2, 0, 0]);
        assert_eq!(search.loads_touched, [0, 1, 2]);
        let total = search.even_repair_total(2, total);
        assert_eq!(total, 4); // Equality does not prune: both later attempts must still run.
        let attempts = search.even_attempts.as_ref().unwrap();
        assert_eq!(attempts.len(), 3);
        assert_eq!(attempts[0], (4, vec![2, 2, 2, 1, 1]));
        assert_eq!(attempts[1], attempts[0]);
        assert_eq!(attempts[2], attempts[0]);
        assert_eq!(search.loads, [2, 2, 2, 1, 1]);
        search.clear_loads();
        assert_eq!(search.loads, [0; 5]);
        assert_eq!(search.loads_touched, [] as [usize; 0]);
        // The caller must also keep equality, freeze child flags, and clear repaired loads.
        search.cluster.push(0);
        search.available_counts = problem.incidence.iter().map(Vec::len).collect();
        assert!(search.prepare_children(0, 2));
        assert_eq!(search.stats.even, 0);
        assert_eq!(search.loads, [0; 5]);
        assert_eq!(search.loads_touched, [] as [usize; 0]);
    }

    #[test]
    fn even_repair_cap_preserves_loads_and_attempt_traces() {
        for count in [EVEN_REPAIR_CAP, EVEN_REPAIR_CAP + 1] {
            // Rows 0 and 1 contain all core mechanisms. Row 2 also contains a spare with
            // load zero. Each core has its own satisfied row with a fresh repair partner.
            // The weighted pass gives both rows weight 1: total=2, every core load=2.
            let mut mechanisms: Vec<_> = (0..count)
                .map(|m| {
                    FaultMechanism::from_unsorted([0, 1, 2, u32::try_from(3 + m).unwrap()], [])
                })
                .collect();
            mechanisms.extend(
                (0..count)
                    .map(|m| FaultMechanism::from_unsorted([u32::try_from(3 + m).unwrap()], [])),
            );
            mechanisms.push(FaultMechanism::from_unsorted([2], []));
            let problem = ConnectedClusterProblem::new(&mechanisms);
            let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
            search.set_unsatisfied(&[0, 1, 2]);
            search.ordered_detectors = vec![0, 1, 2];
            search.even_attempts = Some(Vec::new());
            let total = search.weighted_total();
            let mut expected_loads = vec![0; mechanisms.len()];
            expected_loads[..count].fill(2);
            assert_eq!(total, 2);
            assert_eq!(search.loads, expected_loads);
            assert_eq!(search.loads_touched, (0..count).collect::<Vec<_>>());

            // At the cap, row 0 succeeds: repair each core back to 2 and its partner to 1.
            // Total=3 exceeds 2b, so stop. Above the cap, all three attempts fail and leave
            // total=2 and loads unchanged. The old row-2 attempt touched the spare then
            // rolled it back to zero; skipping those writes must have the same clear effect.
            let (expected_total, attempts) = if count == EVEN_REPAIR_CAP {
                expected_loads[count..2 * count].fill(1);
                (3, 1)
            } else {
                (2, 3)
            };
            assert_eq!(search.even_repair_total(1, total), expected_total);
            assert_eq!(search.loads, expected_loads);
            assert_eq!(
                search.even_attempts.as_ref().unwrap(),
                &vec![(expected_total, expected_loads); attempts]
            );
            search.clear_loads();
            assert_eq!(search.loads, vec![0; mechanisms.len()]);
            assert_eq!(search.loads_touched, [] as [usize; 0]);
        }
    }

    #[test]
    fn even_kernel_matches_exhaustive_kernel_parity() {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        assert!(even_kernel(1, &[vec![0], vec![0], vec![0], vec![0]])); // [[4,2,2]] X check
        assert!(!even_kernel(2, &[vec![0], vec![0, 1], vec![1]]));
        assert!(!even_kernel(1, &[vec![]]));
        assert!(even_kernel(0, &[]));
        // Exercise packed-word boundaries, including the largest permitted dense index.
        assert!(even_kernel(
            4096,
            &[vec![0, 63, 64, 4095], vec![0, 63, 64, 4095]]
        ));
        assert!(!even_kernel(65, &[vec![0], vec![0, 64], vec![64]]));
        let mut rng = SmallRng::seed_from_u64(0xE7E0_0000_5EED_0042);
        for case in 0..512 {
            let num_detectors = rng.random_range(0..=9);
            let detectors: Vec<Vec<usize>> = (0..rng.random_range(0..=10))
                .map(|_| {
                    (0..num_detectors)
                        .filter(|_| rng.random_bool(0.5))
                        .collect()
                })
                .collect();
            let expected = (0_usize..1 << detectors.len()).all(|mask| {
                if mask.count_ones().is_multiple_of(2) {
                    return true;
                }
                let mut parity = vec![false; num_detectors];
                for (m, incident) in detectors.iter().enumerate() {
                    if mask & (1 << m) != 0 {
                        for &d in incident {
                            parity[d] = !parity[d];
                        }
                    }
                }
                parity.into_iter().any(|bit| bit)
            });
            assert_eq!(
                even_kernel(num_detectors, &detectors),
                expected,
                "case {case}"
            );
        }
    }

    #[test]
    fn even_kernel_skips_odd_levels_lazily() {
        // Four-edge open chain: the smallest even minimum distance that reaches weight 3.
        // Sparse detector 900 must be remapped before elimination.
        let mechanisms = [
            FaultMechanism::from_unsorted([10], [0]),
            FaultMechanism::from_unsorted([10, 900], []),
            FaultMechanism::from_unsorted([900, 1000], []),
            FaultMechanism::from_unsorted([1000], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let target = LogicalTarget::Observable(0);
        assert!(problem.even_kernel.get().is_none());
        assert_eq!(problem.distance(2, target), None);
        assert_eq!(
            *problem
                .searched_weights
                .lock()
                .expect("searched weights lock"),
            [1, 2]
        );
        assert!(problem.even_kernel.get().is_none());
        problem
            .searched_weights
            .lock()
            .expect("searched weights lock")
            .clear();
        let expected = brute_observable_distance(&mechanisms, 0, 4);
        assert_eq!(expected.as_ref().unwrap().distance, 4);
        assert_eq!(problem.distance(4, target), expected);
        assert_eq!(problem.even_kernel.get(), Some(&true));
        assert_eq!(
            *problem
                .searched_weights
                .lock()
                .expect("searched weights lock"),
            [1, 2, 4]
        );
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(&mechanisms, 1, 4, &[0]),
            expected
        );
        let mut skipped_nodes = 0;
        let mut all_nodes = 0;
        for weight in 1..=4 {
            let mut search = ConnectedClusterSearch::new(&problem, weight, target);
            search.run(None);
            all_nodes += search.stats.nodes;
            if problem
                .searched_weights
                .lock()
                .expect("searched weights lock")
                .contains(&weight)
            {
                skipped_nodes += search.stats.nodes;
            }
        }
        println!("kernel parity: nodes skip={skipped_nodes}, all weights={all_nodes}");
        assert!(skipped_nodes < all_nodes);
    }

    #[test]
    fn even_kernel_uses_detectors_only_and_preserves_odd_answers() {
        // Stacking output L0 onto H would incorrectly certify even kernel and skip distance 3.
        let mechanisms = [
            FaultMechanism::from_unsorted([0], [0]),
            FaultMechanism::from_unsorted([0, 1], []),
            FaultMechanism::from_unsorted([1], []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let expected = brute_observable_distance(&mechanisms, 0, 3);
        assert_eq!(expected.as_ref().unwrap().distance, 3);
        assert_eq!(problem.distance(3, LogicalTarget::Observable(0)), expected);
        assert_eq!(
            *problem
                .searched_weights
                .lock()
                .expect("searched weights lock"),
            [1, 2, 3]
        );
        assert_eq!(problem.even_kernel.get(), Some(&false));
        assert_eq!(
            connected_cluster_mechanism_distance_with_seeds(&mechanisms, 1, 3, &[0]),
            expected
        );
    }

    #[test]
    fn even_kernel_cost_gate_and_weight_one() {
        let ids: Vec<_> = (0..=u32::try_from(EVEN_KERNEL_MAX_DETECTORS).unwrap()).collect();
        let mechanisms = [
            FaultMechanism::from_unsorted(ids.clone(), [0]),
            FaultMechanism::from_unsorted(ids, []),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert!(problem.even_kernel.get().is_none());
        assert!(!problem.skip_weight(1));
        assert!(!problem.skip_weight(2));
        assert!(problem.even_kernel.get().is_none());
        assert!(!problem.skip_weight(3));
        assert_eq!(problem.even_kernel.get(), Some(&false));
        assert_eq!(
            problem
                .distance(2, LogicalTarget::Observable(0))
                .unwrap()
                .distance,
            2
        );

        let mechanisms = [FaultMechanism::from_unsorted([], [0])];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        assert_eq!(
            problem
                .distance(3, LogicalTarget::Observable(0))
                .unwrap()
                .distance,
            1
        );
        assert_eq!(
            *problem
                .searched_weights
                .lock()
                .expect("searched weights lock"),
            [1]
        );
        assert!(problem.even_kernel.get().is_none());
    }

    #[test]
    fn connected_cluster_seeded_witnesses_match_exhaustive_and_per_observable() {
        let mut long_distance = 0;
        let mut exhausted = 0;
        for (case, dem) in seeded_search_dems().iter().enumerate() {
            let budget = if case % 2 == 0 { 5 } else { 7 };
            let mechanisms = mechanisms_from_dem(dem);
            let expected = exhaustive_fault_distance(dem, budget);
            assert_eq!(
                connected_cluster_fault_distance(dem, budget),
                expected,
                "case {case}"
            );
            long_distance += usize::from(expected.as_ref().is_some_and(|r| r.distance >= 5));
            exhausted += usize::from(expected.is_none());
            let per_observable = per_observable_fault_distances(dem, budget);
            for (observable, actual) in per_observable.into_iter().enumerate() {
                let observable = u32::try_from(observable).unwrap();
                assert_eq!(
                    actual,
                    brute_observable_distance(&mechanisms, observable, budget),
                    "case {case}, observable {observable}"
                );
            }
        }
        assert!(long_distance >= 64);
        assert!(exhausted >= 32);
    }

    #[test]
    fn connected_cluster_random_runs_visit_each_set_once() {
        for dem in seeded_search_dems().iter().take(64) {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            for weight in 1..=6 {
                for target in [LogicalTarget::AnyBelow(3), LogicalTarget::Observable(1)] {
                    let mut search = ConnectedClusterSearch::new(&problem, weight, target);
                    search.visited = Some(BTreeSet::new());
                    search.run(None);
                }
            }
        }
    }

    #[test]
    fn repeated_dem_targets_cancel_before_all_distance_searches() {
        for (detectors, outputs, expected_distance) in [
            (vec![3, 3], vec![0], Some(1)),
            (vec![3, 3, 3], vec![0, 0, 0], Some(2)),
            (vec![3, 3], vec![0, 0], None),
            (vec![3, 3, 3], vec![0, 0], None),
        ] {
            let dem = dem_from_effects(&[(detectors, outputs), (vec![3], vec![])]);
            let exhaustive = exhaustive_fault_distance(&dem, 2);
            assert_eq!(exhaustive.as_ref().map(|r| r.distance), expected_distance);
            assert_eq!(connected_cluster_fault_distance(&dem, 2), exhaustive);
            assert_eq!(graphlike_fault_distance(&dem).unwrap(), exhaustive);
            assert_eq!(per_observable_fault_distances(&dem, 2), vec![exhaustive]);
            let problem = crate::DistanceProblem::from_dem(&dem);
            let verified_minimum = (1_usize..1 << problem.num_vars())
                .filter_map(|mask| {
                    let witness: Vec<_> = (0..problem.num_vars())
                        .map(|column| mask & (1 << column) != 0)
                        .collect();
                    problem.verify_witness(&witness).ok()
                })
                .min();
            assert_eq!(verified_minimum, expected_distance);
        }
    }

    #[test]
    fn connected_cluster_branches_on_fewest_available_then_lowest_id() {
        // Input detector 900 is dense index 1. It has degree 1 after selecting seed 0,
        // whereas detector 10 has degree 2. Both have degree 1 after excluding mechanism 1.
        let mechanisms = vec![
            FaultMechanism::from_unsorted([10, 900], []),
            FaultMechanism::from_unsorted([10], []),
            FaultMechanism::from_unsorted([10, 900], [0]),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        search.branches = Some(Vec::new());
        assert_eq!(search.run(None), Some(vec![0, 2]));
        assert_eq!(search.branches.unwrap()[0], (vec![0], 1));

        let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        search.set_available(0, false);
        search.toggle(0);
        search.set_available(1, false);
        assert_eq!(search.branch_detector(), Some(0));
        search.set_available(2, false);
        assert_eq!(search.branch_detector(), None);
        assert_eq!(search.stats.zero_available, 1);
    }

    #[test]
    fn branch_detector_breaks_ties_in_unordered_list() {
        let mechanisms = [
            FaultMechanism::from_unsorted([0, 1], []),
            FaultMechanism::from_unsorted([0, 1], [0]),
        ];
        let problem = ConnectedClusterProblem::new(&mechanisms);
        let mut search = ConnectedClusterSearch::new(&problem, 2, LogicalTarget::AnyBelow(1));
        search.set_unsatisfied(&[1, 0]);
        assert_eq!(search.unsatisfied, [1, 0]);
        assert_eq!(search.available_counts, [2, 2]);
        assert_eq!(search.branch_detector(), Some(0));
        assert_unsatisfied_positions(&search);
    }

    #[test]
    fn connected_cluster_pruning_rules_are_exercised() {
        let mut totals = SearchStats::default();
        // Cases 0, 2, 3, and 6 exercise packing/zero, proposed additions, weighted, and degree
        // respectively. Search whole trees so the tests also exercise exclusions and undo.
        for dem in seeded_search_dems().iter().take(8) {
            let mechanisms = mechanisms_from_dem(dem);
            let problem = ConnectedClusterProblem::new(&mechanisms);
            for weight in 2..=5 {
                let mut search =
                    ConnectedClusterSearch::new(&problem, weight, LogicalTarget::AnyBelow(3));
                search.run(None);
                totals.degree += search.stats.degree;
                totals.zero_available += search.stats.zero_available;
                totals.packing += search.stats.packing;
                totals.weighted += search.stats.weighted;
                totals.proposed += search.stats.proposed;
                assert_eq!(search.cluster, [] as [usize; 0]);
                assert_eq!(search.unsatisfied, [] as [usize; 0]);
                assert!(search.unsatisfied_position.iter().all(|&p| p == usize::MAX));
                assert_eq!(search.outputs, [] as [usize; 0]);
                assert_eq!(search.loads_touched, [] as [usize; 0]);
                assert!(search.loads.iter().all(|&load| load == 0));
                for (detector, incident) in problem.incidence.iter().enumerate() {
                    assert_eq!(
                        search.available_counts[detector],
                        incident.iter().filter(|&&m| search.available[m]).count()
                    );
                }
            }
        }
        assert!(totals.degree > 0, "{totals:?}");
        assert!(totals.zero_available > 0, "{totals:?}");
        assert!(totals.packing > 0, "{totals:?}");
        assert!(totals.weighted > 0, "{totals:?}");
        assert!(totals.proposed > 0, "{totals:?}");
    }

    fn dem_from_effects(effects: &[(Vec<u32>, Vec<u32>)]) -> DetectorErrorModel {
        let mut dem = DetectorErrorModel::new();
        let num_observables = effects
            .iter()
            .flat_map(|(_, observables)| observables)
            .map(|&observable| observable as usize + 1)
            .max()
            .unwrap_or(0);
        for observable in 0..num_observables {
            dem.add_observable(DemOutput::new(
                u32::try_from(observable).expect("test observable id fits in u32"),
            ));
        }
        for (detectors, observables) in effects {
            dem.add_direct_contribution(
                FaultMechanism::from_unsorted(
                    detectors.iter().copied(),
                    observables.iter().copied(),
                ),
                0.01,
            );
        }
        dem
    }

    /// Independent decoder-existence oracle: enumerate fault sets, including the empty set,
    /// and require each detector pattern to determine the entire observable pattern. Work
    /// from the input effects, not the DEM's normalized mechanisms or its XOR implementation.
    fn decoder_exists(effects: &[(Vec<u32>, Vec<u32>)], max_faults: usize) -> bool {
        assert!(effects.len() < usize::BITS as usize);
        let mut decoder = BTreeMap::new();
        for mask in 0_usize..1 << effects.len() {
            if mask.count_ones() as usize > max_faults {
                continue;
            }
            let mut detectors = BTreeSet::new();
            let mut observables = BTreeSet::new();
            for (index, (detector_ids, observable_ids)) in effects.iter().enumerate() {
                if mask & (1 << index) == 0 {
                    continue;
                }
                for &detector in detector_ids {
                    if !detectors.insert(detector) {
                        detectors.remove(&detector);
                    }
                }
                for &observable in observable_ids {
                    if !observables.insert(observable) {
                        observables.remove(&observable);
                    }
                }
            }
            if let Some(previous) = decoder.insert(detectors, observables.clone())
                && previous != observables
            {
                return false;
            }
        }
        true
    }

    fn assert_decoder_existence_matches_searches(
        effects: &[(Vec<u32>, Vec<u32>)],
        max_faults: usize,
    ) {
        let expected = decoder_exists(effects, max_faults);
        let dem = dem_from_effects(effects);
        let bound = 2 * max_faults;
        let problem = crate::DistanceProblem::from_dem(&dem);
        let certified = crate::certified_distance(&problem, bound).unwrap();
        let exhaustive = exhaustive_fault_distance(&dem, bound);
        let connected = connected_cluster_fault_distance(&dem, bound);
        for (method, correctable) in [
            ("exhaustive", exhaustive.is_none()),
            ("connected cluster", connected.is_none()),
            ("SAT", certified.is_none()),
        ] {
            assert_eq!(
                correctable, expected,
                "{method}: t={max_faults}, effects={effects:?}"
            );
        }
        if let Ok(graphlike) = graphlike_fault_distance(&dem) {
            assert_eq!(
                graphlike.is_none_or(|result| result.distance > bound),
                expected,
                "graphlike: t={max_faults}, effects={effects:?}"
            );
        }
        if let Some(result) = certified {
            assert_eq!(problem.verify_witness(&result.witness), Ok(result.distance));
        }
    }

    #[test]
    fn decoder_existence_allows_harmless_degeneracy() {
        let effects = [
            (vec![], vec![]), // Invisible and harmless, including against the empty set.
            (vec![0], vec![0, 1]),
            (vec![0], vec![0, 1]), // Distinct events with identical complete effects.
            (vec![1], vec![]),
        ];
        for max_faults in 0..=effects.len() {
            assert!(decoder_exists(&effects, max_faults));
            assert_decoder_existence_matches_searches(&effects, max_faults);
        }
        assert!(decoder_exists(&[], 1));
        assert_decoder_existence_matches_searches(&[], 1);
        // A nonempty model with no declared observables is also harmless.
        assert_decoder_existence_matches_searches(&[(vec![0], vec![])], 1);
    }

    #[test]
    fn decoder_existence_includes_no_faults_and_distinguishes_observable_vectors() {
        for effects in [
            vec![(vec![], vec![0])], // Collides with the no-fault configuration.
            vec![(vec![0], vec![0]), (vec![0], vec![1])], // Both logical vectors nonzero.
            vec![(vec![0, 1, 2], vec![0]), (vec![0, 1, 2], vec![1])], // Hyperedges.
        ] {
            assert!(decoder_exists(&effects, 0));
            assert!(!decoder_exists(&effects, 1));
            for max_faults in 0..=2 {
                assert_decoder_existence_matches_searches(&effects, max_faults);
            }
        }
    }

    #[test]
    fn decoder_existence_changes_at_twice_the_fault_budget() {
        // Repetition chains have exactly one nonempty detector-free set: all d events.
        // Test d=2t and d=2t+1 for both one- and two-fault correction.
        for max_faults in 1..=2 {
            for distance in [2 * max_faults, 2 * max_faults + 1] {
                let effects: Vec<_> = (0..distance)
                    .map(|index| {
                        let detectors = (0..distance - 1)
                            .filter(|&check| index == check || index == check + 1)
                            .map(|check| u32::try_from(check).unwrap())
                            .collect();
                        let observables = if index == 0 { vec![0] } else { vec![] };
                        (detectors, observables)
                    })
                    .collect();
                assert_eq!(
                    decoder_exists(&effects, max_faults),
                    distance > 2 * max_faults
                );
                assert_decoder_existence_matches_searches(&effects, max_faults);
            }
        }
    }

    fn observable_slice(dem: &DetectorErrorModel, observable: u32) -> DetectorErrorModel {
        let (mechanisms, _coordinates) = dem.to_mechanisms();
        let mut sliced = DetectorErrorModel::new();
        sliced.add_observable(DemOutput::new(0));
        for (probability, detectors, observables) in mechanisms {
            let outputs = observables
                .binary_search(&observable)
                .is_ok()
                .then_some(0)
                .into_iter();
            sliced.add_direct_contribution(
                FaultMechanism::from_unsorted(detectors, outputs),
                probability,
            );
        }
        sliced
    }

    #[test]
    fn per_observable_distances_differ_and_minimize_to_overall() {
        let dem = dem_from_effects(&[
            (vec![0, 1], vec![0]),
            (vec![0], vec![]),
            (vec![1], vec![]),
            (vec![2], vec![1]),
            (vec![2], vec![]),
        ]);

        let per_observable = per_observable_fault_distances(&dem, 3);
        assert_eq!(
            per_observable,
            vec![
                Some(FaultDistanceResult {
                    distance: 3,
                    mechanism_indices: vec![0, 1, 2],
                }),
                Some(FaultDistanceResult {
                    distance: 2,
                    mechanism_indices: vec![3, 4],
                }),
            ]
        );
        assert_eq!(
            connected_cluster_fault_distance(&dem, 3),
            per_observable
                .into_iter()
                .flatten()
                .min_by_key(|result| result.distance)
        );

        for observable in 0..2 {
            let sliced = observable_slice(&dem, observable);
            assert_eq!(
                per_observable_fault_distances(&sliced, 3)[0],
                exhaustive_fault_distance(&sliced, 3),
            );
        }
    }

    #[test]
    fn distance_one_detector_free_mechanism() {
        let dem = dem_from_effects(&[(vec![], vec![0])]);
        let expected = FaultDistanceResult {
            distance: 1,
            mechanism_indices: vec![0],
        };

        assert_eq!(graphlike_fault_distance(&dem), Ok(Some(expected.clone())));
        assert_eq!(exhaustive_fault_distance(&dem, 1), Some(expected.clone()));
        assert_eq!(connected_cluster_fault_distance(&dem, 1), Some(expected));
    }

    #[test]
    fn repetition_code_triad_has_distance_three_and_same_witness() {
        let dem = dem_from_effects(&[(vec![0, 1], vec![0]), (vec![0], vec![]), (vec![1], vec![])]);
        let expected = FaultDistanceResult {
            distance: 3,
            mechanism_indices: vec![0, 1, 2],
        };

        assert_eq!(graphlike_fault_distance(&dem), Ok(Some(expected.clone())));
        assert_eq!(exhaustive_fault_distance(&dem, 3), Some(expected.clone()));
        assert_eq!(connected_cluster_fault_distance(&dem, 3), Some(expected));
    }

    #[test]
    fn detector_only_cycle_has_distance_three_and_same_witness() {
        // There are no boundary edges. All three mechanisms form the unique detector-free
        // logical cycle: D0 D1 L0 ^ D1 D2 ^ D0 D2 = L0.
        let dem = dem_from_effects(&[
            (vec![0, 1], vec![0]),
            (vec![1, 2], vec![]),
            (vec![0, 2], vec![]),
        ]);
        let expected = FaultDistanceResult {
            distance: 3,
            mechanism_indices: vec![0, 1, 2],
        };

        assert_eq!(graphlike_fault_distance(&dem), Ok(Some(expected.clone())));
        assert_eq!(exhaustive_fault_distance(&dem, 3), Some(expected.clone()));
        assert_eq!(connected_cluster_fault_distance(&dem, 3), Some(expected));
    }

    #[test]
    fn no_undetectable_logical_error_returns_none() {
        let dem = dem_from_effects(&[(vec![0], vec![0]), (vec![1], vec![])]);

        assert_eq!(graphlike_fault_distance(&dem), Ok(None));
        assert_eq!(exhaustive_fault_distance(&dem, 8), None);
        assert_eq!(connected_cluster_fault_distance(&dem, 8), None);
    }

    #[test]
    fn search_budget_below_distance_returns_none() {
        let dem = dem_from_effects(&[(vec![0, 1], vec![0]), (vec![0], vec![]), (vec![1], vec![])]);

        assert_eq!(exhaustive_fault_distance(&dem, 2), None);
        assert_eq!(connected_cluster_fault_distance(&dem, 2), None);
    }

    #[test]
    fn graphlike_rejects_hyperedges_and_exhaustive_uses_them() {
        // The only logical witness is all three mechanisms. It necessarily includes the
        // hyperedge D0 D1 D2 L0, whose detectors cancel against D0 D1 and D2.
        let dem = dem_from_effects(&[
            (vec![0, 1, 2], vec![0]),
            (vec![0, 1], vec![]),
            (vec![2], vec![]),
        ]);

        assert_eq!(
            graphlike_fault_distance(&dem),
            Err(FaultDistanceError::HyperedgesPresent { count: 1 })
        );
        let expected = FaultDistanceResult {
            distance: 3,
            mechanism_indices: vec![0, 1, 2],
        };
        assert_eq!(exhaustive_fault_distance(&dem, 3), Some(expected.clone()));
        assert_eq!(connected_cluster_fault_distance(&dem, 3), Some(expected));
        assert_eq!(exhaustive_fault_distance(&dem, 2), None);
        assert_eq!(connected_cluster_fault_distance(&dem, 2), None);
    }

    #[test]
    fn searches_every_observable() {
        // L0 has no detector-free witness. The two D0 mechanisms cancel their detector and flip
        // L1, so a search restricted to L0 would incorrectly return None.
        let dem = dem_from_effects(&[(vec![1], vec![0]), (vec![0], vec![1]), (vec![0], vec![])]);
        let expected = FaultDistanceResult {
            distance: 2,
            mechanism_indices: vec![0, 1],
        };

        assert_eq!(graphlike_fault_distance(&dem), Ok(Some(expected.clone())));
        assert_eq!(exhaustive_fault_distance(&dem, 3), Some(expected.clone()));
        assert_eq!(connected_cluster_fault_distance(&dem, 3), Some(expected));
    }

    #[test]
    fn all_searches_agree_on_seeded_small_random_dems_with_hyperedges() {
        use rand::rngs::SmallRng;
        use rand::{RngExt, SeedableRng};

        const NUM_CASES: usize = 512;
        const MAX_MECHANISMS: usize = 6;
        const NUM_DETECTORS: u32 = 4;
        const NUM_OBSERVABLES: u32 = 2;

        let mut rng = SmallRng::seed_from_u64(0x000D_157A_11CE_5EED);
        for case_index in 0..NUM_CASES {
            let graphlike_case = case_index % 2 == 0;
            let num_mechanisms = if graphlike_case {
                rng.random_range(0..=MAX_MECHANISMS)
            } else {
                rng.random_range(1..=MAX_MECHANISMS)
            };
            let mut effects = Vec::with_capacity(num_mechanisms);
            for mechanism_index in 0..num_mechanisms {
                let detectors = if !graphlike_case && mechanism_index == 0 {
                    vec![0, 1, 2]
                } else {
                    let detector_limit = if graphlike_case { 2 } else { 4 };
                    let mut detectors = Vec::with_capacity(detector_limit);
                    for detector in 0..NUM_DETECTORS {
                        if detectors.len() < detector_limit && rng.random_bool(0.5) {
                            detectors.push(detector);
                        }
                    }
                    detectors
                };
                let observables = (0..NUM_OBSERVABLES)
                    .filter(|_| rng.random_bool(0.5))
                    .collect();
                effects.push((detectors, observables));
            }

            let dem = dem_from_effects(&effects);
            for max_faults in 0..=MAX_MECHANISMS / 2 {
                assert_decoder_existence_matches_searches(&effects, max_faults);
            }
            let exhaustive = exhaustive_fault_distance(&dem, MAX_MECHANISMS);
            let connected = connected_cluster_fault_distance(&dem, MAX_MECHANISMS);

            assert_eq!(
                connected, exhaustive,
                "general searches differed for seeded case {case_index}: {effects:?}"
            );

            if graphlike_case {
                let graphlike = graphlike_fault_distance(&dem)
                    .expect("the graphlike half of the generator has no hyperedges");
                assert_eq!(
                    graphlike.is_some(),
                    exhaustive.is_some(),
                    "solution existence differed for seeded case {case_index}: {effects:?}"
                );
                assert_eq!(
                    graphlike.as_ref().map(|result| result.distance),
                    exhaustive.as_ref().map(|result| result.distance),
                    "distance differed for seeded case {case_index}: {effects:?}"
                );
            } else {
                assert!(
                    matches!(
                        graphlike_fault_distance(&dem),
                        Err(FaultDistanceError::HyperedgesPresent { .. })
                    ),
                    "hyperedge case {case_index} did not contain a hyperedge: {effects:?}"
                );
            }
        }
    }

    #[test]
    fn peeling_unique_detectors_reaches_a_fixpoint_without_changing_distance() {
        // D0 is initially unique. Peeling its mechanism makes D1 unique, which makes D2 unique.
        // The two D10 mechanisms remain and form the only logical witness.
        let dem = dem_from_effects(&[
            (vec![0, 1], vec![]),
            (vec![1, 2], vec![]),
            (vec![2], vec![]),
            (vec![10], vec![0]),
            (vec![10], vec![]),
        ]);
        let mechanisms = mechanisms_from_dem(&dem);
        let incidence = detector_incidence(&mechanisms);
        let active = peel_unique_detector_mechanisms(&mechanisms, &incidence);

        for (mechanism, &is_active) in mechanisms.iter().zip(&active) {
            assert_eq!(is_active, mechanism.detectors.as_slice() == [10]);
        }

        let exhaustive = exhaustive_fault_distance(&dem, mechanisms.len());
        let connected = connected_cluster_fault_distance(&dem, mechanisms.len());
        assert_eq!(connected, exhaustive);
        let witness = connected.expect("the shared D10 pair is a logical witness");
        assert!(
            witness
                .mechanism_indices
                .iter()
                .all(|&index| { mechanisms[index].detectors.as_slice() == [10] })
        );
    }

    #[test]
    fn peeling_preserves_a_witness_whose_detectors_are_all_shared() {
        let dem = dem_from_effects(&[(vec![0], vec![0]), (vec![0], vec![])]);
        let expected = exhaustive_fault_distance(&dem, 2);

        assert_eq!(
            connected_cluster_fault_distance(&dem, 2),
            expected,
            "both mechanisms sharing D0 must survive peeling"
        );
        assert_eq!(expected.as_ref().map(|result| result.distance), Some(2));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(4)]
    fn neutral_partner_lemma() {
        let count = usize::from(kani::any::<u8>() & 3);
        let mut relations = [0_u8; 3];
        let selected = kani::any::<u8>() & 15;
        let newest = kani::any::<u8>() & 3;
        let bit = 1_u8 << newest;
        kani::assume(selected & bit == 0);
        let mut partners = 0_u8;
        let mut violated = false;
        for relation in &mut relations[..count] {
            *relation = kani::any::<u8>() & 15;
            kani::assume(matches!(relation.count_ones(), 2 | 3));
            kani::assume((*relation & selected).count_ones() < 2);
            if *relation & bit != 0 {
                partners |= *relation & !bit;
            }
            violated |= (*relation & (selected | bit)).count_ones() >= 2;
        }
        assert_eq!(partners & selected != 0, violated);
    }

    const RULE_MECHANISMS: usize = 3;

    /// Incidence matrices on up to three mechanisms and three detectors, including empty columns.
    /// Keep even isolated detector rows: arbitrary U and availability are stronger than the
    /// reachable search states. Peeling is not part of these local bound contracts.
    fn rule_problem(
        mechanisms: &[FaultMechanism],
        num_detectors: usize,
    ) -> ConnectedClusterProblem<'_> {
        assert!(mechanisms.len() <= 3 && num_detectors <= 3);
        let mut incidence: Vec<_> = (0..num_detectors)
            .map(|_| Vec::with_capacity(mechanisms.len()))
            .collect();
        let mut detectors = Vec::with_capacity(mechanisms.len());
        let mut max_degree = 0;
        for (m, mechanism) in mechanisms.iter().enumerate() {
            let mut column = Vec::with_capacity(num_detectors);
            for &d in &mechanism.detectors {
                let d = usize::try_from(d).expect("small detector id");
                incidence[d].push(m);
                column.push(d);
            }
            max_degree = max_degree.max(column.len());
            detectors.push(column);
        }
        ConnectedClusterProblem {
            mechanisms,
            incidence,
            detectors,
            outputs: vec![Vec::new(); mechanisms.len()],
            output_ids: Vec::new(),
            active: vec![true; mechanisms.len()],
            max_degree,
            even_kernel: OnceLock::new(),
            relations: OnceLock::new(),
        }
    }

    /// Canonical subsets of three detector ids, including empty. Outputs are irrelevant
    /// to these cover bounds; normalization itself is outside these contracts.
    fn mechanism_from_mask(detectors: u8) -> FaultMechanism {
        assert!(detectors < 8);
        let mut mechanism = FaultMechanism::from_unsorted_parity([], []);
        mechanism.detectors = match detectors {
            0 => smallvec::SmallVec::from_buf_and_len([0, 0, 0, 0], 0),
            1 => smallvec::SmallVec::from_buf_and_len([0, 0, 0, 0], 1),
            2 => smallvec::SmallVec::from_buf_and_len([1, 0, 0, 0], 1),
            3 => smallvec::SmallVec::from_buf_and_len([0, 1, 0, 0], 2),
            4 => smallvec::SmallVec::from_buf_and_len([2, 0, 0, 0], 1),
            5 => smallvec::SmallVec::from_buf_and_len([0, 2, 0, 0], 2),
            6 => smallvec::SmallVec::from_buf_and_len([1, 2, 0, 0], 2),
            _ => smallvec::SmallVec::from_buf_and_len([0, 1, 2, 0], 3),
        };
        mechanism
    }

    fn any_mechanisms(count: usize, num_detectors: u32) -> Vec<FaultMechanism> {
        assert!(count <= 3 && num_detectors <= 3);
        let mut mechanisms = Vec::with_capacity(count);
        for _ in 0..count {
            let detectors = kani::any::<u8>() & ((1 << num_detectors) - 1);
            mechanisms.push(mechanism_from_mask(detectors));
        }
        mechanisms
    }

    fn initial_rule_state<'a>(
        problem: &'a ConnectedClusterProblem<'a>,
    ) -> ConnectedClusterSearch<'a> {
        // These arbitrary U/availability states need not be reachable from a root. Initialize
        // the real search directly, with fixed scratch capacities, to avoid symbolic allocator
        // sizes. No pruning calculation is reproduced here; all active columns start available.
        ConnectedClusterSearch {
            problem,
            logical_target: LogicalTarget::AnyBelow(0),
            target_weight: problem.mechanisms.len() + 1,
            stop_at_first: false,
            best: None,
            prefix_bound: 0,
            cancellation: None,
            cluster: Vec::with_capacity(problem.mechanisms.len() + 1),
            relations: None,
            selected: vec![false; problem.mechanisms.len()],
            unsatisfied: Vec::with_capacity(problem.incidence.len()),
            unsatisfied_position: vec![usize::MAX; problem.incidence.len()],
            outputs: Vec::new(),
            available: vec![true; problem.mechanisms.len()],
            available_counts: problem.incidence.iter().map(Vec::len).collect(),
            ordered_detectors: Vec::with_capacity(problem.incidence.len()),
            packing_marks: vec![0; problem.mechanisms.len()],
            packing_stamp: 0,
            loads: vec![0; problem.mechanisms.len()],
            loads_touched: Vec::with_capacity(problem.mechanisms.len()),
            load_changes: Vec::new(),
            overloaded: Vec::new(),
            children: (0..problem.mechanisms.len())
                .map(|_| Vec::with_capacity(problem.mechanisms.len()))
                .collect(),
        }
    }

    fn rule_state<'a>(problem: &'a ConnectedClusterProblem<'a>) -> ConnectedClusterSearch<'a> {
        let mut search = initial_rule_state(problem);
        for m in 0..problem.mechanisms.len() {
            if kani::any() {
                search.set_available(m, false);
            }
        }
        let mut unsatisfied = Vec::with_capacity(problem.incidence.len());
        for d in 0..problem.incidence.len() {
            if kani::any() {
                unsatisfied.push(d);
            }
        }
        search.set_unsatisfied(&unsatisfied);
        // Model a nonempty prefix as in extend. These two bounds do not read its contents;
        // U and availability above remain independently symbolic.
        search.cluster.push(0);
        search.selected[0] = true;
        search
    }

    fn any_budget(mechanism_count: usize) -> usize {
        let budget = usize::from(kani::any::<u8>() & 3);
        kani::assume(budget <= mechanism_count);
        budget
    }

    /// Independent set-cover oracle: enumerate every available subset within the budget.
    /// A required child restricts the oracle to completions that contain that child.
    fn assert_no_cover(
        search: &ConnectedClusterSearch<'_>,
        budget: usize,
        required: Option<usize>,
    ) {
        let detectors = detector_masks(search.problem.mechanisms);
        let mut available = 0_u8;
        let mut unsatisfied = 0_u8;
        for m in 0..search.problem.mechanisms.len() {
            if search.available[m] {
                available |= 1 << m;
            }
        }
        for &d in &search.unsatisfied {
            unsatisfied |= 1 << d;
        }
        for high in 0_u8..2 {
            for middle in 0_u8..2 {
                for low in 0_u8..2 {
                    let mask = high * 4 + middle * 2 + low;
                    if usize::try_from(mask.count_ones()).expect("small subset") > budget
                        || mask & available != mask
                        || required.is_some_and(|m| mask & (1 << m) == 0)
                    {
                        continue;
                    }
                    let mut hit = 0;
                    for (m, &column) in detectors
                        .iter()
                        .enumerate()
                        .take(search.problem.mechanisms.len())
                    {
                        if mask & (1 << m) != 0 {
                            hit |= column;
                        }
                    }
                    assert!(hit & unsatisfied != unsatisfied);
                }
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn degree_bound_preserves_covers() {
        let mechanisms = any_mechanisms(RULE_MECHANISMS, 3);
        let problem = rule_problem(&mechanisms, 3);
        let search = rule_state(&problem);
        let budget = any_budget(mechanisms.len());
        if search.degree_impossible(budget) {
            assert_no_cover(&search, budget, None);
        }
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn zero_available_degree_preserves_covers() {
        let mechanisms = any_mechanisms(RULE_MECHANISMS, 3);
        let problem = rule_problem(&mechanisms, 3);
        let mut search = rule_state(&problem);
        let budget = any_budget(mechanisms.len());
        // An empty U is success, not a zero-degree prune (extend checks it first).
        if !search.unsatisfied.is_empty() && search.branch_detector().is_none() {
            assert_no_cover(&search, budget, None);
        }
    }

    /// Encode original incidence directly, without any search helper.
    fn detector_masks(mechanisms: &[FaultMechanism]) -> [u8; 3] {
        assert!(mechanisms.len() <= 3);
        let mut detectors = [0; 3];
        for (m, mechanism) in mechanisms.iter().enumerate() {
            for &d in &mechanism.detectors {
                detectors[m] |= 1 << d;
            }
        }
        detectors
    }

    fn check_indexed_toggle(list: &mut Vec<usize>, positions: &mut [usize; 3], id: usize) {
        ConnectedClusterSearch::toggle_indexed(list, positions, id);
        assert!(list.len() <= positions.len());
        // A symbolic query covers every detector id and every occupied list slot.
        let query = usize::from(kani::any::<u8>() & 3);
        kani::assume(query < positions.len());
        if query < list.len() {
            assert_eq!(positions[list[query]], query);
        }
        if positions[query] != usize::MAX {
            assert_eq!(list[positions[query]], query);
        }
    }

    fn check_indexed_sequence(sequence: &[u8]) {
        // Reserve for every forward/undo call so symbolic execution needs no reallocation.
        let mut list = Vec::with_capacity(6);
        let mut positions = [usize::MAX; 3];
        for &id in sequence {
            check_indexed_toggle(&mut list, &mut positions, usize::from(id));
        }
        for &id in sequence.iter().rev() {
            check_indexed_toggle(&mut list, &mut positions, usize::from(id));
        }
        assert_eq!(list, [] as [usize; 0]);
        assert!(positions.iter().all(|&p| p == usize::MAX));
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn toggle_indexed_preserves_positions_and_undo() {
        let sequence: [u8; 2] = kani::any();
        for &id in &sequence {
            kani::assume(id < 3);
        }
        check_indexed_sequence(&sequence);
        // Also cover removal from a non-tail slot and undoing that permutation, including
        // swaps into the first and middle slots of a three-element list.
        check_indexed_sequence(&[0, 1, 0]);
        check_indexed_sequence(&[0, 1, 2, 0]);
        check_indexed_sequence(&[0, 1, 2, 1]);
    }

    /// Full usize id domain, including ids absent from the original list and usize::MAX.
    fn check_toggle(len: usize) {
        let values: [usize; 4] = kani::any();
        let mut original = values.to_vec();
        original.truncate(len);
        kani::assume(original.windows(2).all(|p| p[0] < p[1]));
        let id: usize = kani::any();
        let mut parity = Vec::with_capacity(5);
        parity.extend_from_slice(&values);
        parity.truncate(len);
        ConnectedClusterSearch::toggle_sorted(&mut parity, id);
        assert!(parity.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(parity.contains(&id), !original.contains(&id));
        // A symbolic query proves membership equivalence for every other usize, not only
        // values present in either list.
        let query: usize = kani::any();
        assert_eq!(
            parity.contains(&query),
            original.contains(&query) ^ (query == id)
        );
        ConnectedClusterSearch::toggle_sorted(&mut parity, id);
        assert_eq!(parity.len(), original.len());
        for (actual, expected) in parity.iter().zip(&original) {
            assert_eq!(actual, expected);
        }
    }

    macro_rules! toggle_proof {
        ($name:ident, $len:expr) => {
            #[kani::proof]
            #[kani::unwind(6)]
            fn $name() {
                check_toggle($len);
            }
        };
    }
    toggle_proof!(toggle_sorted_has_exact_undo_0, 0);
    toggle_proof!(toggle_sorted_has_exact_undo_1, 1);
    toggle_proof!(toggle_sorted_has_exact_undo_2, 2);
    toggle_proof!(toggle_sorted_has_exact_undo_3, 3);
    toggle_proof!(toggle_sorted_has_exact_undo_4, 4);
}
