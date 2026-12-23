// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under
// the License.

//! Prepared feasibility and deterministic fallback explanations for independent binary DEMs.
//!
//! This is not a maximum-likelihood decoder. It selects a probability-ordered
//! independent column basis, then solves in that basis. An explanation certifies
//! only consistency with the supplied DEM, not with the underlying circuit.

use crate::{DecoderError, check_syndrome_length, dem::SparseDem, obs_mask::ObsMask};

#[derive(Clone, Debug)]
struct Column {
    detectors: Vec<u64>,
    mechanisms: Vec<u64>,
}

/// A syndrome-consistent DEM fault explanation, not a data-qubit Pauli correction.
#[derive(Clone, Debug, PartialEq)]
pub struct FeasibleExplanation {
    /// Original DEM mechanism indices whose effects XOR to the syndrome.
    pub mechanisms: Vec<usize>,
    /// Observable effects of exactly those mechanisms.
    pub observables: ObsMask,
}

/// Cached GF(2) basis reusable across decoders and worker threads.
///
/// Start from the independent modal fault assignment (p > 1/2 is on), then
/// prefer toggle columns with larger min(p, 1-p), breaking ties by original
/// index. p=0 and p=1 are fixed, not available basis columns. Correlated `^`
/// components in one DEM mechanism remain one joint column. Categorical
/// outcomes cannot be treated as independent columns and are not accepted here.
#[derive(Clone, Debug)]
pub struct DemFeasibility {
    dem: SparseDem,
    basis: Vec<Option<Column>>,
    baseline: Vec<u64>,
    baseline_syndrome: Vec<u64>,
}

fn toggle(words: &mut [u64], index: usize) {
    words[index / 64] ^= 1 << (index % 64);
}
fn xor(left: &mut [u64], right: &[u64]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left ^= right;
    }
}
fn pivot(words: &[u64]) -> Option<usize> {
    words
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, &word)| (word != 0).then(|| i * 64 + 63 - word.leading_zeros() as usize))
}

impl DemFeasibility {
    /// Prepare and validate a binary DEM, retaining original mechanism indices.
    ///
    /// # Errors
    /// Rejects non-finite/out-of-range probabilities or out-of-range targets.
    pub fn new(dem: &SparseDem) -> Result<Self, DecoderError> {
        let detector_words = dem.num_detectors.div_ceil(64);
        let mechanism_words = dem.mechanisms.len().div_ceil(64);
        let mut result = Self {
            dem: dem.clone(),
            basis: vec![None; dem.num_detectors],
            baseline: vec![0; mechanism_words],
            baseline_syndrome: vec![0; detector_words],
        };
        let mut order = Vec::new();
        for (i, (p, detectors, observables)) in dem.mechanisms.iter().enumerate() {
            if !p.is_finite() || !(0.0..=1.0).contains(p) {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "invalid probability for mechanism {i}"
                )));
            }
            if detectors.iter().any(|&d| d as usize >= dem.num_detectors)
                || observables
                    .iter()
                    .any(|&l| l as usize >= dem.num_observables)
            {
                return Err(DecoderError::InvalidConfiguration(format!(
                    "out-of-range target in mechanism {i}"
                )));
            }
            if *p > 0.5 {
                toggle(&mut result.baseline, i);
                for &d in detectors {
                    toggle(&mut result.baseline_syndrome, d as usize);
                }
            }
            if *p > 0.0 && *p < 1.0 {
                order.push((i, p.min(1.0 - p)));
            }
        }
        order.sort_by(|(i, p), (j, q)| q.total_cmp(p).then_with(|| i.cmp(j)));
        for (i, _) in order {
            let mut column = Column {
                detectors: vec![0; detector_words],
                mechanisms: vec![0; mechanism_words],
            };
            for &d in &dem.mechanisms[i].1 {
                toggle(&mut column.detectors, d as usize);
            }
            toggle(&mut column.mechanisms, i);
            while let Some(p) = pivot(&column.detectors) {
                if let Some(basis) = &result.basis[p] {
                    xor(&mut column.detectors, &basis.detectors);
                    xor(&mut column.mechanisms, &basis.mechanisms);
                } else {
                    result.basis[p] = Some(column);
                    break;
                }
            }
        }
        Ok(result)
    }

    /// Number of independent probabilistic detector columns.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.basis.iter().filter(|b| b.is_some()).count()
    }

    /// Solve for a verified explanation; `None` proves no explanation exists
    /// under this independent binary DEM, including its deterministic offsets.
    /// Like the trellis engine, nonzero syndrome bytes mean fired detectors.
    ///
    /// # Errors
    /// Rejects dimension mismatches; a failed internal witness check is an error.
    pub fn solve(&self, syndrome: &[u8]) -> Result<Option<FeasibleExplanation>, DecoderError> {
        check_syndrome_length(self.dem.num_detectors, syndrome.len())?;
        let mut residual = self.baseline_syndrome.clone();
        for (d, &bit) in syndrome.iter().enumerate() {
            if bit != 0 {
                toggle(&mut residual, d);
            }
        }
        let mut witness = self.baseline.clone();
        while let Some(p) = pivot(&residual) {
            let Some(basis) = &self.basis[p] else {
                return Ok(None);
            };
            xor(&mut residual, &basis.detectors);
            xor(&mut witness, &basis.mechanisms);
        }
        let mut mechanisms = Vec::new();
        let mut observables = ObsMask::new();
        let mut check = vec![0u8; syndrome.len()];
        for (i, (_, detectors, logicals)) in self.dem.mechanisms.iter().enumerate() {
            if witness[i / 64] & (1 << (i % 64)) != 0 {
                mechanisms.push(i);
                for &d in detectors {
                    check[d as usize] ^= 1;
                }
                for &l in logicals {
                    observables.toggle(l as usize);
                }
            }
        }
        if check
            .iter()
            .zip(syndrome)
            .any(|(&a, &b)| a != u8::from(b != 0))
        {
            return Err(DecoderError::InternalError(
                "DEM feasibility witness failed verification".into(),
            ));
        }
        Ok(Some(FeasibleExplanation {
            mechanisms,
            observables,
        }))
    }
}

/// A violated parity rule, retaining indices for callers that rename detectors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityViolation {
    /// Every fired detector in the first violated rule.
    pub set_detectors: Vec<usize>,
    /// Total number of detectors in that rule.
    pub rule_size: usize,
}

impl ParityViolation {
    /// Describe this violation in the decoder's received syndrome coordinates.
    #[must_use]
    pub fn message(&self) -> String {
        crate::errors::parity_rule_message(&self.set_detectors, self.rule_size)
    }
}

/// Prepared left-null-space rules over the decoder's actual mechanism columns.
#[derive(Clone, Debug, Default)]
pub struct ParityRules {
    untouched: Vec<usize>,
    members: Vec<(usize, usize)>,
    component_rules: Vec<Vec<usize>>,
    rule_sizes: Vec<usize>,
}

fn component_root(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

impl ParityRules {
    /// Build rules after the caller has validated all detector indices.
    /// Repeated detectors within a column cancel in pairs.
    #[must_use]
    pub fn new(
        num_detectors: usize,
        columns: impl IntoIterator<Item = impl IntoIterator<Item = usize>>,
    ) -> Self {
        let mut parent: Vec<_> = (0..num_detectors).collect();
        let mut size = vec![1; num_detectors];
        let mut touched = vec![false; num_detectors];
        let mut boundary = vec![false; num_detectors];
        let mut hyperedges = Vec::new();
        for column in columns {
            let mut column: Vec<_> = column.into_iter().collect();
            column.sort_unstable();
            let mut resolved = Vec::new();
            for d in column {
                if resolved.last() == Some(&d) {
                    resolved.pop();
                } else {
                    resolved.push(d);
                }
            }
            for &d in &resolved {
                touched[d] = true;
            }
            match resolved.as_slice() {
                [] => (),
                &[a] => boundary[a] = true,
                &[a, b] => {
                    let mut a = component_root(&mut parent, a);
                    let mut b = component_root(&mut parent, b);
                    if a != b {
                        if size[a] < size[b] {
                            std::mem::swap(&mut a, &mut b);
                        }
                        parent[b] = a;
                        size[a] += size[b];
                    }
                }
                _ => hyperedges.push(resolved),
            }
        }
        for d in 0..num_detectors {
            // Path halving resolves this node but need not flatten its entire
            // path. Store the returned root for every later component lookup.
            parent[d] = component_root(&mut parent, d);
            let root = parent[d];
            if boundary[d] {
                boundary[root] = true;
            }
        }
        let mut components = vec![None; num_detectors];
        let mut k = 0;
        let mut untouched = Vec::new();
        for d in 0..num_detectors {
            if !touched[d] {
                untouched.push(d);
            } else if !boundary[parent[d]] && components[parent[d]].is_none() {
                components[parent[d]] = Some(k);
                k += 1;
            }
        }
        let mut basis: Vec<Option<Vec<u64>>> = vec![None; k];
        let mut rank = 0;
        for column in hyperedges {
            if rank == k {
                break;
            }
            let mut words = vec![0; k.div_ceil(64)];
            for d in column {
                if let Some(c) = components[parent[d]] {
                    toggle(&mut words, c);
                }
            }
            while let Some(p) = pivot(&words) {
                if let Some(row) = &basis[p] {
                    xor(&mut words, row);
                } else {
                    basis[p] = Some(words);
                    rank += 1;
                    break;
                }
            }
        }
        // Ascending pivots ensure each row is fully reduced before using it
        // to remove its pivot from higher rows.
        for p in 0..k {
            let (lower, higher) = basis.split_at_mut(p + 1);
            if let Some(row) = &lower[p] {
                for other in higher.iter_mut().flatten() {
                    if other[p / 64] & (1 << (p % 64)) != 0 {
                        xor(other, row);
                    }
                }
            }
        }
        let mut component_rules = vec![Vec::new(); k];
        let mut rule_sizes = Vec::new();
        for f in 0..k {
            if basis[f].is_some() {
                continue;
            }
            let rule = rule_sizes.len();
            rule_sizes.push(0);
            component_rules[f].push(rule);
            for (p, row) in basis.iter().enumerate() {
                if row
                    .as_ref()
                    .is_some_and(|row| row[f / 64] & (1 << (f % 64)) != 0)
                {
                    component_rules[p].push(rule);
                }
            }
        }
        let mut members = Vec::new();
        for d in 0..num_detectors {
            if let Some(c) = components[parent[d]]
                && !component_rules[c].is_empty()
            {
                members.push((d, c));
                for &rule in &component_rules[c] {
                    rule_sizes[rule] += 1;
                }
            }
        }
        Self {
            untouched,
            members,
            component_rules,
            rule_sizes,
        }
    }

    /// Sorted detectors touched by no column after repeated targets cancel.
    #[must_use]
    pub fn untouched(&self) -> &[usize] {
        &self.untouched
    }

    /// Whether any touched-detector parity rules need checking.
    #[must_use]
    pub fn has_rules(&self) -> bool {
        !self.rule_sizes.is_empty()
    }

    /// Check only multi-detector rules; callers check untouched detectors first.
    #[must_use]
    pub fn check(&self, is_fired: impl Fn(usize) -> bool) -> Option<ParityViolation> {
        let (rule_size, members) = self.first_violated_rule(&is_fired)?;
        Some(ParityViolation {
            set_detectors: members.filter(|&d| is_fired(d)).collect(),
            rule_size,
        })
    }

    /// Size and all members of the first violated rule, including quiet detectors.
    pub(crate) fn first_violated_rule(
        &self,
        is_fired: impl Fn(usize) -> bool,
    ) -> Option<(usize, impl Iterator<Item = usize> + '_)> {
        if self.rule_sizes.is_empty() {
            return None;
        }
        // Most models have only a few rules. Spill only for larger nullity;
        // gather the diagnostic's detector list only on the failing path.
        let mut odd: smallvec::SmallVec<[bool; 64]> =
            smallvec::smallvec![false; self.rule_sizes.len()];
        for &(d, c) in &self.members {
            if is_fired(d) {
                for &rule in &self.component_rules[c] {
                    odd[rule] ^= true;
                }
            }
        }
        let rule = odd.iter().position(|&odd| odd)?;
        let members = self
            .members
            .iter()
            .filter_map(move |&(d, c)| self.component_rules[c].contains(&rule).then_some(d));
        Some((self.rule_sizes[rule], members))
    }
}
