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

//! K-MWPM using the Lawler / Chegireddy-Hamacher partition of corrections.
//!
//! Based on Mao Lin (Phys. Rev. A 112, 042436, 2025; arXiv:2510.06531).
//! K counts corrections recorded on priority-queue pop, including the root MWPM
//! correction. Nodes retain all ancestor commitments and exclusions. Priority is
//! the exact integer cost, then creation order. Fusion Blossom costs are
//! milliunits rounded down to even integers and floored at 2, using its exact
//! Serial solver. Likelihoods assume ln((1-p)/p) milliunits, as `from_dem`
//! produces (p=0.5 costs 0.002 after flooring). Standard-code graphs use the
//! library's own scaling, so their scores are not probability ratios.
//!
//! The prediction maximises the sum of exp(-weight) for each full logical mask,
//! scaled by the root likelihood. Exact score ties favour the earliest recorded
//! class (and thus favour MWPM). Uniform-weight graphs make K-MWM ineffective,
//! as noted in the paper. Each expansion solves about |R| constrained problems.
//! For K <= 2 the root wins without child solves: its term is 1, the only
//! alternative contributes at most 1, and ties favour the root. For larger K,
//! enumeration stops when the leader exceeds the runner-up by strictly more
//! than (K-r) times the last term, an upper bound on all remaining likelihood. A rounding allowance makes the
//! stop conservative so it never changes the full-list decision.
//!
//! The minimum-weight-cycle child is omitted: a correction is never reached if
//! an optimum on its path is a strict subset of it, differing by a disjoint set
//! with empty boundary, including boundary-to-boundary paths and logical
//! operators. Every correction with no nonempty empty-boundary subset is
//! enumerated; reachability of the others depends on residual order. In
//! particular a nonzero syndrome never explores root plus a logical operator.

use crate::ObservableDecoder;
use crate::correlated_decoder::ConstrainedMatchingDecoder;
use crate::errors::DecoderError;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// Configuration for the K-MWPM decoder.
#[derive(Debug, Clone, Copy)]
pub struct KMwpmConfig {
    /// Number of recorded corrections, including MWPM. Default 10; zero means one.
    pub k: usize,
}

impl Default for KMwpmConfig {
    fn default() -> Self {
        Self { k: 10 }
    }
}

struct TreeNode {
    committed: Vec<usize>,
    excluded: Vec<usize>,
    residual: Vec<usize>,
    cost: u64,
    mask: u64,
}

fn can_stop(leader: f64, runner: f64, remaining: usize, term: f64, k: usize) -> bool {
    // Allow one rounding-error budget per recorded/future addition, scaled
    // by the largest sum; also protect subtraction and multiplication at equality.
    let slack = (k as f64) * f64::EPSILON * leader;
    leader - runner > (remaining as f64) * term + slack
}

type RecordedCorrection = (u64, u64, Vec<usize>);

/// K-MWPM decoder wrapping an exact constrained matching decoder.
pub struct KMwpmDecoder<D: ConstrainedMatchingDecoder> {
    decoder: D,
    config: KMwpmConfig,
}

impl<D: ConstrainedMatchingDecoder> KMwpmDecoder<D> {
    /// Create from an existing decoder.
    ///
    /// # Errors
    /// Rejects unsupported inner solver configurations or graphs before any shot.
    pub fn new(decoder: D, config: KMwpmConfig) -> Result<Self, DecoderError> {
        decoder.check_constrained_support()?;
        Ok(Self { decoder, config })
    }

    fn node(
        &self,
        committed: Vec<usize>,
        excluded: Vec<usize>,
        residual: Vec<usize>,
    ) -> Result<TreeNode, DecoderError> {
        let mut cost = 0u64;
        let mut mask = 0;
        for &edge in committed.iter().chain(&residual) {
            cost = cost
                .checked_add(self.decoder.edge_cost(edge))
                .ok_or_else(|| {
                    DecoderError::DecodingFailed("k-MWPM correction cost overflows u64".to_string())
                })?;
            mask ^= self.decoder.edge_obs_mask(edge);
        }
        Ok(TreeNode {
            committed,
            excluded,
            residual,
            cost,
            mask,
        })
    }

    #[cfg(test)]
    pub(crate) fn recorded_corrections(
        &mut self,
        syndrome: &[u8],
    ) -> Result<Vec<RecordedCorrection>, DecoderError> {
        self.enumerate(syndrome, |_, _| Ok(false))
    }

    fn enumerate(
        &mut self,
        syndrome: &[u8],
        mut stop: impl FnMut(&[RecordedCorrection], usize) -> Result<bool, DecoderError>,
    ) -> Result<Vec<RecordedCorrection>, DecoderError> {
        let (mask, residual) = self.decoder.decode_with_matching(syndrome)?;
        if residual.is_empty() {
            return Ok(vec![(0, mask, vec![])]);
        }
        let root = self.node(vec![], vec![], residual)?;
        let mut queue = BinaryHeap::from([Reverse((root.cost, 0usize))]);
        let mut nodes = vec![Some(root)];
        let mut recorded: Vec<RecordedCorrection> = Vec::new();
        while let Some(Reverse((_, index))) = queue.pop() {
            let node = nodes[index]
                .take()
                .expect("each queued node is popped once");
            if let Some(previous) = recorded.last()
                && node.cost < previous.0
            {
                return Err(DecoderError::DecodingFailed(format!(
                    "inner decoder is not exact: popped correction cost {} is cheaper than the previous recorded cost {}",
                    node.cost, previous.0
                )));
            }
            let mut edges = node.committed.clone();
            edges.extend(&node.residual);
            edges.sort_unstable();
            recorded.push((node.cost, node.mask, edges));
            if recorded.len() >= self.config.k.max(1) || stop(&recorded, self.config.k)? {
                break;
            }
            let mut committed = node.committed;
            for edge in node.residual {
                let mut excluded = node.excluded.clone();
                excluded.push(edge);
                if let Some(residual) = self
                    .decoder
                    .decode_constrained(syndrome, &committed, &excluded)?
                {
                    let child = self.node(committed.clone(), excluded, residual)?;
                    queue.push(Reverse((child.cost, nodes.len())));
                    nodes.push(Some(child));
                }
                committed.push(edge);
            }
        }
        Ok(recorded)
    }
}

impl<D: ConstrainedMatchingDecoder> ObservableDecoder for KMwpmDecoder<D> {
    fn decode_obs(&mut self, syndrome: &[u8]) -> Result<crate::obs_mask::ObsMask, DecoderError> {
        // The root term is 1; one alternative contributes at most 1, and ties
        // favour the root. Thus K <= 2 needs no child solves.
        if self.config.k <= 2 {
            return self
                .decoder
                .decode_with_matching(syndrome)
                .map(|(mask, _)| crate::obs_mask::ObsMask::from_u64(mask));
        }
        let unit = self.decoder.cost_unit();
        let mut scores = BTreeMap::new();
        let recorded = self.enumerate(syndrome, |recorded, k| {
            let (cost, mask, _) = recorded.last().expect("a correction was just recorded");
            let delta = cost.checked_sub(recorded[0].0).ok_or_else(|| {
                DecoderError::DecodingFailed(
                    "child correction cheaper than the root: inner decoder is not exact".into(),
                )
            })?;
            let term = (-(delta as f64) * unit).exp();
            let entry = scores.entry(*mask).or_insert((0.0, recorded.len() - 1));
            entry.0 += term;
            let mut leader: f64 = 0.0;
            let mut runner: f64 = 0.0;
            for &(score, _) in scores.values() {
                if score > leader {
                    runner = leader;
                    leader = score;
                } else {
                    runner = runner.max(score);
                }
            }
            Ok(can_stop(leader, runner, k - recorded.len(), term, k))
        })?;
        // The final record may terminate at K before the stop predicate runs.
        let (cost, mask, _) = recorded.last().expect("the root is always recorded");
        if recorded.len() == self.config.k || recorded[0].2.is_empty() {
            let delta = cost.checked_sub(recorded[0].0).ok_or_else(|| {
                DecoderError::DecodingFailed(
                    "child correction cheaper than the root: inner decoder is not exact".into(),
                )
            })?;
            scores.entry(*mask).or_insert((0.0, recorded.len() - 1)).0 +=
                (-(delta as f64) * unit).exp();
        }
        let mut best = (recorded[0].1, 0.0, usize::MAX);
        for (mask, (score, first)) in scores {
            if score
                .total_cmp(&best.1)
                .then_with(|| best.2.cmp(&first))
                .is_gt()
            {
                best = (mask, score, first);
            }
        }
        Ok(crate::obs_mask::ObsMask::from_u64(best.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::DecoderError;

    /// Trivial decoder: always returns obs=0, no matched edges.
    struct TrivialDecoder {
        num_edges: usize,
    }

    impl crate::correlated_decoder::MatchingDecoder for TrivialDecoder {
        fn decode_with_matching(
            &mut self,
            _syndrome: &[u8],
        ) -> Result<(u64, Vec<usize>), DecoderError> {
            Ok((0, Vec::new()))
        }

        fn decode_with_weights(
            &mut self,
            _syndrome: &[u8],
            _weights: &[f64],
        ) -> Result<(u64, Vec<usize>), DecoderError> {
            Ok((0, Vec::new()))
        }

        fn num_edges(&self) -> usize {
            self.num_edges
        }
    }

    impl crate::correlated_decoder::EdgeTrackingDecoder for TrivialDecoder {
        fn edge_node1(&self, _: usize) -> u32 {
            0
        }

        fn edge_node2(&self, _: usize) -> u32 {
            1
        }

        fn edge_weight(&self, _: usize) -> f64 {
            1.0
        }

        fn edge_obs_mask(&self, _: usize) -> u64 {
            0
        }

        fn num_detectors(&self) -> usize {
            2
        }
    }

    impl ConstrainedMatchingDecoder for TrivialDecoder {
        fn check_constrained_support(&self) -> Result<(), DecoderError> {
            Ok(())
        }
        fn edge_cost(&self, _: usize) -> u64 {
            1000
        }

        fn cost_unit(&self) -> f64 {
            0.001
        }

        fn decode_constrained(
            &mut self,
            _: &[u8],
            _: &[usize],
            _: &[usize],
        ) -> Result<Option<Vec<usize>>, DecoderError> {
            Ok(Some(vec![]))
        }
    }

    #[test]
    fn test_k_mwpm_zero_syndrome() {
        let decoder = TrivialDecoder { num_edges: 2 };
        let mut k_dec = KMwpmDecoder::new(decoder, KMwpmConfig { k: 5 }).unwrap();
        let obs = k_dec.decode_to_observables(&[0, 0]).unwrap();
        assert_eq!(obs, 0);
    }

    #[test]
    fn test_k_mwpm_k1() {
        let decoder = TrivialDecoder { num_edges: 2 };
        let mut k_dec = KMwpmDecoder::new(decoder, KMwpmConfig { k: 1 }).unwrap();
        let obs = k_dec.decode_to_observables(&[0, 0]).unwrap();
        assert_eq!(obs, 0);
    }

    #[derive(Clone)]
    struct Exhaustive {
        edges: Vec<(usize, usize, u64, u64)>,
        unit: f64,
        calls: usize,
        fail_after: Option<usize>,
        suboptimal_child: bool,
    }

    impl Exhaustive {
        fn fixture() -> Self {
            Self {
                edges: vec![
                    (0, 1, 1, 3),
                    (0, 2, 2, 1),
                    (0, 3, 16, 2),
                    (1, 2, 32, 2),
                    (1, 3, 4, 0),
                    (2, 3, 8, 1),
                ],
                unit: 0.03,
                calls: 0,
                fail_after: None,
                suboptimal_child: false,
            }
        }

        fn boundary(&self, edges: &[usize]) -> Vec<u8> {
            let mut syndrome = vec![0; 3];
            for &e in edges {
                let (a, b, _, _) = self.edges[e];
                for v in [a, b] {
                    if v < 3 {
                        syndrome[v] ^= 1;
                    }
                }
            }
            syndrome
        }

        fn corrections(&self, syndrome: &[u8]) -> Vec<RecordedCorrection> {
            let mut results = Vec::new();
            for subset in 0usize..1 << self.edges.len() {
                let edges: Vec<_> = (0..self.edges.len())
                    .filter(|e| subset & (1 << e) != 0)
                    .collect();
                if self.boundary(&edges) == syndrome {
                    let cost = edges.iter().map(|&e| self.edges[e].2).sum();
                    let mask = edges.iter().fold(0, |m, &e| m ^ self.edges[e].3);
                    results.push((cost, mask, edges));
                }
            }
            results.sort_by_key(|result| result.0);
            results
        }
    }

    impl crate::correlated_decoder::MatchingDecoder for Exhaustive {
        fn decode_with_matching(
            &mut self,
            syndrome: &[u8],
        ) -> Result<(u64, Vec<usize>), DecoderError> {
            let (_, mask, edges) = self
                .corrections(syndrome)
                .remove(usize::from(self.fail_after == Some(usize::MAX)));
            Ok((mask, edges))
        }

        fn decode_with_weights(
            &mut self,
            _: &[u8],
            _: &[f64],
        ) -> Result<(u64, Vec<usize>), DecoderError> {
            Err(DecoderError::NotImplemented(
                "test decoder uses exact constraints".into(),
            ))
        }

        fn num_edges(&self) -> usize {
            self.edges.len()
        }
    }

    impl crate::correlated_decoder::EdgeTrackingDecoder for Exhaustive {
        fn edge_node1(&self, e: usize) -> u32 {
            u32::try_from(self.edges[e].0).unwrap()
        }

        fn edge_node2(&self, e: usize) -> u32 {
            u32::try_from(self.edges[e].1).unwrap()
        }

        fn edge_weight(&self, e: usize) -> f64 {
            (self.edges[e].2 as f64) * self.unit
        }

        fn edge_obs_mask(&self, e: usize) -> u64 {
            self.edges[e].3
        }

        fn num_detectors(&self) -> usize {
            3
        }
    }

    impl ConstrainedMatchingDecoder for Exhaustive {
        fn check_constrained_support(&self) -> Result<(), DecoderError> {
            Ok(())
        }
        fn edge_cost(&self, e: usize) -> u64 {
            self.edges[e].2
        }

        fn cost_unit(&self) -> f64 {
            self.unit
        }

        fn decode_constrained(
            &mut self,
            syndrome: &[u8],
            committed: &[usize],
            excluded: &[usize],
        ) -> Result<Option<Vec<usize>>, DecoderError> {
            self.calls += 1;
            if self.fail_after.is_some_and(|limit| self.calls > limit) {
                return Err(DecoderError::DecodingFailed(
                    "injected child failure".into(),
                ));
            }
            let mut seen = std::collections::BTreeSet::new();
            for &e in committed.iter().chain(excluded) {
                if e >= self.edges.len() || !seen.insert(e) {
                    return Err(DecoderError::InvalidEdge(format!(
                        "edge {e}, num_edges {}",
                        self.edges.len()
                    )));
                }
            }
            Ok(self
                .corrections(syndrome)
                .into_iter()
                .filter(|(_, _, edges)| {
                    committed.iter().all(|e| edges.contains(e))
                        && excluded.iter().all(|e| !edges.contains(e))
                })
                .nth(usize::from(self.suboptimal_child && self.calls == 1))
                .map(|(_, _, edges)| {
                    edges
                        .into_iter()
                        .filter(|e| !committed.contains(e))
                        .collect()
                }))
        }
    }

    fn oracle_prediction(recorded: &[RecordedCorrection], unit: f64) -> u64 {
        let mut classes: Vec<(u64, f64)> = Vec::new();
        for (cost, mask, _) in recorded {
            let term = (-((cost - recorded[0].0) as f64) * unit).exp();
            if let Some(entry) = classes.iter_mut().find(|entry| entry.0 == *mask) {
                entry.1 += term;
            } else {
                classes.push((*mask, term));
            }
        }
        let mut winner = classes[0];
        for entry in classes {
            if entry.1 > winner.1 {
                winner = entry;
            }
        }
        winner.0
    }

    #[test]
    fn exhaustive_partition_invariants() {
        let graph = Exhaustive::fixture();
        // Establish the fixture before checking implementation output. These are
        // full optima of independently enumerated constrained subsets.
        let syndrome = [0, 0, 1];
        let all = graph.corrections(&syndrome);
        assert!(all.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(all[0].2, [0, 1, 4]);
        let mut oracle = graph.clone();
        // Root child commits edge 0. Its child must retain that nonzero mask.
        let child = oracle
            .decode_constrained(&syndrome, &[0], &[1])
            .unwrap()
            .unwrap();
        assert_eq!(child, [2, 4, 5]);
        let grandchild = oracle
            .decode_constrained(&syndrome, &[0, 2], &[1, 4])
            .unwrap()
            .unwrap();
        assert_eq!(grandchild, [3]);
        assert_ne!(graph.edges[0].3, 0);
        // Sibling child costs 29, while the grandchild in the exclude-0
        // branch costs 18. Creation order must not become recording order.
        assert_eq!(
            oracle
                .decode_constrained(&syndrome, &[], &[0, 5])
                .unwrap()
                .unwrap(),
            [1, 2]
        );
        let child_cost: u64 = child.iter().chain(&[0]).map(|&e| graph.edges[e].2).sum();
        let sibling_grandchild = oracle
            .decode_constrained(&syndrome, &[], &[0, 5])
            .unwrap()
            .unwrap();
        let grandchild_cost: u64 = sibling_grandchild.iter().map(|&e| graph.edges[e].2).sum();
        assert!(child_cost > grandchild_cost);
        let first_three = vec![all[0].clone(), all[1].clone(), all[2].clone()];
        let vote = (0..2)
            .filter(|bit| {
                first_three
                    .iter()
                    .filter(|(_, m, _)| m & (1 << bit) != 0)
                    .count()
                    > 1
            })
            .fold(0, |m, b| m | (1 << b));
        assert_ne!(vote, oracle_prediction(&first_three, graph.unit));

        for variant in 0..3 {
            let mut graph = graph.clone();
            graph.edges.rotate_left(variant);
            graph.edges.truncate(6 - variant);
            for bits in 1..8 {
                let syndrome: Vec<_> = (0..3).map(|b| u8::from(bits & (1 << b) != 0)).collect();
                let all = graph.corrections(&syndrome);
                assert!(all.windows(2).all(|w| w[0].0 < w[1].0));
                for k in [0, 1, 2, 3, 100] {
                    let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
                    let recorded = decoder.recorded_corrections(&syndrome).unwrap();
                    assert!(recorded.len() <= k.max(1));
                    assert!(recorded.windows(2).all(|w| w[0].0 < w[1].0));
                    let mut seen = std::collections::BTreeSet::new();
                    for correction in &recorded {
                        assert!(
                            all.contains(correction),
                            "invalid cost, mask or syndrome: {correction:?}"
                        );
                        assert!(seen.insert(&correction.2));
                    }
                    let last = recorded.last().unwrap().0;
                    for correction in all.iter().filter(|c| c.0 < last) {
                        let contains_empty_boundary =
                            (1usize..1 << correction.2.len()).any(|subset| {
                                let edges: Vec<_> = correction
                                    .2
                                    .iter()
                                    .enumerate()
                                    .filter(|(i, _)| subset & (1 << i) != 0)
                                    .map(|(_, e)| *e)
                                    .collect();
                                graph.boundary(&edges) == [0, 0, 0]
                            });
                        if !contains_empty_boundary {
                            assert!(recorded.contains(correction));
                        }
                        if !recorded.contains(correction) {
                            assert!(recorded.iter().any(|r| r.2.len() < correction.2.len()
                                && r.2.iter().all(|e| correction.2.contains(e))));
                        }
                    }
                    assert_eq!(
                        decoder.decode_to_observables(&syndrome).unwrap(),
                        oracle_prediction(&recorded, graph.unit)
                    );
                }
            }
        }
    }

    #[test]
    fn equal_cost_tie_favours_root() {
        let graph = Exhaustive {
            edges: vec![(0, 3, 7, 3), (0, 1, 3, 1), (1, 3, 4, 0)],
            unit: 0.1,
            calls: 0,
            fail_after: None,
            suboptimal_child: false,
        };
        let mut decoder = KMwpmDecoder::new(graph, KMwpmConfig { k: 2 }).unwrap();
        let recorded = decoder.recorded_corrections(&[1, 0, 0]).unwrap();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].0, recorded[1].0);
        assert_ne!(recorded[0].1, recorded[1].1);
        assert_eq!(
            decoder.decode_to_observables(&[1, 0, 0]).unwrap(),
            recorded[0].1
        );
    }

    #[test]
    fn child_errors_and_shortcuts() {
        for k in [0, 1, 2] {
            let mut graph = Exhaustive::fixture();
            graph.fail_after = Some(0);
            let mut decoder = KMwpmDecoder::new(graph, KMwpmConfig { k }).unwrap();
            assert!(decoder.decode_obs(&[0, 0, 1]).is_ok());
            assert_eq!(decoder.decoder.calls, 0);
        }
        let mut graph = Exhaustive::fixture();
        graph.fail_after = Some(0);
        let mut decoder = KMwpmDecoder::new(graph, KMwpmConfig { k: 3 }).unwrap();
        assert!(matches!(
            decoder.decode_obs(&[0, 0, 1]),
            Err(DecoderError::DecodingFailed(_))
        ));
    }

    #[test]
    fn early_stop_saves_solves() {
        let mut graph = Exhaustive::fixture();
        graph.unit = 10.0;
        let mut decoder = KMwpmDecoder::new(graph, KMwpmConfig { k: 7 }).unwrap();
        let records = decoder.recorded_corrections(&[0, 0, 1]).unwrap();
        let full_calls = decoder.decoder.calls;
        decoder.decoder.calls = 0;
        assert_eq!(
            decoder.decode_to_observables(&[0, 0, 1]).unwrap(),
            oracle_prediction(&records, 10.0)
        );
        assert!(decoder.decoder.calls < full_calls);
    }

    #[test]
    fn randomized_recording_invariants() {
        let mut seed = 1835u64;
        for _ in 0..60 {
            let mut graph = Exhaustive::fixture();
            for i in (1..graph.edges.len()).rev() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let j = usize::try_from(seed % u64::try_from(i + 1).unwrap()).unwrap();
                graph.edges.swap(i, j);
            }
            graph.edges.truncate(3 + usize::try_from(seed % 4).unwrap());
            for bits in 0..8 {
                let syndrome: Vec<_> = (0..3).map(|b| u8::from(bits & (1 << b) != 0)).collect();
                if graph.corrections(&syndrome).is_empty() {
                    continue;
                }
                for k in [1, 2, 3, 8] {
                    let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
                    let recorded = decoder.recorded_corrections(&syndrome).unwrap();
                    assert!(recorded.windows(2).all(|w| w[0].0 <= w[1].0));
                    let mut seen = std::collections::BTreeSet::new();
                    for r in &recorded {
                        assert!(seen.insert(&r.2));
                        assert!(graph.corrections(&syndrome).contains(r));
                    }
                    assert_eq!(
                        decoder.decode_to_observables(&syndrome).unwrap(),
                        oracle_prediction(&recorded, graph.unit)
                    );
                }
            }
        }
    }

    fn tied_graph(costs: &[u64], masks: &[u64], unit: f64) -> Exhaustive {
        Exhaustive {
            edges: costs
                .iter()
                .zip(masks)
                .map(|(&c, &m)| (0, 3, c, m))
                .collect(),
            unit,
            calls: 0,
            fail_after: None,
            suboptimal_child: false,
        }
    }

    #[test]
    fn stop_requires_strict_slack_margin() {
        let term = (1.0 - 4.0 * f64::EPSILON) / 2.0;
        assert!(!can_stop(1.0, 0.0, 2, term, 4));
    }

    #[test]
    fn stop_rounding_and_ties() {
        for unit in [0.03, 2.0] {
            let mut decoder = KMwpmDecoder::new(
                tied_graph(&[10, 10, 11, 11], &[0, 1, 1, 0], unit),
                KMwpmConfig { k: 4 },
            )
            .unwrap();
            assert_eq!(decoder.decode_to_observables(&[1, 0, 0]).unwrap(), 0);
        }
        for (costs, masks, expected) in [
            ([10, 19, 20, 21], [0, 1, 1, 1], 1),
            // This fixture pins the final tie-break only; it does not exercise
            // the early-stop predicate's threshold.
            ([10, 10, 10, 10], [0, 1, 1, 0], 0),
        ] {
            let mut decoder =
                KMwpmDecoder::new(tied_graph(&costs, &masks, 0.1), KMwpmConfig { k: 4 }).unwrap();
            assert_eq!(decoder.decode_to_observables(&[1, 0, 0]).unwrap(), expected);
        }
    }

    #[test]
    fn randomized_tied_costs() {
        let mut seed = 1835u64;
        for _ in 0..400 {
            let mut graph = Exhaustive::fixture();
            for edge in &mut graph.edges {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                edge.2 = 1 + seed % 3;
                edge.3 = (seed >> 4) % 4;
            }
            for bits in 1..8 {
                let syn: Vec<_> = (0..3).map(|b| u8::from(bits & (1 << b) != 0)).collect();
                for k in [3, 4, 8] {
                    let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
                    let full = decoder.recorded_corrections(&syn).unwrap();
                    assert_eq!(
                        decoder.decode_to_observables(&syn).unwrap(),
                        oracle_prediction(&full, graph.unit)
                    );
                }
            }
        }
    }

    #[test]
    fn inexact_inner_returns_error() {
        let mut graph = tied_graph(&[10, 11, 12], &[0, 1, 1], 0.1);
        graph.fail_after = Some(usize::MAX);
        for k in [3, 4] {
            let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
            let result = decoder.decode_obs(&[1, 0, 0]);
            assert!(
                matches!(&result, Err(DecoderError::DecodingFailed(message)) if message.contains("not exact")),
                "{result:?}"
            );
        }
    }

    #[test]
    fn decreasing_pop_above_root_is_an_error() {
        let mut graph = tied_graph(&[10, 20, 30], &[0, 1, 1], 0.001);
        graph.suboptimal_child = true;
        // All answers are feasible, but the first constrained optimum is wrong:
        // root 10, first child 30, then its child 20 (still above the root).
        let mut probe = graph.clone();
        assert_eq!(
            probe.decode_constrained(&[1, 0, 0], &[], &[0]).unwrap(),
            Some(vec![2])
        );
        assert_eq!(
            probe.decode_constrained(&[1, 0, 0], &[], &[0, 2]).unwrap(),
            Some(vec![1])
        );
        for k in [3, 4] {
            let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
            let result = decoder.decode_obs(&[1, 0, 0]);
            assert!(
                matches!(
                    &result,
                    Err(DecoderError::DecodingFailed(message))
                        if message.contains("not exact") && message.contains("previous recorded cost 30")
                ),
                "{result:?}"
            );
            let mut decoder = KMwpmDecoder::new(graph.clone(), KMwpmConfig { k }).unwrap();
            assert!(matches!(
                decoder.recorded_corrections(&[1, 0, 0]),
                Err(DecoderError::DecodingFailed(_))
            ));
        }
    }
}
