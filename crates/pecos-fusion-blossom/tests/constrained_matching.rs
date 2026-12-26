//! Exact constrained matching and likelihood regression tests.

use pecos_decoder_core::correlated_decoder::{ConstrainedMatchingDecoder, MatchingDecoder};
use pecos_decoder_core::k_mwpm::{KMwpmConfig, KMwpmDecoder};
use pecos_decoder_core::{DecoderError, ObservableDecoder};
use pecos_fusion_blossom::{FusionBlossomConfig, FusionBlossomDecoder, SolverType};

fn dem(path_edge_weight: f64) -> String {
    let p = 1.0 / (1.0 + 2.0f64.exp());
    let q = 1.0 / (1.0 + path_edge_weight.exp());
    format!("error({p}) D0 L0\nerror({q}) D0 D1\nerror({q}) D1\nerror({q}) D0 D2\nerror({q}) D2\n")
}

#[test]
fn class_likelihood_decision() {
    for (weight, k, expected) in [(1.15, 2, 1), (1.15, 3, 0), (1.15, 8, 0), (1.5, 3, 1)] {
        let mut inner = FusionBlossomDecoder::from_dem(&dem(weight)).unwrap();
        assert_eq!(inner.decode_to_observables(&[1, 0, 0]).unwrap(), 1);
        let mut decoder = KMwpmDecoder::new(inner, KMwpmConfig { k }).unwrap();
        assert_eq!(decoder.decode_to_observables(&[1, 0, 0]).unwrap(), expected);
    }
}

#[test]
fn exclusions_and_commitments() {
    let mut decoder = FusionBlossomDecoder::from_dem(&dem(1.15)).unwrap();
    let boundary = decoder.boundary_node().unwrap();
    let root = (0..decoder.num_edges())
        .find(|&e| {
            let (a, b, _) = decoder.edge_endpoints(e).unwrap();
            usize::try_from(a).unwrap() == 0 && usize::try_from(b).unwrap() == boundary
        })
        .unwrap();
    let edges = decoder
        .decode_constrained(&[1, 0, 0], &[], &[root])
        .unwrap()
        .unwrap();
    assert!(!edges.contains(&root));
    assert_eq!(edges.len(), 2);
    assert_eq!(
        decoder
            .decode_constrained(&[1, 0, 0], &[root], &[])
            .unwrap(),
        Some(vec![])
    );
    let edge = edges[0];
    let residual = decoder
        .decode_constrained(&[1, 0, 0], &[edge], &[root])
        .unwrap()
        .unwrap();
    assert_eq!(residual, vec![edges[1]]);
    // A subsequent unconstrained solve must restore static weights.
    assert_eq!(
        decoder.decode_with_matching(&[1, 0, 0]).unwrap().1,
        vec![root]
    );
    let mut only = FusionBlossomDecoder::from_dem("error(0.1) D0 L0").unwrap();
    assert_eq!(only.decode_constrained(&[1], &[], &[0]).unwrap(), None);
}

#[test]
fn full_width_exclusion_weight() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_boundary_edge(0, &[], Some(1.0e6)).unwrap();
    decoder.add_edge(0, 1, &[], Some(1.0e6)).unwrap();
    decoder.add_boundary_edge(1, &[], Some(1.0e6)).unwrap();
    assert!(decoder.edge_cost(0).unwrap() * 3 > u64::try_from(i32::MAX).unwrap());
    assert_eq!(
        decoder.decode_constrained(&[1, 0], &[], &[0]).unwrap(),
        Some(vec![1, 2])
    );
}

#[test]
fn unsupported_configurations() {
    for (solver, max_tree_size) in [
        (SolverType::Legacy, None),
        (SolverType::Parallel, None),
        (SolverType::Serial, Some(10)),
    ] {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(1),
            solver_type: solver,
            max_tree_size,
            ..Default::default()
        })
        .unwrap();
        decoder.add_boundary_edge(0, &[], Some(1.0)).unwrap();
        assert!(
            matches!(decoder.decode_constrained(&[1], &[], &[]), Err(DecoderError::InvalidConfiguration(message)) if message.contains(&format!("{solver:?}")) && message.contains(&format!("{max_tree_size:?}")))
        );
    }
}

#[test]
fn parallel_edges_and_cache_invalidation() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(1.0)).unwrap();
    assert_eq!(
        decoder.decode_constrained(&[1, 1], &[], &[]).unwrap(),
        Some(vec![0])
    );
    decoder.add_edge(1, 0, &[], Some(2.0)).unwrap();
    for _ in 0..2 {
        assert!(
            matches!(decoder.decode_constrained(&[1,1], &[], &[]), Err(DecoderError::InvalidGraph(message)) if message.contains("(0, 1)"))
        );
    }
}

#[test]
fn invalid_constraints_and_input() {
    let mut decoder = FusionBlossomDecoder::from_dem("error(0.1) D0").unwrap();
    for (committed, excluded) in [
        (vec![0, 0], vec![]),
        (vec![], vec![0, 0]),
        (vec![0], vec![0]),
    ] {
        assert!(
            matches!(decoder.decode_constrained(&[1], &committed, &excluded),Err(DecoderError::InvalidEdge(message)) if message.contains("edge 0"))
        );
    }
    assert!(
        matches!(decoder.decode_constrained(&[1], &[], &[1]),Err(DecoderError::InvalidEdge(message)) if message.contains("index 1") && message.contains("num_edges 1"))
    );
    assert!(matches!(
        decoder.decode_constrained(&[], &[], &[]),
        Err(DecoderError::InvalidDimensions { .. })
    ));
    let mut decoder = FusionBlossomDecoder::from_dem("error(0.1) D0 D1").unwrap();
    assert!(matches!(
        decoder.decode_constrained(&[1, 0], &[], &[]),
        Err(DecoderError::InvalidSyndrome(_))
    ));
}

#[test]
fn standard_code_commitments_skip_virtual_vertices() {
    let mut decoder = FusionBlossomDecoder::from_standard_code(
        pecos_fusion_blossom::StandardCode::CodeCapacityPlanar {
            d: 3,
            p: 0.1,
            max_half_weight: 500,
        },
        FusionBlossomConfig::default(),
    )
    .unwrap();
    let (edge, detector) = (0..decoder.num_edges())
        .find_map(|e| {
            let (a, b, _) = decoder.edge_endpoints(e).unwrap();
            let a = usize::try_from(a).unwrap();
            let b = usize::try_from(b).unwrap();
            match (
                decoder.virtual_vertices.contains(&a),
                decoder.virtual_vertices.contains(&b),
            ) {
                (true, false) => Some((e, b)),
                (false, true) => Some((e, a)),
                _ => None,
            }
        })
        .unwrap();
    let mut syndrome = vec![0; decoder.num_nodes()];
    syndrome[detector] = 1;
    assert_eq!(
        decoder.decode_constrained(&syndrome, &[edge], &[]).unwrap(),
        Some(vec![])
    );
}

#[test]
fn exclusion_bound_and_sum_overflow() {
    for nodes in [2, 4] {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(nodes),
            ..Default::default()
        })
        .unwrap();
        let weight = 1.7e15;
        for a in 0..nodes {
            decoder.add_boundary_edge(a, &[], Some(weight)).unwrap();
            for b in a + 1..nodes {
                decoder.add_edge(a, b, &[], Some(weight)).unwrap();
            }
        }
        let error = decoder
            .decode_constrained(&vec![0; nodes], &[], &[])
            .unwrap_err()
            .to_string();
        assert!(error.contains('H') && error.contains("bound") && error.contains("edge count"));
        assert!(error.contains(if nodes == 4 { "overflow" } else { "exceeds" }));
    }
}

#[test]
fn zero_cost_edges_and_empty_syndrome() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(1),
        ..Default::default()
    })
    .unwrap();
    decoder.add_boundary_edge(0, &[0], Some(0.0)).unwrap();
    assert_eq!(decoder.edge_cost(0).unwrap(), 0);
    assert_eq!(decoder.cost_unit().to_bits(), 0.001f64.to_bits());
    assert_eq!(
        decoder.decode_constrained(&[0], &[], &[0]).unwrap(),
        Some(vec![])
    );
    assert_eq!(decoder.decode_constrained(&[1], &[], &[0]).unwrap(), None);
    let mut decoder = KMwpmDecoder::new(decoder, KMwpmConfig { k: 4 }).unwrap();
    assert_eq!(decoder.decode_to_observables(&[1]).unwrap(), 1);
}

#[test]
fn zero_cost_exclusion_selects_feasible_alternative() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_boundary_edge(0, &[0], Some(0.0)).unwrap();
    decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
    decoder.add_boundary_edge(1, &[], Some(0.0)).unwrap();
    assert_eq!(decoder.edge_cost(2).unwrap(), 0);
    assert_eq!(
        decoder.decode_constrained(&[1, 0], &[], &[0]).unwrap(),
        Some(vec![1, 2])
    );
}

#[test]
fn zero_prior_repro_a() {
    let dem = "error(0.2) D0 D2\nerror(0.5) D0 D3\nerror(0.1) D1 D2\nerror(0.5) D2 D4\nerror(0.3) D2\ndetector D4\n";
    for k in [1, 2, 10] {
        let mut decoder = KMwpmDecoder::new(
            FusionBlossomDecoder::from_dem(dem).unwrap(),
            KMwpmConfig { k },
        )
        .unwrap();
        assert_eq!(decoder.decode_to_observables(&[1, 1, 0, 1, 0]).unwrap(), 0);
    }
}

#[test]
fn zero_prior_repro_b() {
    let dem = "error(0.2) D0 D4\nerror(0.1) D0\nerror(0.5) D1 D4\nerror(0.02) D2 D4\nerror(0.1) D3 D4\nerror(0.2) D5\ndetector D5\n";
    let mut decoder = FusionBlossomDecoder::from_dem(dem).unwrap();
    assert_eq!(
        decoder.decode_to_observables(&[1, 0, 1, 1, 0, 1]).unwrap(),
        0
    );
}

#[test]
fn committed_edge_cannot_be_reused() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.1)).unwrap();
    decoder.add_boundary_edge(0, &[], Some(1.0)).unwrap();
    decoder.add_boundary_edge(1, &[], Some(1.0)).unwrap();
    assert_eq!(
        decoder.decode_constrained(&[0, 0], &[0], &[]).unwrap(),
        Some(vec![1, 2])
    );
}

#[test]
fn construction_rejects_unsupported_for_every_k() {
    for k in [0, 1, 2, 10] {
        for (solver_type, max_tree_size) in [
            (SolverType::Legacy, None),
            (SolverType::Parallel, None),
            (SolverType::Serial, Some(1)),
        ] {
            let decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
                num_nodes: Some(1),
                solver_type,
                max_tree_size,
                ..Default::default()
            })
            .unwrap();
            assert!(matches!(
                KMwpmDecoder::new(decoder, KMwpmConfig { k }),
                Err(DecoderError::InvalidConfiguration(_))
            ));
        }
    }
}

fn random(state: &mut u64, bound: usize) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    usize::try_from(*state % u64::try_from(bound).unwrap()).unwrap()
}

#[test]
fn randomized_exact_cross_check() {
    let mut seed = 1835;
    for _ in 0..60 {
        let n = 1 + random(&mut seed, 5);
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(n),
            num_observables: 2,
            ..Default::default()
        })
        .unwrap();
        for a in 0..n {
            let weight = f64::from(u32::try_from(random(&mut seed, 4)).unwrap()) * 0.2;
            decoder
                .add_boundary_edge(a, &[random(&mut seed, 2)], Some(weight))
                .unwrap();
            if a + 1 < n {
                decoder
                    .add_edge(a, a + 1, &[random(&mut seed, 2)], Some(0.3))
                    .unwrap();
            }
        }
        let syndrome: Vec<_> = (0..n)
            .map(|_| u8::try_from(random(&mut seed, 2)).unwrap())
            .collect();
        let mut committed = vec![];
        let mut excluded = vec![];
        for e in 0..decoder.num_edges() {
            match random(&mut seed, 5) {
                0 => committed.push(e),
                1 => excluded.push(e),
                _ => (),
            }
        }
        let mut corrections = vec![];
        for subset in 0usize..1 << decoder.num_edges() {
            let edges: Vec<_> = (0..decoder.num_edges())
                .filter(|e| subset & (1 << e) != 0)
                .collect();
            let mut boundary = vec![0; n];
            let mut cost = 0;
            let mut mask = 0;
            for &e in &edges {
                let (a, b, _) = decoder.edge_endpoints(e).unwrap();
                for v in [a, b] {
                    let v = usize::try_from(v).unwrap();
                    if v < n {
                        boundary[v] ^= 1;
                    }
                }
                cost += decoder.edge_cost(e).unwrap();
                mask ^= decoder.edge_obs_mask(e);
            }
            if boundary == syndrome {
                corrections.push((cost, mask, edges));
            }
        }
        let expected = corrections
            .iter()
            .filter(|(_, _, es)| {
                committed.iter().all(|e| es.contains(e)) && excluded.iter().all(|e| !es.contains(e))
            })
            .map(|c| c.0)
            .min();
        let result = decoder
            .decode_constrained(&syndrome, &committed, &excluded)
            .unwrap();
        assert_eq!(result.is_some(), expected.is_some());
        if let Some(residual) = result {
            assert!(
                residual
                    .iter()
                    .all(|e| !committed.contains(e) && !excluded.contains(e))
            );
            let mut full = committed.clone();
            full.extend(residual);
            full.sort_unstable();
            let found = corrections.iter().find(|c| c.2 == full).unwrap();
            assert_eq!(Some(found.0), expected);
        }
    }
}

#[derive(Clone)]
struct Brute {
    n: usize,
    edges: Vec<(usize, usize, u64, u64)>,
}
impl Brute {
    fn corrections(&self, syndrome: &[u8]) -> Vec<(u64, u64, Vec<usize>)> {
        let mut results = vec![];
        for bits in 0usize..1 << self.edges.len() {
            let mut boundary = vec![0; self.n];
            let mut cost = 0;
            let mut mask = 0;
            let mut edges = vec![];
            for (e, &(a, b, w, m)) in self.edges.iter().enumerate() {
                if bits & (1 << e) == 0 {
                    continue;
                }
                for v in [a, b] {
                    if v < self.n {
                        boundary[v] ^= 1;
                    }
                }
                cost += w;
                mask ^= m;
                edges.push(e);
            }
            if boundary == syndrome {
                results.push((cost, mask, edges));
            }
        }
        results.sort();
        results
    }
}
impl MatchingDecoder for Brute {
    fn num_edges(&self) -> usize {
        self.edges.len()
    }
    fn decode_with_matching(&mut self, s: &[u8]) -> Result<(u64, Vec<usize>), DecoderError> {
        let (_, mask, edges) = self.corrections(s).remove(0);
        Ok((mask, edges))
    }
    fn decode_with_weights(
        &mut self,
        _: &[u8],
        _: &[f64],
    ) -> Result<(u64, Vec<usize>), DecoderError> {
        Err(DecoderError::NotImplemented(
            "brute force uses constraints".into(),
        ))
    }
}
impl pecos_decoder_core::correlated_decoder::EdgeTrackingDecoder for Brute {
    fn edge_node1(&self, e: usize) -> u32 {
        u32::try_from(self.edges[e].0).unwrap()
    }
    fn edge_node2(&self, e: usize) -> u32 {
        u32::try_from(self.edges[e].1).unwrap()
    }
    fn edge_weight(&self, e: usize) -> f64 {
        f64::from(u32::try_from(self.edges[e].2).unwrap()) * 0.001
    }
    fn edge_obs_mask(&self, e: usize) -> u64 {
        self.edges[e].3
    }
    fn num_detectors(&self) -> usize {
        self.n
    }
}
impl ConstrainedMatchingDecoder for Brute {
    fn check_constrained_support(&self) -> Result<(), DecoderError> {
        Ok(())
    }
    fn edge_cost(&self, e: usize) -> Result<u64, DecoderError> {
        self.edges.get(e).map(|edge| edge.2).ok_or_else(|| {
            DecoderError::InvalidEdge(format!("edge index {e} >= num_edges {}", self.edges.len()))
        })
    }
    fn cost_unit(&self) -> f64 {
        0.001
    }
    fn decode_constrained(
        &mut self,
        s: &[u8],
        c: &[usize],
        x: &[usize],
    ) -> Result<Option<Vec<usize>>, DecoderError> {
        let mut seen = std::collections::BTreeSet::new();
        for &e in c.iter().chain(x) {
            if e >= self.edges.len() || !seen.insert(e) {
                return Err(DecoderError::InvalidEdge(format!(
                    "edge {e}, num_edges {}",
                    self.edges.len()
                )));
            }
        }
        Ok(self
            .corrections(s)
            .into_iter()
            .find(|r| c.iter().all(|e| r.2.contains(e)) && x.iter().all(|e| !r.2.contains(e)))
            .map(|r| r.2.into_iter().filter(|e| !c.contains(e)).collect()))
    }
}

#[test]
fn randomized_backend_predictions() {
    let mut seed = 1835;
    for _ in 0..20 {
        let n = 1 + random(&mut seed, 5);
        let mut brute = Brute { n, edges: vec![] };
        let mut powers: Vec<_> = (0..2 * n - 1).collect();
        for i in (1..powers.len()).rev() {
            let j = random(&mut seed, i + 1);
            powers.swap(i, j);
        }
        for a in 0..n {
            brute.edges.push((
                a,
                n,
                2u64 << powers[brute.edges.len()],
                1 << random(&mut seed, 2),
            ));
            if a + 1 < n {
                brute.edges.push((
                    a,
                    a + 1,
                    2u64 << powers[brute.edges.len()],
                    1 << random(&mut seed, 2),
                ));
            }
        }
        for k in [1, 2, 3, 8] {
            let mut fb = FusionBlossomDecoder::new(FusionBlossomConfig {
                num_nodes: Some(n),
                num_observables: 2,
                ..Default::default()
            })
            .unwrap();
            for &(a, b, w, m) in &brute.edges {
                let weight = f64::from(u32::try_from(w).unwrap()) / 1000.0;
                let obs = usize::try_from(m.trailing_zeros()).unwrap();
                if b == n {
                    fb.add_boundary_edge(a, &[obs], Some(weight)).unwrap();
                } else {
                    fb.add_edge(a, b, &[obs], Some(weight)).unwrap();
                }
            }
            for (e, edge) in brute.edges.iter().enumerate() {
                assert_eq!(fb.edge_cost(e).unwrap(), edge.2);
            }
            let mut fb = KMwpmDecoder::new(fb, KMwpmConfig { k }).unwrap();
            let mut exact = KMwpmDecoder::new(brute.clone(), KMwpmConfig { k }).unwrap();
            for bits in 0..1 << n {
                let syndrome: Vec<_> = (0..n).map(|b| u8::from(bits & (1 << b) != 0)).collect();
                let corrections = brute.corrections(&syndrome);
                assert!(corrections.windows(2).all(|w| w[0].0 < w[1].0));
                assert_eq!(
                    fb.decode_to_observables(&syndrome).unwrap(),
                    exact.decode_to_observables(&syndrome).unwrap()
                );
            }
        }
    }
}

#[test]
fn construction_rejects_invalid_graphs() {
    for k in [0, 1, 2, 8] {
        for duplicate in [false, true] {
            let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
                num_nodes: Some(2),
                ..Default::default()
            })
            .unwrap();
            if duplicate {
                decoder.add_edge(0, 1, &[], Some(1.0)).unwrap();
                decoder.add_edge(1, 0, &[], Some(1.0)).unwrap();
            } else {
                decoder.add_edge(0, 1, &[], Some(1.7e15)).unwrap();
                decoder.add_boundary_edge(0, &[], Some(1.7e15)).unwrap();
            }
            let result = KMwpmDecoder::new(decoder, KMwpmConfig { k });
            if duplicate {
                assert!(matches!(result, Err(DecoderError::InvalidGraph(_))));
            } else {
                assert!(matches!(result, Err(DecoderError::InvalidConfiguration(_))));
            }
        }
    }
}

#[test]
fn minimum_static_weight_requires_safe_bound() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(usize::try_from(fusion_blossom::util::Weight::MAX / 2).unwrap()),
        ..Default::default()
    })
    .unwrap();
    assert!(
        matches!(decoder.add_edge(0,1,&[],Some(0.0)),Err(pecos_fusion_blossom::FusionBlossomError::InvalidGraph(message)) if message.contains("no valid stub weight exists") && message.contains("reduce num_nodes"))
    );
}

#[test]
fn float_dynamic_weights_are_not_floored() {
    use pecos_decoder_core::{AdvancedDecoder, DecodingOptions};
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[0], Some(0.002)).unwrap();
    decoder.add_boundary_edge(0, &[], Some(0.002)).unwrap();
    decoder.add_boundary_edge(1, &[], Some(0.002)).unwrap();
    let syndrome = ndarray::array![1, 1];
    let result = AdvancedDecoder::decode_advanced(
        &mut decoder,
        &syndrome.view(),
        DecodingOptions {
            edge_weights: Some(vec![(1, 0, 0.001), (2, 1, 0.001)]),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.result.observable, vec![0]);
}

#[test]
fn invalid_edge_cost_reports_index_and_count() {
    let decoder = FusionBlossomDecoder::from_dem("error(0.1) D0").unwrap();
    assert!(
        matches!(decoder.edge_cost(7), Err(DecoderError::InvalidEdge(message))
        if message.contains("index 7") && message.contains("num_edges 1"))
    );
}

#[test]
fn randomized_zero_weight_t_joins() {
    use pecos_fusion_blossom::SyndromeData;

    let mut seed = 1908;
    for case in 0..50_000 {
        // Random tree, optionally with a boundary and up to three extra edges.
        let n = 2 + random(&mut seed, 6);
        let vertices = n + random(&mut seed, 2);
        let mut pairs: Vec<_> = (1..vertices).map(|v| (random(&mut seed, v), v)).collect();
        for _ in 0..random(&mut seed, 4) {
            let b = 1 + random(&mut seed, vertices - 1);
            let pair = (random(&mut seed, b), b);
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
        let zero = random(&mut seed, pairs.len());
        let mut brute = Brute { n, edges: vec![] };
        let mut zeros = vec![];
        let mut syndrome = vec![0; n];
        let config = FusionBlossomConfig {
            num_nodes: Some(n),
            ..Default::default()
        };
        let mut plain = FusionBlossomDecoder::new(config).unwrap();
        let mut modified = FusionBlossomDecoder::new(config).unwrap();
        for (i, (a, b)) in pairs.into_iter().enumerate() {
            let w = if i == zero {
                0
            } else {
                2 * u32::try_from(random(&mut seed, 5)).unwrap()
            };
            if w == 0 {
                zeros.push(i);
            }
            brute.edges.push((a, b, u64::from(w), 0));
            for (decoder, weight) in [
                (&mut plain, w),
                (&mut modified, if w == 0 { 10 } else { w }),
            ] {
                let cost = Some(f64::from(weight) / 1000.0);
                if b == n {
                    decoder.add_boundary_edge(a, &[], cost).unwrap();
                } else {
                    decoder.add_edge(a, b, &[], cost).unwrap();
                }
            }
            // Sampling a subset of edges guarantees a feasible syndrome.
            if random(&mut seed, 2) == 1 {
                syndrome[a] ^= 1;
                if b < n {
                    syndrome[b] ^= 1;
                }
            }
        }
        let corrections = brute.corrections(&syndrome);
        let defects: Vec<_> = (0..n).filter(|&v| syndrome[v] != 0).collect();
        let shot = SyndromeData::from_defects(defects.clone());
        let erased = SyndromeData::with_erasures(defects, zeros.clone());
        let dynamic = SyndromeData {
            dynamic_weights: Some(zeros.into_iter().map(|i| (i, 0)).collect()),
            ..shot.clone()
        };
        for result in [
            plain.decode_advanced(shot),
            modified.decode_advanced(erased),
            modified.decode_advanced(dynamic),
        ] {
            let mut edges = result.unwrap().matched_edges;
            edges.sort_unstable();
            let cost: u64 = edges.iter().map(|&i| brute.edges[i].2).sum();
            assert_eq!(cost, corrections[0].0, "case {case}: {edges:?}");
            assert!(
                corrections.iter().any(|c| c.2 == edges),
                "case {case}: {edges:?}"
            );
        }
    }
}

// Brute checks parity only below n. Put explicit virtual vertices and the
// appended boundary after the n detectors so it can ignore both kinds.
fn check_legacy_t_joins(dynamic: bool) {
    use pecos_fusion_blossom::SyndromeData;

    let mut seed = 1923;
    for case in 0..12_500 {
        let n = 2 + random(&mut seed, 5);
        let nodes = n + case % 2;
        let vertices = nodes + (case / 2) % 2;
        let [mut legacy, mut serial] =
            [SolverType::Legacy, SolverType::Serial].map(|solver_type| {
                let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
                    num_nodes: Some(nodes),
                    solver_type,
                    ..Default::default()
                })
                .unwrap();
                decoder.virtual_vertices.extend(n..nodes);
                decoder
            });
        let mut pairs: Vec<_> = (1..vertices)
            .map(|b| (random(&mut seed, b.min(n)), b))
            .collect();
        for _ in 0..3 {
            let b = 1 + random(&mut seed, vertices - 1);
            let pair = (random(&mut seed, b.min(n)), b);
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
        let mut graph = Brute { n, edges: vec![] };
        for (a, b) in pairs {
            let weight = 2 * u32::try_from(random(&mut seed, 9)).unwrap();
            for decoder in [&mut legacy, &mut serial] {
                let cost = Some(f64::from(weight) / 1000.0);
                if b == nodes {
                    decoder.add_boundary_edge(a, &[], cost).unwrap();
                } else {
                    decoder.add_edge(a, b, &[], cost).unwrap();
                }
            }
            graph.edges.push((a, b, u64::from(weight), 0));
        }

        // Keep both solver caches warm across three overrides and a static shot.
        for shot_index in 0..4 {
            let mut brute = graph.clone();
            let mut syndrome = vec![0; n];
            let mut overrides = vec![];
            let changed = random(&mut seed, brute.edges.len());
            for (i, &(a, b, _, _)) in graph.edges.iter().enumerate() {
                if shot_index < 3 && (i == changed || random(&mut seed, 4) == 0) {
                    let value = if dynamic {
                        2 * u32::try_from(random(&mut seed, 9)).unwrap()
                    } else {
                        0
                    };
                    overrides.push((i, i32::try_from(value).unwrap()));
                    brute.edges[i].2 = u64::from(value);
                }
                if random(&mut seed, 2) == 1 {
                    syndrome[a] ^= 1;
                    if b < n {
                        syndrome[b] ^= 1;
                    }
                }
            }
            // Empty syndromes bypass the solver. The tree always includes (0, 1).
            if !syndrome.contains(&1) {
                syndrome[..2].fill(1);
            }
            let defects = (0..n).filter(|&v| syndrome[v] != 0).collect();
            let shot = if overrides.is_empty() {
                SyndromeData::from_defects(defects)
            } else if dynamic {
                SyndromeData {
                    dynamic_weights: Some(overrides),
                    ..SyndromeData::from_defects(defects)
                }
            } else {
                SyndromeData::with_erasures(
                    defects,
                    overrides.into_iter().map(|(i, _)| i).collect(),
                )
            };
            let corrections = brute.corrections(&syndrome);
            for decoder in [&mut serial, &mut legacy] {
                let edges = decoder.decode_advanced(shot.clone()).unwrap().matched_edges;
                let cost: u64 = edges.iter().map(|&i| brute.edges[i].2).sum();
                let solver = decoder.solver_type();
                assert!(
                    corrections.iter().any(|c| c.2 == edges),
                    "{solver:?} case {case} shot {shot_index}: {edges:?}"
                );
                assert_eq!(
                    cost, corrections[0].0,
                    "{solver:?} case {case} shot {shot_index}: {edges:?}"
                );
            }
        }
    }
}

#[test]
fn randomized_legacy_erasures() {
    check_legacy_t_joins(false);
}

#[test]
fn randomized_legacy_dynamic_weights() {
    check_legacy_t_joins(true);
}
