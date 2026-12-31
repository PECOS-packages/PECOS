//! Public edge identity and minimum-weight corrections with parallel edges (#1930).
use pecos_decoder_core::{correlated_decoder::MatchingDecoder, erasure::ObservableErasureDecoder};
use pecos_fusion_blossom::{
    DecodingResult, FusionBlossomConfig, FusionBlossomDecoder, FusionBlossomError, PartitionConfig,
    SolverType, SyndromeData, VertexRange,
};

const SOLVERS: [SolverType; 3] = [SolverType::Legacy, SolverType::Serial, SolverType::Parallel];

fn decoder(n: usize, observables: usize, solver_type: SolverType) -> FusionBlossomDecoder {
    FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(n),
        num_observables: observables,
        solver_type,
        ..Default::default()
    })
    .unwrap()
}

// The boundary has index n. Each public edge flips a distinct observable.
type Edge = (usize, usize, i32);

fn graph(n: usize, edges: &[Edge], solver: SolverType) -> FusionBlossomDecoder {
    let mut d = decoder(n, edges.len(), solver);
    for (i, &(a, b, w)) in edges.iter().enumerate() {
        let weight = Some(f64::from(w) / 1000.0);
        if b == n {
            d.add_boundary_edge(a, &[i], weight).unwrap();
        } else {
            d.add_edge(a, b, &[i], weight).unwrap();
        }
    }
    if solver == SolverType::Parallel {
        d.set_partition_config(PartitionConfig::new(
            n + usize::from(d.boundary_node().is_some()),
        ));
    }
    d
}

fn dynamic(weights: &[(usize, i32)]) -> SyndromeData {
    SyndromeData {
        defects: vec![0, 1],
        dynamic_weights: Some(weights.to_vec()),
        ..Default::default()
    }
}

fn syndrome(n: usize, shot: &SyndromeData) -> Vec<u8> {
    let mut bits = vec![0; n];
    for &v in &shot.defects {
        bits[v] = 1;
    }
    bits
}

fn check_interfaces(d: &mut FusionBlossomDecoder, shot: &SyndromeData, edges: &[usize], mask: u64) {
    let bits = syndrome(d.num_nodes(), shot);
    if let Some(erased) = &shot.erasures {
        assert_eq!(d.decode_with_erasures(&bits, erased).unwrap(), mask);
    } else if let Some(weights) = &shot.dynamic_weights {
        // The trait ignores weights at the cutoff, leaving those edges static.
        let mut dense = vec![40.0; d.num_edges()];
        for &(edge, weight) in weights {
            if !(10..40_000).contains(&weight) || dense[edge] < 40.0 {
                return; // The dense interface cannot express this value or duplicate.
            }
            dense[edge] = f64::from(weight) / 1000.0;
        }
        assert_eq!(
            d.decode_with_weights(&bits, &dense).unwrap(),
            (mask, edges.to_vec())
        );
    } else {
        assert_eq!(d.decode_to_obs_mask(&bits).unwrap(), mask);
        assert_eq!(
            d.decode_with_matching(&bits).unwrap(),
            (mask, edges.to_vec())
        );
    }
}

fn check_one(
    d: &mut FusionBlossomDecoder,
    shot: SyndromeData,
    edge: usize,
    observable: &[u8],
    weight: i32,
) {
    let mask = observable
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &bit)| bits | (u64::from(bit) << i));
    check_interfaces(d, &shot, &[edge], mask);
    let result = d.decode_advanced(shot).unwrap();
    assert_eq!(result.matched_edges, [edge]);
    assert_eq!(result.observable, observable);
    assert!((result.weight - f64::from(weight) / 1000.0).abs() < 1e-12);
}

#[test]
fn cheapest_edge_in_either_insertion_order() {
    for solver in SOLVERS {
        for cheap in 0..2 {
            let mut d = decoder(2, 1, solver);
            for i in 0..2 {
                if i == cheap {
                    d.add_edge(0, 1, &[], Some(0.001)).unwrap();
                } else {
                    d.add_edge(0, 1, &[0], Some(0.005)).unwrap();
                }
            }
            if solver == SolverType::Parallel {
                d.set_partition_config(PartitionConfig::new(2));
            }
            assert_eq!(d.num_edges(), 2);
            assert_eq!(d.edge_obs_mask(cheap), 0);
            assert_eq!(d.edge_obs_mask(1 - cheap), 1);
            assert_eq!(d.edge_endpoints(1 - cheap), Some((0, 1, 0.004)));
            check_one(
                &mut d,
                SyndromeData::from_defects(vec![0, 1]),
                cheap,
                &[0],
                0,
            );
        }
    }
}

#[test]
fn correlated_constructors_keep_public_mechanism_indices() {
    let dem = "error(0.1) D0 D1 L0\nerror(0.01) D0 D1 L1";
    let matrix = pecos_decoder_core::DemCheckMatrix::from_dem_str(dem).unwrap();
    for mut d in [
        FusionBlossomDecoder::from_dem_correlated(dem).unwrap(),
        FusionBlossomDecoder::from_check_matrix_correlated(&matrix, None).unwrap(),
    ] {
        assert_eq!(d.num_edges(), 2);
        check_one(
            &mut d,
            SyndromeData::from_defects(vec![0, 1]),
            0,
            &[1, 0],
            2196,
        );
        check_one(
            &mut d,
            SyndromeData::with_erasures(vec![0, 1], vec![1]),
            1,
            &[0, 1],
            4594,
        );
    }
}

#[test]
fn ties_use_first_public_edge() {
    for solver in SOLVERS {
        for second in [(0, 1, 12), (1, 0, 12)] {
            let mut d = graph(2, &[(0, 1, 12), second], solver);
            check_one(
                &mut d,
                SyndromeData::from_defects(vec![0, 1]),
                0,
                &[1, 0],
                12,
            );
        }
        let mut d = graph(1, &[(0, 1, 12), (0, 1, 12)], solver);
        check_one(&mut d, SyndromeData::from_defects(vec![0]), 0, &[1, 0], 12);
        check_one(
            &mut d,
            SyndromeData::with_erasures(vec![0], vec![1]),
            1,
            &[0, 1],
            12,
        );
    }
}

#[test]
fn shot_choice_and_static_reported_weight() {
    for solver in SOLVERS {
        let mut d = graph(2, &[(0, 1, 20), (1, 0, 30)], solver);
        check_one(
            &mut d,
            SyndromeData::from_defects(vec![0, 1]),
            0,
            &[1, 0],
            20,
        );
        check_one(&mut d, dynamic(&[(1, 10)]), 1, &[0, 1], 30);
        check_one(
            &mut d,
            SyndromeData::with_erasures(vec![0, 1], vec![1]),
            1,
            &[0, 1],
            30,
        );
        check_one(&mut d, dynamic(&[(1, 10), (1, 40)]), 0, &[1, 0], 20);
        check_one(&mut d, dynamic(&[(1, 40), (1, 10)]), 1, &[0, 1], 30);
        check_one(&mut d, dynamic(&[(0, 40), (1, 40)]), 0, &[1, 0], 20);
        let mut d = graph(2, &[(0, 1, 0), (0, 1, 30)], solver);
        check_one(
            &mut d,
            SyndromeData::with_erasures(vec![0, 1], vec![1]),
            0,
            &[1, 0],
            0,
        );
    }
}

#[test]
fn overrides_do_not_change_later_paths() {
    for solver in SOLVERS {
        for erasing in [false, true] {
            let mut d = graph(3, &[(0, 1, 20), (0, 1, 2), (0, 2, 6), (2, 1, 6)], solver);
            let plain = SyndromeData::from_defects(vec![0, 1]);
            check_one(&mut d, plain.clone(), 1, &[0, 1, 0, 0], 2);
            if erasing {
                check_one(
                    &mut d,
                    SyndromeData::with_erasures(vec![0, 1], vec![0]),
                    0,
                    &[1, 0, 0, 0],
                    20,
                );
            } else {
                // Raising the cheap member lifts the pair above the detour.
                let detour = d.decode_advanced(dynamic(&[(1, 40)])).unwrap();
                assert_eq!(detour.matched_edges, [2, 3]);
            }
            check_one(&mut d, plain, 1, &[0, 1, 0, 0], 2);
        }
    }
}

#[test]
fn failed_partition_validation_discards_shot_choice() {
    let build = || graph(2, &[(0, 1, 20), (0, 1, 30)], SolverType::Parallel);
    let mut d = build();
    d.set_partition_config(PartitionConfig::new(3));
    assert!(matches!(d.decode_advanced(dynamic(&[(1, 10)])),
        Err(FusionBlossomError::Configuration(message)) if message.contains("partition vertex_num")));
    let error = d
        .decode_with_weights(&[1, 1], &[40.0, 0.01])
        .unwrap_err()
        .to_string();
    assert!(error.contains("partition vertex_num"), "{error}");
    d.set_partition_config(PartitionConfig::new(2));
    let plain = SyndromeData::from_defects(vec![0, 1]);
    assert_eq!(
        d.decode_advanced(plain.clone()).unwrap(),
        build().decode_advanced(plain.clone()).unwrap()
    );
    check_one(&mut d, plain, 0, &[1, 0], 20);
}

#[test]
fn adding_cheaper_member_invalidates_grouping() {
    for boundary in [false, true] {
        let mut d = decoder(2, 3, SolverType::Serial);
        let shot = SyndromeData::from_defects(if boundary { vec![0] } else { vec![0, 1] });
        for (i, weight) in [30, 20, 10].into_iter().enumerate() {
            let cost = Some(f64::from(weight) / 1000.0);
            if boundary {
                d.add_boundary_edge(0, &[i], cost).unwrap();
            } else {
                d.add_edge(0, 1, &[i], cost).unwrap();
            }
            let mut expected = [0; 3];
            expected[i] = 1;
            check_one(&mut d, shot.clone(), i, &expected, weight);
        }
    }
}

#[test]
fn partition_errors_use_public_indices() {
    let mut d = graph(
        4,
        &[(0, 1, 20), (0, 1, 10), (1, 2, 12), (2, 1, 10)],
        SolverType::Parallel,
    );
    d.set_partition_config(PartitionConfig {
        vertex_num: 4,
        partitions: vec![VertexRange::new(0, 2), VertexRange::new(2, 4)],
        fusions: vec![(0, 1)],
    });
    for error in [
        d.decode_advanced(SyndromeData::from_defects(vec![0, 1]))
            .unwrap_err()
            .to_string(),
        d.decode_to_obs_mask(&[1, 1, 0, 0]).unwrap_err().to_string(),
        d.decode_with_matching(&[1, 1, 0, 0])
            .unwrap_err()
            .to_string(),
    ] {
        assert!(
            error.contains("edge index 2") && error.contains("crosses independent units"),
            "{error}"
        );
    }
}

#[test]
fn multiple_partitions_group_static_edges_and_reject_overrides() {
    let mut d = graph(
        3,
        &[(0, 1, 20), (1, 0, 10), (1, 2, 12)],
        SolverType::Parallel,
    );
    d.set_partition_config(PartitionConfig {
        vertex_num: 3,
        partitions: vec![VertexRange::new(0, 1), VertexRange::new(2, 3)],
        fusions: vec![(0, 1)],
    });
    check_one(
        &mut d,
        SyndromeData::from_defects(vec![0, 1]),
        1,
        &[0, 1, 0],
        10,
    );
    for shot in [
        dynamic(&[(1, 40)]),
        SyndromeData::with_erasures(vec![0, 1], vec![0]),
    ] {
        let Err(error) = d.decode_advanced(shot) else {
            panic!("multi-partition override shot decoded");
        };
        assert!(
            matches!(&error, FusionBlossomError::Configuration(_))
                && error
                    .to_string()
                    .contains("cannot apply erasures or dynamic weights"),
            "{error}"
        );
    }
    for error in [
        d.decode_with_weights(&[1, 1, 0], &[40.0, 0.04, 40.0])
            .unwrap_err()
            .to_string(),
        d.decode_with_erasures(&[1, 1, 0], &[0])
            .unwrap_err()
            .to_string(),
    ] {
        assert!(
            error.contains("cannot apply erasures or dynamic weights"),
            "{error}"
        );
    }
}

fn random(state: &mut u64, bound: usize) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    usize::try_from(*state % u64::try_from(bound).unwrap()).unwrap()
}

fn random_edges(n: usize, seed: &mut u64) -> Vec<Edge> {
    let mut pairs = vec![(0, 1), (0, n), (1, 0), (0, n), (0, 1)];
    for _ in 0..4 {
        let a = random(seed, n);
        let b = random(seed, n);
        pairs.push((a, if a == b { n } else { b }));
    }
    pairs
        .into_iter()
        .map(|(a, b)| (a, b, [0, 10, 12, 20, 30][random(seed, 5)]))
        .collect()
}

fn parity(n: usize, edges: &[Edge], subset: usize) -> usize {
    let mut bits = 0;
    for (i, &(a, b, _)) in edges.iter().enumerate() {
        if subset & (1 << i) != 0 {
            bits ^= (1 << a) | (1 << b);
        }
    }
    bits & ((1 << n) - 1)
}

fn siblings((a, b, _): Edge, (c, d, _): Edge) -> bool {
    (a == c && b == d) || (a == d && b == c)
}

fn check_optimum(n: usize, edges: &[Edge], shot: &SyndromeData, result: &DecodingResult) -> u64 {
    let mut costs: Vec<_> = edges.iter().map(|edge| edge.2).collect();
    for &(i, weight) in shot.dynamic_weights.iter().flatten() {
        costs[i] = weight;
    }
    for &i in shot.erasures.iter().flatten() {
        costs[i] = 0;
    }

    let target = shot.defects.iter().fold(0, |bits, v| bits ^ (1 << v));
    let minimum = (0..1 << edges.len())
        .filter(|&subset| parity(n, edges, subset) == target)
        .map(|subset| {
            costs
                .iter()
                .enumerate()
                .filter_map(|(i, &cost)| (subset & (1 << i) != 0).then_some(cost))
                .sum::<i32>()
        })
        .min()
        .unwrap();

    let mut mask = 0;
    let mut effective = 0;
    let mut original = 0;
    for &i in &result.matched_edges {
        for (j, &other) in edges.iter().enumerate() {
            if siblings(edges[i], other) {
                assert!(
                    (costs[i], i) <= (costs[j], j),
                    "{edges:?} {shot:?} {result:?}"
                );
            }
        }
        mask ^= 1 << i;
        effective += costs[i];
        original += edges[i].2;
    }
    assert_eq!(parity(n, edges, mask), target);
    assert_eq!(effective, minimum, "{edges:?} {shot:?} {result:?}");
    assert!((result.weight - f64::from(original) / 1000.0).abs() < 1e-12);
    assert_eq!(result.observable.len(), edges.len());
    for (i, &bit) in result.observable.iter().enumerate() {
        assert_eq!(bit, u8::from(mask & (1 << i) != 0));
    }
    u64::try_from(mask).unwrap()
}

#[derive(Default)]
struct Coverage {
    plain: usize,
    erasure: usize,
    dynamic: usize,
    duplicate: usize,
    partial: usize,
    non_minimum: usize,
    zero: usize,
    tie: usize,
    reversed: usize,
    boundary: usize,
}

impl Coverage {
    fn record(&mut self, n: usize, edges: &[Edge], shot: &SyndromeData) {
        // Count nontrivial shots so empty-syndrome shortcuts do not count as coverage.
        if shot.defects.is_empty() {
            return;
        }
        let changed: Vec<_> = if let Some(weights) = &shot.dynamic_weights {
            let indices: Vec<_> = weights.iter().map(|&(i, _)| i).collect();
            if indices
                .iter()
                .enumerate()
                .any(|(i, e)| indices[..i].contains(e))
            {
                self.duplicate += 1;
            } else if weights.iter().all(|&(_, w)| w >= 10) {
                self.dynamic += 1;
            }
            indices
        } else if let Some(erased) = &shot.erasures {
            self.erasure += 1;
            erased.clone()
        } else {
            self.plain += 1;
            vec![]
        };
        for (i, &edge) in edges.iter().enumerate() {
            for (j, &other) in edges.iter().enumerate() {
                if i == j || !siblings(edge, other) {
                    continue;
                }
                self.reversed += usize::from(edge.0 == other.1);
                self.boundary += usize::from(edge.1 == n);
                self.zero += usize::from(edge.2 == 0);
                self.tie += usize::from(edge.2 == other.2);
                if changed.contains(&i) && !changed.contains(&j) {
                    self.partial += 1;
                    self.non_minimum += usize::from(edge.2 > other.2);
                }
            }
        }
    }
}

#[test]
fn randomized_cached_shots_match_public_subset_oracle() {
    let mut seed = 1930;
    let mut coverage: [Coverage; SOLVERS.len()] = Default::default();
    for graph_index in 0..32 * SOLVERS.len() {
        // Rotate solvers; Parallel uses a single partition so overrides apply.
        let solver = SOLVERS[graph_index % SOLVERS.len()];
        let covered = &mut coverage[graph_index % SOLVERS.len()];
        let n = 2 + random(&mut seed, 4);
        let edges = random_edges(n, &mut seed);
        let build = || graph(n, &edges, solver);
        let mut cached = build();
        for round in 0..16 {
            let bits = parity(n, &edges, random(&mut seed, 1 << edges.len()));
            let defects = (0..n).filter(|v| bits & (1 << v) != 0).collect();
            let mut shot = SyndromeData::from_defects(defects);
            let i = random(&mut seed, edges.len());
            let j = random(&mut seed, edges.len());
            match round % 4 {
                0 => {}
                1 => shot.erasures = Some(vec![i, j]),
                2 => shot.dynamic_weights = Some(vec![(i, 10), (j, 40)]),
                _ => shot.dynamic_weights = Some(vec![(i, 40), (j, 20), (i, 0)]),
            }
            covered.record(n, &edges, &shot);
            let result = cached.decode_advanced(shot.clone()).unwrap();
            let mask = check_optimum(n, &edges, &shot, &result);
            assert_eq!(
                result.matched_edges,
                build().decode_advanced(shot.clone()).unwrap().matched_edges,
                "{edges:?} {shot:?}"
            );
            check_interfaces(&mut cached, &shot, &result.matched_edges, mask);
        }
    }
    for (solver, c) in SOLVERS.iter().zip(&coverage) {
        assert!(c.plain > 0 && c.erasure > 0 && c.dynamic > 0, "{solver:?}");
        assert!(
            c.duplicate > 0 && c.partial > 0 && c.non_minimum > 0,
            "{solver:?}"
        );
        assert!(c.zero > 0 && c.tie > 0, "{solver:?}");
        assert!(c.reversed > 0 && c.boundary > 0, "{solver:?}");
    }
}
