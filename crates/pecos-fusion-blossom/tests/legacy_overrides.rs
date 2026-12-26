//! Legacy matching and correction paths must use the same shot weights.

use pecos_decoder_core::correlated_decoder::MatchingDecoder;
use pecos_decoder_core::erasure::ObservableErasureDecoder;
use pecos_fusion_blossom::{FusionBlossomConfig, FusionBlossomDecoder, SolverType, SyndromeData};

fn triangle(solver_type: SolverType) -> FusionBlossomDecoder {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(3),
        num_observables: 3,
        solver_type,
        ..Default::default()
    })
    .unwrap();
    // One observable per edge makes the erasure trait's mask a lossless correction.
    decoder.add_edge(0, 2, &[0], Some(0.005)).unwrap();
    decoder.add_edge(0, 1, &[1], Some(0.005)).unwrap();
    decoder.add_edge(1, 2, &[2], Some(0.003)).unwrap();
    decoder
}

fn cost(edges: &[usize], weights: [u32; 3]) -> u32 {
    edges.iter().map(|&i| weights[i]).sum()
}

fn check_advanced(shot: &SyndromeData) {
    let decode = |solver| {
        triangle(solver)
            .decode_advanced(shot.clone())
            .unwrap()
            .matched_edges
    };
    // Static weights round down to even milliunits (4, 4, 2). Edge 1 is free this shot.
    let weights = [4, 0, 2];
    let expected = cost(&decode(SolverType::Serial), weights);
    assert_eq!(expected, 2);
    assert_eq!(cost(&decode(SolverType::Legacy), weights), expected);
}

#[test]
fn advanced_erasures() {
    check_advanced(&SyndromeData::with_erasures(vec![0, 2], vec![1]));
}

#[test]
fn advanced_dynamic_weights() {
    check_advanced(&SyndromeData {
        dynamic_weights: Some(vec![(1, 0)]),
        ..SyndromeData::from_defects(vec![0, 2])
    });
}

#[test]
fn observable_erasures() {
    let decode = |solver| {
        triangle(solver)
            .decode_with_erasures(&[1, 0, 1], &[1])
            .unwrap()
    };
    let expected = decode(SolverType::Serial);
    assert_eq!(expected, 0b110);
    assert_eq!(decode(SolverType::Legacy), expected);
}

#[test]
fn matching_dynamic_weights() {
    // The trait clamps zero to 0.01, so scale the other weights above that floor.
    let decode = |solver| {
        let (_, edges) = triangle(solver)
            .decode_with_weights(&[1, 0, 1], &[0.05, 0.0, 0.03])
            .unwrap();
        cost(&edges, [50, 10, 30])
    };
    let expected = decode(SolverType::Serial);
    assert_eq!(expected, 40);
    assert_eq!(decode(SolverType::Legacy), expected);
}

// Edge 0 costs 4 and the path through edges 1 and 2 costs 6, so the answer is unique.
#[test]
fn static_legacy_correction() {
    let result = triangle(SolverType::Legacy)
        .decode_advanced(SyndromeData::from_defects(vec![0, 2]))
        .unwrap();
    assert_eq!(result.matched_edges, [0]);
}

#[test]
fn cached_legacy_overrides_reset() {
    let mut decoder = triangle(SolverType::Legacy);
    for (edge, weights, minimum) in [(1, [4, 0, 2], 2), (0, [0, 4, 2], 0), (2, [4, 4, 0], 4)] {
        let shot = SyndromeData::with_erasures(vec![0, 2], vec![edge]);
        let result = decoder.decode_advanced(shot).unwrap();
        assert_eq!(cost(&result.matched_edges, weights), minimum);
    }
    let result = decoder
        .decode_advanced(SyndromeData::from_defects(vec![0, 2]))
        .unwrap();
    assert_eq!(result.matched_edges, [0]);
    let shot = SyndromeData {
        dynamic_weights: Some(vec![(1, 0)]),
        ..SyndromeData::from_defects(vec![0, 2])
    };
    let result = decoder.decode_advanced(shot).unwrap();
    assert_eq!(cost(&result.matched_edges, [4, 0, 2]), 2);
    let result = decoder
        .decode_advanced(SyndromeData::from_defects(vec![0, 2]))
        .unwrap();
    assert_eq!(result.matched_edges, [0]);
}
