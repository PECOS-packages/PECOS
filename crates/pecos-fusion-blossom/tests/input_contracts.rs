//! Input contract regressions for #1776, #1834 and #1266. Huge solve-time allocations are excluded.
use pecos_fusion_blossom::{
    DecodingOptions, FusionBlossomConfig, FusionBlossomDecoder, FusionBlossomError, StandardCode,
    SyndromeData,
};

fn graph() -> FusionBlossomDecoder {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
    decoder.add_boundary_edge(0, &[], Some(2.0)).unwrap();
    decoder
}

#[test]
fn node_count_overflow_is_configuration() {
    let result = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(usize::MAX),
        ..Default::default()
    });
    assert!(
        matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains(&usize::MAX.to_string()) && message.contains("num_nodes"))
    );
}

#[test]
fn unallocatable_observables_are_configuration_with_or_without_defects() {
    for defects in [vec![], vec![0, 1]] {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(2),
            num_observables: usize::MAX,
            ..Default::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
        let result = decoder.decode_advanced(SyndromeData::from_defects(defects));
        assert!(
            matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains("num_observables") && message.contains(&usize::MAX.to_string()))
        );
    }
}

fn invalid_syndrome(data: &SyndromeData, index: &str, count: &str) {
    for advanced in [false, true] {
        let mut decoder = graph();
        let result = if advanced {
            decoder.decode_advanced(data.clone())
        } else {
            decoder.decode_with_options(data.clone(), DecodingOptions::default())
        };
        assert!(
            matches!(result, Err(FusionBlossomError::InvalidSyndrome(ref message)) if message.contains(index) && message.contains(count)),
            "{result:?}"
        );
        // Rejection must leave a usable solver.
        let result = decoder
            .decode_advanced(SyndromeData::from_defects(vec![0, 1]))
            .unwrap();
        assert_eq!(result.observable, [1]);
    }
}

#[test]
fn defect_indices_are_checked_before_solve() {
    for index in [2, usize::MAX] {
        invalid_syndrome(
            &SyndromeData::from_defects(vec![index]),
            &format!("defect index {index}"),
            "num_nodes 2",
        );
    }
}

#[test]
fn duplicate_defects_are_rejected() {
    invalid_syndrome(
        &SyndromeData::from_defects(vec![0, 0]),
        "duplicate defect index 0",
        "num_nodes 2",
    );
}

#[test]
fn erasure_indices_are_checked_even_without_defects() {
    for defects in [vec![0, 1], vec![]] {
        invalid_syndrome(
            &SyndromeData::with_erasures(defects, vec![2]),
            "erasure edge index 2",
            "num_edges 2",
        );
    }
}

#[test]
fn dynamic_weight_indices_are_checked_even_without_defects() {
    for defects in [vec![0, 1], vec![]] {
        invalid_syndrome(
            &SyndromeData {
                defects,
                dynamic_weights: Some(vec![(2, 2)]),
                ..Default::default()
            },
            "dynamic weight edge index 2",
            "num_edges 2",
        );
    }
}

#[test]
fn dense_lengths_are_checked_on_fast_and_erasure_paths() {
    use pecos_decoder_core::erasure::ObservableErasureDecoder;
    for syndrome in [&[0_u8][..], &[0, 0, 0][..]] {
        assert!(
            matches!(graph().decode_to_obs_mask(syndrome), Err(FusionBlossomError::InvalidDimensions { expected: 2, actual }) if actual == syndrome.len())
        );
        let view = ndarray::ArrayView1::from(syndrome);
        assert!(matches!(
            pecos_decoder_core::ErasureDecoder::decode_with_erasures(&mut graph(), &view, &[0]),
            Err(FusionBlossomError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            pecos_decoder_core::AdvancedDecoder::decode_advanced(
                &mut graph(),
                &view,
                pecos_decoder_core::DecodingOptions::default()
            ),
            Err(FusionBlossomError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            pecos_decoder_core::correlated_decoder::MatchingDecoder::decode_with_matching(
                &mut graph(),
                syndrome
            ),
            Err(pecos_decoder_core::DecoderError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            pecos_decoder_core::correlated_decoder::MatchingDecoder::decode_with_weights(
                &mut graph(),
                syndrome,
                &[1.0]
            ),
            Err(pecos_decoder_core::DecoderError::InvalidDimensions { .. })
        ));
        for erasures in [&[][..], &[0][..]] {
            assert!(
                matches!(graph().decode_with_erasures(syndrome, erasures), Err(pecos_decoder_core::DecoderError::InvalidDimensions { expected: 2, actual }) if actual == syndrome.len())
            );
        }
    }
}

fn standard_codes(d: usize, p: f64, max_half_weight: i32) -> [StandardCode; 5] {
    [
        StandardCode::CodeCapacityPlanar {
            d,
            p,
            max_half_weight,
        },
        StandardCode::PhenomenologicalPlanar {
            d,
            p,
            p_measurement: 0.1,
            max_half_weight,
        },
        StandardCode::CircuitLevelPlanar {
            d,
            p,
            max_half_weight,
        },
        StandardCode::CodeCapacityRotated {
            d,
            p,
            max_half_weight,
        },
        StandardCode::PhenomenologicalRotated {
            d,
            p,
            p_measurement: 0.1,
            max_half_weight,
        },
    ]
}

#[test]
fn standard_codes_reject_invalid_caller_values() {
    for (d, p, half_weight, observables, name) in [
        (0, 0.1, 500, 1, "d 0"),
        (1, 0.1, 500, 1, "d 1"),
        (4, 0.1, 500, 1, "d 4"),
        (3, f64::NAN, 500, 1, "p NaN"),
        (3, -0.1, 500, 1, "p -0.1"),
        (3, 0.5, 500, 1, "p 0.5"),
        (3, 1.0, 500, 1, "p 1"),
        (3, 0.1, -1, 1, "max_half_weight"),
        (3, 0.1, 500, 0, "num_observables 0"),
    ] {
        for code in standard_codes(d, p, half_weight) {
            if (0.5..1.0).contains(&p) && matches!(code, StandardCode::CircuitLevelPlanar { .. }) {
                // Diagonal probabilities p/3 keep this endpoint valid upstream.
                FusionBlossomDecoder::from_standard_code(code, FusionBlossomConfig::default())
                    .unwrap();
                continue;
            }
            let result = FusionBlossomDecoder::from_standard_code(
                code,
                FusionBlossomConfig {
                    num_observables: observables,
                    ..Default::default()
                },
            );
            assert!(
                matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains(name)),
                "{code:?}: {name}"
            );
        }
    }
}

#[test]
fn standard_code_zero_observables_is_configuration() {
    for code in standard_codes(3, 0.1, 500) {
        let result = FusionBlossomDecoder::from_standard_code(
            code,
            FusionBlossomConfig {
                num_observables: 0,
                ..Default::default()
            },
        );
        assert!(
            matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains("num_observables 0"))
        );
    }
}

#[test]
fn dense_erasure_length_is_checked_before_converting_to_defects() {
    use pecos_decoder_core::erasure::ObservableErasureDecoder;
    for syndrome in [&[0_u8][..], &[0, 0, 0][..]] {
        assert!(
            matches!(graph().decode_with_erasures(syndrome, &[0]), Err(pecos_decoder_core::DecoderError::InvalidDimensions { expected: 2, actual }) if actual == syndrome.len())
        );
    }
}

#[test]
fn standard_code_observable_mapping_cannot_overflow_mask() {
    let result = FusionBlossomDecoder::from_standard_code(
        StandardCode::CodeCapacityPlanar {
            d: 9,
            p: 0.1,
            max_half_weight: 500,
        },
        FusionBlossomConfig {
            num_observables: 65,
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains("num_observables 65"))
    );
}

#[test]
fn check_matrix_weights_length_is_configuration() {
    let matrix = ndarray::array![[1, 1, 0], [0, 1, 1]];
    let result = FusionBlossomDecoder::from_check_matrix(
        &matrix,
        Some(&[1.0]),
        FusionBlossomConfig::default(),
    );
    assert!(
        matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains("weights length 1") && message.contains("3 columns"))
    );
}

#[test]
fn simultaneous_erasures_and_dynamic_weights_are_rejected() {
    invalid_syndrome(
        &SyndromeData {
            defects: vec![0, 1],
            erasures: Some(vec![0]),
            dynamic_weights: Some(vec![(0, 2)]),
        },
        "erasures and dynamic_weights",
        "pass one of them",
    );
    let mut decoder = graph();
    let result = pecos_decoder_core::AdvancedDecoder::decode_advanced(
        &mut decoder,
        &ndarray::array![1, 1].view(),
        pecos_decoder_core::DecodingOptions {
            erasures: Some(vec![0]),
            edge_weights: Some(vec![(0, 0, 0.002)]),
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains("erasures and dynamic_weights") && message.contains("pass one of them"))
    );
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn negative_raw_dynamic_weights_are_rejected() {
    invalid_syndrome(
        &SyndromeData {
            defects: vec![0, 1],
            dynamic_weights: Some(vec![(0, -2)]),
            ..Default::default()
        },
        "dynamic weight -2 at edge index 0",
        "non-negative",
    );
}

#[test]
fn odd_raw_dynamic_weights_are_rejected() {
    invalid_syndrome(
        &SyndromeData {
            defects: vec![0, 1],
            dynamic_weights: Some(vec![(0, 3)]),
            ..Default::default()
        },
        "dynamic weight 3 at edge index 0",
        "weights must be even",
    );
}

#[test]
fn floating_dynamic_weights_reject_invalid_values_on_advanced_and_update_paths() {
    use pecos_decoder_core::{AdvancedDecoder, DynamicWeightDecoder};
    for weight in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20] {
        let mut decoder = graph();
        for syndrome in [ndarray::array![0, 0], ndarray::array![1, 1]] {
            let result = AdvancedDecoder::decode_advanced(
                &mut decoder,
                &syndrome.view(),
                pecos_decoder_core::DecodingOptions {
                    edge_weights: Some(vec![(0, 0, weight)]),
                    ..Default::default()
                },
            );
            assert!(
                matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains(&weight.to_string()) && message.contains("edge index 0"))
            );
        }
        let result = DynamicWeightDecoder::update_edge_weights(&mut decoder, &[(0, 1)], &[weight]);
        assert!(
            matches!(result, Err(pecos_decoder_core::DecoderError::InvalidConfiguration(message)) if message.contains(&weight.to_string()) && message.contains("weight index 0"))
        );
        assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
    }
}

#[test]
fn floating_dynamic_weights_round_to_even_milliunits() {
    use pecos_decoder_core::AdvancedDecoder;
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(5),
        num_observables: 3,
        ..Default::default()
    })
    .unwrap();
    // Three disjoint paths between defects 0 and 3 cost 3x, x + 0.006,
    // and 0.020. x=0.002 selects A, x=0.004 selects B, and static x=1 selects C.
    decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
    decoder.add_edge(1, 2, &[], Some(1.0)).unwrap();
    decoder.add_edge(2, 3, &[], Some(1.0)).unwrap();
    decoder.add_edge(0, 4, &[1], Some(1.0)).unwrap();
    decoder.add_edge(4, 3, &[], Some(0.006)).unwrap();
    decoder.add_edge(0, 3, &[2], Some(0.020)).unwrap();
    let syndrome = ndarray::array![1, 0, 0, 1, 0];
    assert_eq!(decoder.decode(&syndrome.view()).unwrap().matched_edges, [5]);
    for (weight, expected_edges, expected_observable) in [
        (0.002, vec![0, 1, 2], [1, 0, 0]),
        (0.003, vec![0, 1, 2], [1, 0, 0]),
        (0.004, vec![3, 4], [0, 1, 0]),
    ] {
        let mut result = AdvancedDecoder::decode_advanced(
            &mut decoder,
            &syndrome.view(),
            pecos_decoder_core::DecodingOptions {
                edge_weights: Some((0..4).map(|i| (i, 0, weight)).collect()),
                ..Default::default()
            },
        )
        .unwrap()
        .result;
        result.matched_edges.sort_unstable();
        assert_eq!(result.matched_edges, expected_edges);
        assert_eq!(result.observable, expected_observable);
    }
    assert_eq!(
        decoder.decode(&syndrome.view()).unwrap().observable,
        [0, 0, 1]
    );
}

#[test]
fn nonfinite_static_weights_and_self_loops_are_invalid_graphs() {
    let mut decoder = graph();
    for weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for result in [
            decoder.add_edge(0, 1, &[], Some(weight)),
            decoder.add_boundary_edge(1, &[], Some(weight)),
        ] {
            assert!(
                matches!(result, Err(FusionBlossomError::InvalidGraph(message)) if message.contains(&weight.to_string()) && message.contains("pass a finite non-negative weight"))
            );
        }
        assert_eq!(decoder.num_edges(), 2);
        assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
    }
    assert!(
        matches!(decoder.add_edge(0,0,&[],Some(1.0)), Err(FusionBlossomError::InvalidGraph(message)) if message.contains("(0, 0)") && message.contains("distinct nodes"))
    );
    assert_eq!(decoder.num_edges(), 2);
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn parallel_solver_requires_partition_and_recovers_after_setting_it() {
    use pecos_fusion_blossom::SolverType;
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        solver_type: SolverType::Parallel,
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
    assert!(
        matches!(decoder.decode_advanced(SyndromeData::from_defects(vec![0,1])), Err(FusionBlossomError::Configuration(message)) if message.contains("Parallel") && message.contains("set a partition config"))
    );
    assert!(
        matches!(decoder.decode_to_obs_mask(&[1,1]), Err(FusionBlossomError::Configuration(message)) if message.contains("Parallel") && message.contains("set a partition config"))
    );
    decoder.set_partition_config(fusion_blossom::util::PartitionConfig::new(2));
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn node_count_overflow_is_rejected_by_standard_code_and_builder() {
    let config = FusionBlossomConfig {
        num_nodes: Some(usize::MAX),
        ..Default::default()
    };
    for code in standard_codes(3, 0.1, 500) {
        assert!(
            matches!(FusionBlossomDecoder::from_standard_code(code,config), Err(FusionBlossomError::Configuration(message)) if message.contains(&format!("num_nodes {}", usize::MAX)))
        );
    }
    assert!(
        matches!(FusionBlossomDecoder::builder().num_nodes(usize::MAX).build(), Err(FusionBlossomError::Configuration(message)) if message.contains(&format!("num_nodes {}", usize::MAX)))
    );
}

fn alternative_matching_graph() -> FusionBlossomDecoder {
    let mut decoder = graph();
    decoder.add_boundary_edge(1, &[], Some(3.0)).unwrap();
    decoder
}

fn assert_bound_message(
    message: &str,
    value: impl std::fmt::Display,
    bound: impl std::fmt::Display,
) {
    assert!(message.contains(&value.to_string()), "{message}");
    assert!(
        message.contains(&format!("max safe weight {bound}")),
        "{message}"
    );
    assert!(message.contains("pass a smaller weight"), "{message}");
}

#[test]
fn static_weights_above_safe_bound_are_rejected() {
    use fusion_blossom::util::Weight;
    let mut decoder = graph();
    let bound = Weight::MAX / 3; // Two detectors plus a possible boundary vertex.
    let weight = 1e16; // Scales to 1e19, above even the 64-bit library bound.
    for result in [
        decoder.add_edge(0, 1, &[], Some(weight)),
        decoder.add_boundary_edge(1, &[], Some(weight)),
    ] {
        let Err(FusionBlossomError::InvalidGraph(message)) = result else {
            panic!("expected InvalidGraph, got {result:?}");
        };
        assert_bound_message(&message, weight, bound);
    }
    assert_eq!(decoder.num_edges(), 2);
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn floating_dynamic_weights_above_safe_bound_are_rejected() {
    use fusion_blossom::util::Weight;
    use pecos_decoder_core::{AdvancedDecoder, DecoderError, DynamicWeightDecoder};
    let mut decoder = graph();
    let bound = Weight::MAX / 3;
    let weight = 1e16; // Scales to 1e19, above even the 64-bit library bound.
    let result = AdvancedDecoder::decode_advanced(
        &mut decoder,
        &ndarray::array![0, 0].view(),
        pecos_decoder_core::DecodingOptions {
            edge_weights: Some(vec![(0, 0, weight)]),
            ..Default::default()
        },
    );
    let Err(FusionBlossomError::Configuration(message)) = result else {
        panic!("expected Configuration, got {result:?}");
    };
    assert_bound_message(&message, weight, bound);
    let result = DynamicWeightDecoder::update_edge_weights(&mut decoder, &[(0, 1)], &[weight]);
    let Err(DecoderError::InvalidConfiguration(message)) = result else {
        panic!("expected InvalidConfiguration, got {result:?}");
    };
    assert_bound_message(&message, weight, bound);
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn raw_dynamic_weights_above_safe_bound_are_rejected() {
    use fusion_blossom::util::Weight;
    // A huge declared node count needs no node allocation before solving.
    // It lowers the bound to 2 so an i32 weight can exercise this check.
    let num_nodes = usize::try_from(Weight::MAX / 3).unwrap();
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(num_nodes),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
    for options in [false, true] {
        let data = SyndromeData {
            dynamic_weights: Some(vec![(0, 4)]),
            ..Default::default()
        };
        let result = if options {
            decoder.decode_with_options(data, DecodingOptions::default())
        } else {
            decoder.decode_advanced(data)
        };
        let Err(FusionBlossomError::InvalidSyndrome(message)) = result else {
            panic!("expected InvalidSyndrome, got {result:?}");
        };
        assert_bound_message(&message, 4, 2);
        assert_eq!(decoder.num_edges(), 1);
    }
}

#[test]
fn safe_bound_cannot_round_up_during_float_comparison() {
    use fusion_blossom::util::Weight;
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(1),
        ..Default::default()
    })
    .unwrap();
    let bound = Weight::MAX / 2;
    let rounded_bound = 2.0_f64.powi(62);
    let weight = rounded_bound / 1000.0;
    // With PECOS's 64-bit Weight, converting the bound to f64 rounds it up
    // by one. Comparing only floats would accept an overflowing integer weight.
    assert_eq!(bound, (1 << 62) - 1);
    assert_eq!(weight * 1000.0, rounded_bound);
    let result = decoder.add_boundary_edge(0, &[], Some(weight));
    let Err(FusionBlossomError::InvalidGraph(message)) = result else {
        panic!("expected InvalidGraph, got {result:?}");
    };
    assert_bound_message(&message, weight, bound);
}

#[test]
fn matching_weights_preserve_dev_clamp_cutoff_and_empty_syndrome() {
    use pecos_decoder_core::correlated_decoder::MatchingDecoder;
    let mut decoder = alternative_matching_graph();
    let baseline = decoder.decode_with_matching(&[1, 1]).unwrap();
    assert_eq!(baseline, (1, vec![0]));
    // Ignoring the first override retains edge 0's static cost of 1. Clamping
    // both boundary weights to 0.01 makes their combined cost 0.02 win instead.
    let mut minimum = decoder
        .decode_with_weights(&[1, 1], &[40.0, 0.01, 0.01])
        .unwrap();
    minimum.1.sort_unstable();
    assert_eq!(minimum, (0, vec![1, 2]));
    for weight in [-1.0, f64::NAN] {
        let mut actual = decoder
            .decode_with_weights(&[1, 1], &[40.0, weight, weight])
            .unwrap();
        actual.1.sort_unstable();
        assert_eq!(actual, minimum);
    }
    for weight in [40.0, 1e10, f64::INFINITY] {
        assert_eq!(
            decoder.decode_with_weights(&[1, 1], &[weight]).unwrap(),
            baseline
        );
    }
    assert_eq!(
        decoder.decode_with_weights(&[1, 1], &[39.998]).unwrap().0,
        0
    );
    // 0.011 scales to an odd 11 and rounds down to an even 10; the library
    // requires even weights, and the boundary pair (10 + 10) must win.
    let mut rounded = decoder
        .decode_with_weights(&[1, 1], &[40.0, 0.011, 0.011])
        .unwrap();
    rounded.1.sort_unstable();
    assert_eq!(rounded, minimum);
    assert_eq!(
        decoder
            .decode_with_weights(&[0, 0], &[f64::NAN; 4])
            .unwrap(),
        (0, vec![])
    );
    assert!(matches!(
        decoder.decode_with_weights(&[], &[]),
        Err(pecos_decoder_core::DecoderError::InvalidDimensions { .. })
    ));
}

#[test]
fn floating_dynamic_weights_must_fit_i32() {
    use pecos_decoder_core::{AdvancedDecoder, DecoderError, DynamicWeightDecoder};
    let mut decoder = graph();
    let weight = 1e10;
    let result = AdvancedDecoder::decode_advanced(
        &mut decoder,
        &ndarray::array![1, 1].view(),
        pecos_decoder_core::DecodingOptions {
            edge_weights: Some(vec![(0, 0, weight)]),
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(FusionBlossomError::Configuration(message)) if message.contains("10000000000") && message.contains("edge index 0") && message.contains("pass a smaller weight"))
    );
    let result = DynamicWeightDecoder::update_edge_weights(&mut decoder, &[(0, 1)], &[weight]);
    assert!(
        matches!(result, Err(DecoderError::InvalidConfiguration(message)) if message.contains("10000000000") && message.contains("weight index 0") && message.contains("pass a smaller weight"))
    );
    assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn failed_first_boundary_edge_preserves_graph_shape() {
    for weight in [f64::NAN, f64::INFINITY, -1.0, 1e16] {
        let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
            num_nodes: Some(2),
            ..Default::default()
        })
        .unwrap();
        decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
        assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
        assert!(matches!(
            decoder.add_boundary_edge(0, &[], Some(weight)),
            Err(FusionBlossomError::InvalidGraph(_))
        ));
        assert_eq!(decoder.boundary_node(), None);
        assert_eq!(decoder.num_nodes(), 2);
        assert_eq!(decoder.num_edges(), 1);
        assert_eq!(decoder.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
        decoder.add_boundary_edge(0, &[], Some(2.0)).unwrap();
        assert_eq!(decoder.boundary_node(), Some(2));
        assert_eq!(decoder.decode_to_obs_mask(&[1, 0]).unwrap(), 0);
    }
}

fn decoded_then_extended_graph(boundary: bool) -> (FusionBlossomDecoder, Vec<u8>) {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(2),
        num_observables: 2,
        ..Default::default()
    })
    .unwrap();
    let syndrome = if boundary {
        decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
        decoder.add_boundary_edge(0, &[], Some(3.0)).unwrap();
        vec![0, 1]
    } else {
        decoder.add_boundary_edge(0, &[0], Some(3.0)).unwrap();
        decoder.add_boundary_edge(1, &[], Some(4.0)).unwrap();
        vec![1, 1]
    };
    assert_eq!(decoder.decode_to_obs_mask(&syndrome).unwrap(), 1);
    if boundary {
        decoder.add_boundary_edge(1, &[1], Some(0.5)).unwrap();
    } else {
        decoder.add_edge(0, 1, &[1], Some(1.0)).unwrap();
    }
    (decoder, syndrome)
}

#[test]
fn graph_mutations_refresh_plain_decodes_and_observable_masks() {
    for boundary in [false, true] {
        let (mut decoder, syndrome) = decoded_then_extended_graph(boundary);
        assert_eq!(decoder.edge_obs_mask(0), 1);
        assert_eq!(decoder.edge_obs_mask(2), 2);
        assert_eq!(decoder.decode_to_obs_mask(&syndrome).unwrap(), 2);
        let result = decoder
            .decode(&ndarray::ArrayView1::from(&syndrome))
            .unwrap();
        assert_eq!(result.matched_edges, [2]);
        assert_eq!(result.observable, [0, 1]);
    }
}

#[test]
fn graph_mutations_refresh_erasure_and_dynamic_decodes() {
    for boundary in [false, true] {
        for erasure in [false, true] {
            let (mut decoder, syndrome) = decoded_then_extended_graph(boundary);
            let defects = syndrome
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v != 0).then_some(i))
                .collect();
            let data = if erasure {
                SyndromeData::with_erasures(defects, vec![2])
            } else {
                SyndromeData {
                    defects,
                    dynamic_weights: Some(vec![(2, 0)]),
                    ..Default::default()
                }
            };
            let result = decoder.decode_advanced(data).unwrap();
            assert_eq!(result.matched_edges, [2]);
            assert_eq!(result.observable, [0, 1]);
            assert_eq!(decoder.decode_to_obs_mask(&syndrome).unwrap(), 2);
        }
    }
}

#[test]
fn sparse_matrix_indices_are_checked_before_dense_conversion() {
    use pecos_decoder_core::{CheckMatrixDecoder, DecoderError};
    for (row, col) in [(2, 0), (0, 3), (usize::MAX, usize::MAX)] {
        for configured in [false, true] {
            let result = if configured {
                FusionBlossomDecoder::from_sparse_matrix_with_config(
                    vec![row],
                    vec![col],
                    (2, 3),
                    pecos_decoder_core::CheckMatrixConfig::default(),
                )
            } else {
                FusionBlossomDecoder::from_sparse_matrix(vec![row], vec![col], (2, 3))
            };
            assert!(
                matches!(result, Err(DecoderError::MatrixError(message)) if message.contains(&format!("({row}, {col})")) && message.contains("2x3"))
            );
        }
    }
    assert!(matches!(
        FusionBlossomDecoder::from_sparse_matrix(vec![0], vec![], (2, 3)),
        Err(DecoderError::MatrixError(_))
    ));
    let mut valid =
        FusionBlossomDecoder::from_sparse_matrix(vec![0, 1], vec![0, 0], (2, 1)).unwrap();
    assert_eq!(valid.decode_to_obs_mask(&[1, 1]).unwrap(), 1);
}

#[test]
fn sparse_matrix_unallocatable_shapes_are_errors() {
    use pecos_decoder_core::{CheckMatrixDecoder, DecoderError};
    for shape in [(usize::MAX, 2), (usize::MAX, 1), (usize::MAX, 0)] {
        assert!(
            matches!(FusionBlossomDecoder::from_sparse_matrix(vec![], vec![], shape), Err(DecoderError::MatrixError(message)) if message.contains(&format!("{}x{}",shape.0,shape.1)) && message.contains("pass a smaller shape"))
        );
    }
}

const BOUNDARYLESS_CHAIN: &str = "error(0.1) D0 D1 L0\nerror(0.1) D1 D2\n";

fn decode_parity_case(
    decoder: &mut FusionBlossomDecoder,
    syndrome: &[u8],
    fast: bool,
) -> Result<(), FusionBlossomError> {
    if fast {
        decoder.decode_to_obs_mask(syndrome).map(|_| ())
    } else {
        decoder
            .decode(&ndarray::ArrayView1::from(syndrome))
            .map(|_| ())
    }
}

fn assert_odd_component(result: Result<(), FusionBlossomError>, detectors: &str) {
    let Err(error @ FusionBlossomError::NoMatching { .. }) = result else {
        panic!("expected no matching, got {result:?}");
    };
    let message = error.to_string();
    // Like InvalidSyndrome, the converted message drops the variant's category prefix.
    let body = message
        .strip_prefix("Invalid syndrome pattern: ")
        .expect("NoMatching displays with the invalid-syndrome prefix");
    assert!(matches!(pecos_decoder_core::DecoderError::from(error),
        pecos_decoder_core::DecoderError::InvalidSyndrome(ref converted) if converted == body));
    assert_odd_component_message(&message, detectors);
}

fn assert_odd_component_message(message: &str, detectors: &str) {
    for text in [
        "odd number of detection events",
        "connected part of the matching graph with no boundary edge",
        "no matching exists",
        &format!("fired detectors: {detectors}"),
        "syndrome does not match the decoding graph",
        "graph is missing boundary edges",
    ] {
        assert!(message.contains(text), "{message:?} lacks {text:?}");
    }
}

#[test]
fn boundaryless_chain_rejects_odd_syndromes_before_every_solver() {
    use pecos_fusion_blossom::SolverType;
    for solver_type in [SolverType::Serial, SolverType::Legacy, SolverType::Parallel] {
        for fast in [false, true] {
            let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
                num_nodes: Some(3),
                solver_type,
                ..Default::default()
            })
            .unwrap();
            decoder.add_edge(0, 1, &[0], Some(1.0)).unwrap();
            decoder.add_edge(1, 2, &[], Some(1.0)).unwrap();
            if solver_type == SolverType::Parallel {
                decoder.set_partition_config(fusion_blossom::util::PartitionConfig::new(3));
            }
            for (syndrome, detectors) in [([1, 0, 0], "[0]"), ([1, 1, 1], "[0, 1, 2]")] {
                assert_odd_component(decode_parity_case(&mut decoder, &syndrome, fast), detectors);
                decode_parity_case(&mut decoder, &[1, 1, 0], fast).unwrap();
            }
        }
    }
    for fast in [false, true] {
        let mut decoder = FusionBlossomDecoder::from_dem(BOUNDARYLESS_CHAIN).unwrap();
        decode_parity_case(&mut decoder, &[1, 1, 0], fast).unwrap();
        assert_odd_component(decode_parity_case(&mut decoder, &[1, 0, 0], fast), "[0]");
        assert_odd_component(
            decode_parity_case(&mut decoder, &[1, 1, 1], fast),
            "[0, 1, 2]",
        );
        decode_parity_case(&mut decoder, &[0, 0, 0], fast).unwrap();
    }
}

#[test]
fn isolated_detector_is_checked_independently_of_boundary_components() {
    for fast in [false, true] {
        let mut decoder =
            FusionBlossomDecoder::from_dem("error(0.02) D0\nerror(0.03) D1\ndetector D2\n")
                .unwrap();
        for syndrome in [[0, 0, 1], [1, 0, 1]] {
            assert_odd_component(decode_parity_case(&mut decoder, &syndrome, fast), "[2]");
        }
        decode_parity_case(&mut decoder, &[1, 0, 0], fast).unwrap();
    }
}

#[test]
fn only_boundaryless_components_require_even_parity() {
    for fast in [false, true] {
        let mut decoder =
            FusionBlossomDecoder::from_dem("error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D2 D3\n")
                .unwrap();
        decode_parity_case(&mut decoder, &[0, 1, 0, 0], fast).unwrap();
        for syndrome in [[0, 0, 1, 0], [0, 1, 1, 0]] {
            assert_odd_component(decode_parity_case(&mut decoder, &syndrome, fast), "[2]");
        }
        decode_parity_case(&mut decoder, &[0, 0, 1, 1], fast).unwrap();
        decode_parity_case(&mut decoder, &[0, 1, 1, 1], fast).unwrap();
    }
}

#[test]
fn component_cache_tracks_boundary_and_ordinary_edges_after_rejection() {
    for fast in [false, true] {
        let mut decoder = FusionBlossomDecoder::from_dem(BOUNDARYLESS_CHAIN).unwrap();
        assert_odd_component(decode_parity_case(&mut decoder, &[1, 0, 0], fast), "[0]");
        decoder.add_boundary_edge(2, &[], Some(1.0)).unwrap();
        decode_parity_case(&mut decoder, &[1, 0, 0], fast).unwrap();

        let mut decoder =
            FusionBlossomDecoder::from_dem("error(0.1) D0\nerror(0.1) D1 D2\n").unwrap();
        decode_parity_case(&mut decoder, &[1, 0, 0], fast).unwrap();
        assert_odd_component(decode_parity_case(&mut decoder, &[0, 1, 0], fast), "[1]");
        decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
        decode_parity_case(&mut decoder, &[0, 1, 0], fast).unwrap();
    }
}

#[test]
fn standard_code_virtual_vertices_are_boundaries() {
    for code in standard_codes(3, 0.1, 500) {
        let mut decoder =
            FusionBlossomDecoder::from_standard_code(code, FusionBlossomConfig::default()).unwrap();
        assert!(decoder.virtual_vertices.len() > 1);
        let detector = (0..decoder.num_nodes())
            .find(|v| !decoder.virtual_vertices.contains(v))
            .unwrap();
        let mut syndrome = vec![0; decoder.num_nodes()];
        syndrome[detector] = 1;
        for fast in [false, true] {
            decode_parity_case(&mut decoder, &syndrome, fast).unwrap();
            // Rebuilding the initializer must not append a spurious boundary vertex.
            decoder.clear_solver_cache();
            decode_parity_case(&mut decoder, &syndrome, fast).unwrap();
        }
    }
}

#[test]
fn odd_component_message_is_sorted_deterministic_and_truncated() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(15),
        ..Default::default()
    })
    .unwrap();
    for vertex in 2..14 {
        decoder
            .add_edge(vertex, vertex + 1, &[], Some(1.0))
            .unwrap();
    }
    // Vertex 0 is unfired; vertex 1 and the long chain are both odd components.
    let defects = (1..15).rev().collect();
    let result = decoder.decode_advanced(SyndromeData::from_defects(defects));
    assert_odd_component(result.map(|_| ()), "[1]");
    let defects = (2..15).rev().collect();
    let result = decoder.decode_advanced(SyndromeData::from_defects(defects));
    assert_odd_component(
        result.map(|_| ()),
        "[2, 3, 4, 5, 6, 7, 8, 9, 10, 11] (first 10 of 13 total)",
    );
    let mut syndrome = vec![1; 15];
    syndrome[..2].fill(0);
    assert_odd_component(
        decode_parity_case(&mut decoder, &syndrome, true),
        "[2, 3, 4, 5, 6, 7, 8, 9, 10, 11] (first 10 of 13 total)",
    );
}

#[test]
fn parity_uses_zero_weight_erased_and_dynamic_edges() {
    let mut decoder = FusionBlossomDecoder::from_dem(BOUNDARYLESS_CHAIN).unwrap();
    for data in [
        SyndromeData::with_erasures(vec![0, 2], vec![0, 1]),
        SyndromeData {
            defects: vec![0, 2],
            dynamic_weights: Some(vec![(0, 0), (1, 0)]),
            ..Default::default()
        },
    ] {
        decoder.decode_advanced(data.clone()).unwrap();
        let odd = SyndromeData {
            defects: vec![0],
            ..data
        };
        assert_odd_component(decoder.decode_advanced(odd).map(|_| ()), "[0]");
    }
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(3),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
    decoder.add_edge(1, 2, &[], Some(0.0)).unwrap();
    for fast in [false, true] {
        decode_parity_case(&mut decoder, &[1, 0, 1], fast).unwrap();
        assert_odd_component(decode_parity_case(&mut decoder, &[0, 1, 0], fast), "[1]");
    }
}

#[test]
fn defect_validation_precedes_component_parity() {
    let mut decoder = FusionBlossomDecoder::from_dem(BOUNDARYLESS_CHAIN).unwrap();
    for (defects, expected) in [
        (vec![0, 0, 1], "duplicate defect index 0"),
        (vec![0, 3], "defect index 3 is out of range"),
    ] {
        let result = decoder.decode_advanced(SyndromeData::from_defects(defects));
        assert!(
            matches!(result, Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains(expected))
        );
    }
}

#[test]
fn trait_decode_routes_preserve_odd_component_errors() {
    use pecos_decoder_core::correlated_decoder::MatchingDecoder;
    use pecos_decoder_core::erasure::ObservableErasureDecoder;
    use pecos_decoder_core::{AdvancedDecoder, Decoder, ErasureDecoder, ObservableDecoder};

    let mut decoder = FusionBlossomDecoder::from_dem(BOUNDARYLESS_CHAIN).unwrap();
    let syndrome = [1, 0, 0];
    let view = ndarray::ArrayView1::from(&syndrome);
    for result in [
        Decoder::decode(&mut decoder, &view).map(|_| ()),
        ErasureDecoder::decode_with_erasures(&mut decoder, &view, &[0]).map(|_| ()),
        AdvancedDecoder::decode_advanced(
            &mut decoder,
            &view,
            pecos_decoder_core::DecodingOptions::default(),
        )
        .map(|_| ()),
    ] {
        assert_odd_component(result, "[0]");
    }
    for result in [
        decoder.decode_obs(&syndrome).map(|_| ()),
        ObservableErasureDecoder::decode_with_erasures(&mut decoder, &syndrome, &[]).map(|_| ()),
        ObservableErasureDecoder::decode_with_erasures(&mut decoder, &syndrome, &[0]).map(|_| ()),
        decoder.decode_with_matching(&syndrome).map(|_| ()),
        decoder
            .decode_with_weights(&syndrome, &[0.0, 0.0])
            .map(|_| ()),
    ] {
        let Err(pecos_decoder_core::DecoderError::InvalidSyndrome(message)) = result else {
            panic!("expected core invalid syndrome, got {result:?}");
        };
        assert_odd_component_message(&message, "[0]");
    }
}

#[test]
fn k_mwpm_propagates_boundaryless_odd_syndromes() {
    use pecos_decoder_core::ObservableDecoder;
    use pecos_decoder_core::k_mwpm::{KMwpmConfig, KMwpmDecoder};

    for (dem, syndrome, detectors) in [
        (BOUNDARYLESS_CHAIN, [1, 0, 0], "[0]"),
        (BOUNDARYLESS_CHAIN, [1, 1, 1], "[0, 1, 2]"),
        (
            "error(0.02) D0\nerror(0.03) D1\ndetector D2\n",
            [0, 0, 1],
            "[2]",
        ),
    ] {
        let decoder = FusionBlossomDecoder::from_dem(dem).unwrap();
        let mut decoder = KMwpmDecoder::new(decoder, KMwpmConfig::default()).unwrap();
        let result = decoder.decode_obs(&syndrome);
        let Err(pecos_decoder_core::DecoderError::InvalidSyndrome(message)) = result else {
            panic!("expected core invalid syndrome, got {result:?}");
        };
        assert_odd_component_message(&message, detectors);
    }
}

#[test]
fn standard_code_virtual_defects_are_rejected_on_both_paths() {
    let mut decoder = FusionBlossomDecoder::from_standard_code(
        StandardCode::CodeCapacityPlanar {
            d: 3,
            p: 0.1,
            max_half_weight: 500,
        },
        FusionBlossomConfig::default(),
    )
    .unwrap();
    let detector = (0..decoder.num_nodes())
        .find(|v| !decoder.virtual_vertices.contains(v))
        .unwrap();
    let mut virtual_vertices = decoder.virtual_vertices.clone();
    virtual_vertices.sort_unstable();
    // With detector 0 also fired, these give the syndromes {0, 2} and
    // {0, 2, 3, 6, 7, 10, 11} for the upstream d=3 planar code.
    for virtual_defects in [vec![virtual_vertices[0]], virtual_vertices] {
        let mut syndrome = vec![0; decoder.num_nodes()];
        syndrome[detector] = 1;
        for &vertex in &virtual_defects {
            syndrome[vertex] = 1;
        }
        for fast in [false, true] {
            let result = decode_parity_case(&mut decoder, &syndrome, fast);
            let Err(FusionBlossomError::InvalidSyndrome(message)) = result else {
                panic!("expected invalid virtual defects, got {result:?}");
            };
            assert!(
                message.contains(&format!("virtual defect indices: {virtual_defects:?}")),
                "{message}"
            );
            assert!(message.contains("virtual (boundary) vertices cannot be detection events"));
            assert!(message.contains("pass defects only on detector vertices"));
        }
        syndrome.fill(0);
        syndrome[detector] = 1;
        decode_parity_case(&mut decoder, &syndrome, true).unwrap();
    }
}

#[test]
fn virtual_defect_validation_is_sorted_truncated_and_follows_index_validation() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(14),
        ..Default::default()
    })
    .unwrap();
    // Vertex 0 is a boundaryless component. Virtual defects must be rejected before its parity.
    decoder.virtual_vertices.extend(1..14);
    for (defects, expected) in [
        (
            (0..14).rev().collect(),
            "virtual defect indices: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (first 10 of 13 total)",
        ),
        (vec![1, 1], "duplicate defect index 1"),
        (vec![1, 14], "defect index 14 is out of range"),
    ] {
        let result = decoder.decode_advanced(SyndromeData::from_defects(defects));
        assert!(
            matches!(result, Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains(expected))
        );
    }
    let result = decoder.decode_to_obs_mask(&[1; 14]);
    assert!(
        matches!(result, Err(FusionBlossomError::InvalidSyndrome(message)) if message.contains("virtual defect indices: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (first 10 of 13 total)"))
    );
}

#[test]
fn no_matching_retains_every_detector_for_relabeling() {
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(13),
        ..Default::default()
    })
    .unwrap();
    for vertex in 0..12 {
        decoder
            .add_edge(vertex, vertex + 1, &[], Some(1.0))
            .unwrap();
    }
    let result = decoder.decode_advanced(SyndromeData::from_defects((0..13).rev().collect()));
    let Err(FusionBlossomError::NoMatching { detectors }) = result else {
        panic!("expected structured no matching, got {result:?}");
    };
    assert_eq!(detectors, (0..13).collect::<Vec<_>>());
}

#[test]
fn logical_inner_shot_is_global() {
    use pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder;
    let mut decoder =
        LogicalSubgraphDecoder::from_membership("error(0.1) D0 D1 L0", &[vec![0, 1]], |graph| {
            Ok(Box::new(FusionBlossomDecoder::from_matching_graph(graph)?))
        })
        .unwrap();
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0, 0], vec![1, 0]], &[], 50)
        .unwrap_err();
    assert!(matches!(
        error,
        pecos_decoder_core::DecoderError::Shot { shot: 51, .. }
    ));
    assert!(error.to_string().contains("shot 51:"));
}
