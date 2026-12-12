//! Size and index regressions for #1776. Huge solve-time allocations are excluded.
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
    // It lowers the bound to 1 so an i32 weight can exercise this check.
    let num_nodes = usize::try_from(Weight::MAX / 2).unwrap();
    let mut decoder = FusionBlossomDecoder::new(FusionBlossomConfig {
        num_nodes: Some(num_nodes),
        ..Default::default()
    })
    .unwrap();
    decoder.add_edge(0, 1, &[], Some(0.0)).unwrap();
    for options in [false, true] {
        let data = SyndromeData {
            dynamic_weights: Some(vec![(0, 2)]),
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
        assert_bound_message(&message, 2, 1);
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
