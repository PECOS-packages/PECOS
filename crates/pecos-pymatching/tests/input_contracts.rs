//! Regression coverage for #1628, #1775 and #1777.
use pecos_pymatching::{
    BatchConfig, CheckMatrix, CheckMatrixConfig, EdgeConfig, MergeStrategy, PyMatchingConfig,
    PyMatchingDecoder, PyMatchingEdge, PyMatchingError, PyMatchingNode, pymatching_from_petgraph,
    pymatching_to_petgraph,
};

fn graph(nodes: usize, observables: usize) -> PyMatchingDecoder {
    PyMatchingDecoder::new(PyMatchingConfig {
        num_nodes: Some(nodes),
        num_observables: observables,
        ..Default::default()
    })
    .unwrap()
}

fn probe(explicit: bool, observables: usize) -> PyMatchingDecoder {
    let mut decoder = graph(2, observables);
    for (a, b, obs, p) in [
        (0, None, 0, 0.0001_f64),
        (0, Some(1), 1, 0.3),
        (1, None, 2, 0.3),
    ] {
        let weight = explicit.then(|| ((1.0 - p) / p).ln());
        let probability = (!explicit).then_some(p);
        match b {
            Some(b) => decoder.add_edge(a, b, &[obs], weight, probability, None),
            None => decoder.add_boundary_edge(a, &[obs], weight, probability, None),
        }
        .unwrap();
    }
    decoder
}

#[test]
fn derived_weights_match_explicit_weights_on_every_decode_path() {
    let expected_weight = 2.0 * (0.7_f64 / 0.3).ln();
    for observables in [3, 65] {
        for explicit in [true, false] {
            let mut decoder = probe(explicit, observables);
            let mut expected = vec![0; observables];
            expected[1..3].fill(1);
            let result = decoder.decode(&[1, 0]).unwrap();
            assert_eq!(result.observable, expected);
            assert!((result.weight - expected_weight).abs() < 1e-5, "{result:?}");
            let mut buffer = vec![0; observables];
            let weight = decoder.decode_into(&[1, 0], &mut buffer).unwrap();
            assert_eq!(buffer, expected);
            assert!((weight - expected_weight).abs() < 1e-5);
            for packed in [false, true] {
                let batch = decoder
                    .decode_batch_with_config(
                        &[1, 0],
                        1,
                        2,
                        BatchConfig {
                            bit_packed_output: packed,
                            return_weights: true,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert!((batch.weights[0] - expected_weight).abs() < 1e-5);
                if packed {
                    let mut packed_expected = vec![0; observables.div_ceil(8)];
                    packed_expected[0] = 6;
                    assert_eq!(batch.predictions[0], packed_expected);
                } else {
                    assert_eq!(batch.predictions[0], expected);
                }
            }
        }
    }
    let edge = probe(false, 3).get_edge_data(0, 1).unwrap();
    assert!((edge.weight - (0.7_f64 / 0.3).ln()).abs() < 1e-14);
    assert_eq!(edge.error_probability, Some(0.3));
}

#[test]
fn explicit_weights_and_endpoint_probabilities_are_preserved() {
    for p in [0.0, 0.1, 1.0] {
        let mut decoder = graph(2, 2);
        decoder
            .add_edge_with_config(
                0,
                1,
                &[0],
                EdgeConfig {
                    weight: Some(2.75),
                    error_probability: Some(p),
                    ..Default::default()
                },
            )
            .unwrap();
        decoder
            .add_boundary_edge(1, &[1], Some(1.25), Some(p), None)
            .unwrap();
        let edge = decoder.get_edge_data(0, 1).unwrap();
        assert!((edge.weight - 2.75).abs() < f64::EPSILON);
        assert_eq!(edge.error_probability, Some(p));
        let edge = decoder.get_boundary_edge_data(1).unwrap();
        assert!((edge.weight - 1.25).abs() < f64::EPSILON);
        assert_eq!(edge.error_probability, Some(p));
    }
}

fn configuration<T>(result: Result<T, PyMatchingError>, value: &str) {
    configuration_guidance(result, value, "pass");
}

fn configuration_guidance<T>(result: Result<T, PyMatchingError>, value: &str, guidance: &str) {
    assert!(
        matches!(result.err(), Some(PyMatchingError::Configuration(message)) if message.contains(value) && message.contains(guidance)),
        "expected Configuration naming {value}"
    );
}

#[test]
fn invalid_edge_values_are_rejected_on_direct_and_builder_paths() {
    for (weight, probability, value) in [
        (None, Some(f64::NAN), "NaN"),
        (None, Some(-0.1), "-0.1"),
        (None, Some(1.5), "1.5"),
        (None, Some(f64::INFINITY), "inf"),
        (None, Some(0.0), "cannot be derived"),
        (None, Some(1.0), "cannot be derived"),
        (Some(f64::NAN), Some(0.1), "NaN"),
        (Some(f64::INFINITY), None, "inf"),
        (Some(f64::NEG_INFINITY), None, "-inf"),
    ] {
        let guidance = if weight.is_some() {
            "pass a finite weight"
        } else if probability
            .is_some_and(|p| p.to_bits() == 0.0_f64.to_bits() || p.to_bits() == 1.0_f64.to_bits())
        {
            "a weight cannot be derived"
        } else {
            "pass a probability in [0, 1] or omit it"
        };
        let mut decoder = graph(2, 1);
        configuration_guidance(
            decoder.add_edge(0, 1, &[0], weight, probability, None),
            value,
            guidance,
        );
        configuration_guidance(
            decoder.add_boundary_edge(0, &[0], weight, probability, None),
            value,
            guidance,
        );
        configuration_guidance(
            decoder.add_edge_with_config(
                0,
                1,
                &[0],
                EdgeConfig {
                    weight,
                    error_probability: probability,
                    ..Default::default()
                },
            ),
            value,
            guidance,
        );
        configuration_guidance(
            PyMatchingDecoder::builder()
                .nodes(2)
                .add_edge(0, 1, vec![0], weight, probability)
                .build(),
            value,
            guidance,
        );
        configuration_guidance(
            PyMatchingDecoder::builder()
                .nodes(2)
                .add_boundary_edge(0, vec![0], weight, probability)
                .build(),
            value,
            guidance,
        );
        assert_eq!(decoder.num_edges(), 0);
    }
}

#[test]
fn builder_and_check_matrix_derive_absent_weights() {
    let expected = (0.9_f64 / 0.1).ln();
    for decoder in [
        PyMatchingDecoder::builder()
            .nodes(2)
            .add_edge(0, 1, vec![0], None, Some(0.1))
            .build()
            .unwrap(),
        PyMatchingDecoder::builder()
            .nodes(2)
            .add_edge_chain(0..2, None, Some(0.1))
            .build()
            .unwrap(),
        PyMatchingDecoder::builder()
            .repetition_code(2, 0.1)
            .build()
            .unwrap(),
        PyMatchingDecoder::builder()
            .square_lattice(2, 2, 0.1)
            .build()
            .unwrap(),
    ] {
        assert!((decoder.get_edge_data(0, 1).unwrap().weight - expected).abs() < 1e-14);
    }
    let decoder = PyMatchingDecoder::builder()
        .nodes(1)
        .add_boundary_edge(0, vec![0], None, Some(0.1))
        .build()
        .unwrap();
    assert!((decoder.get_boundary_edge_data(0).unwrap().weight - expected).abs() < 1e-14);
    let matrix = CheckMatrix::new(2, 3, vec![0, 0, 1, 1], vec![0, 1, 1, 2]);
    let decoder = PyMatchingDecoder::from_check_matrix_with_config(
        &matrix,
        CheckMatrixConfig {
            repetitions: 3,
            error_probabilities: Some(vec![0.1; 3]),
            measurement_error_probabilities: Some(vec![0.2, 0.3]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!((decoder.get_boundary_edge_data(0).unwrap().weight - expected).abs() < 1e-14);
    assert!((decoder.get_edge_data(0, 1).unwrap().weight - expected).abs() < 1e-14);
    assert!((decoder.get_edge_data(0, 2).unwrap().weight - (0.8_f64 / 0.2).ln()).abs() < 1e-14);
    assert_eq!(
        decoder.get_edge_data(1, 3).unwrap().error_probability,
        Some(0.3)
    );
    let mut decoder = graph(2, 1);
    decoder
        .add_edge_with_config(
            0,
            1,
            &[0],
            EdgeConfig {
                error_probability: Some(0.1),
                ..Default::default()
            },
        )
        .unwrap();
    assert!((decoder.get_edge_data(0, 1).unwrap().weight - expected).abs() < 1e-14);
}

#[test]
fn check_matrix_rejects_invalid_values_including_unused_columns() {
    let matrix = CheckMatrix::new(2, 2, vec![0], vec![0]);
    for value in [f64::NAN, -0.1, 1.5] {
        configuration_guidance(
            PyMatchingDecoder::from_check_matrix_with_config(
                &matrix,
                CheckMatrixConfig {
                    error_probabilities: Some(vec![0.1, value]),
                    ..Default::default()
                },
            ),
            &value.to_string(),
            "pass a probability in [0, 1] or omit it",
        );
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        configuration_guidance(
            PyMatchingDecoder::from_check_matrix_with_config(
                &matrix,
                CheckMatrixConfig {
                    weights: Some(vec![1.0, value]),
                    ..Default::default()
                },
            ),
            &value.to_string(),
            "pass a finite weight",
        );
        configuration_guidance(
            PyMatchingDecoder::from_check_matrix_with_config(
                &matrix,
                CheckMatrixConfig {
                    repetitions: 3,
                    timelike_weights: Some(vec![1.0, value]),
                    ..Default::default()
                },
            ),
            &value.to_string(),
            "pass a finite weight",
        );
    }
    configuration_guidance(
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                repetitions: 3,
                measurement_error_probabilities: Some(vec![0.1, f64::NAN]),
                ..Default::default()
            },
        ),
        "NaN",
        "pass a probability in [0, 1] or omit it",
    );
    // Upstream does not read measurement probabilities for one round.
    PyMatchingDecoder::from_check_matrix_with_config(
        &matrix,
        CheckMatrixConfig {
            measurement_error_probabilities: Some(vec![f64::NAN]),
            ..Default::default()
        },
    )
    .unwrap();
}

#[test]
fn petgraph_preserves_weights_and_all_valid_probabilities() {
    let mut decoder = graph(4, 3);
    for (i, p) in [Some(0.0), Some(1.0), None].into_iter().enumerate() {
        decoder
            .add_edge(i, i + 1, &[i], Some(2.5), p, None)
            .unwrap();
    }
    let (mut exported, _) = pymatching_to_petgraph(&decoder);
    let imported =
        pymatching_from_petgraph(&exported, &std::collections::HashSet::new(), 3).unwrap();
    for (i, probability) in [Some(0.0), Some(1.0), None].into_iter().enumerate() {
        let edge = imported.get_edge_data(i, i + 1).unwrap();
        assert_eq!(edge.error_probability, probability);
        assert!((edge.weight - 2.5).abs() < f64::EPSILON);
        assert_eq!(
            decoder.get_edge_data(i, i + 1).unwrap(),
            imported.get_edge_data(i, i + 1).unwrap()
        );
    }
    exported.edge_weights_mut().next().unwrap().weight = f64::NAN;
    configuration(
        pymatching_from_petgraph(&exported, &std::collections::HashSet::new(), 3),
        "NaN",
    );
    let mut invalid = petgraph::graph::UnGraph::new_undirected();
    let a = invalid.add_node(PyMatchingNode {
        id: 0,
        is_boundary: false,
    });
    let b = invalid.add_node(PyMatchingNode {
        id: 1,
        is_boundary: false,
    });
    invalid.add_edge(
        a,
        b,
        PyMatchingEdge {
            weight: 1.0,
            observables: vec![],
            error_probability: Some(-0.1),
        },
    );
    configuration(
        pymatching_from_petgraph(&invalid, &std::collections::HashSet::new(), 1),
        "-0.1",
    );
}

#[test]
fn shared_boundary_matches_virtual_for_single_and_pair_syndromes() {
    let matrix = CheckMatrix::new(2, 4, vec![0, 0, 0, 1, 1], vec![0, 1, 2, 2, 3]);
    for repetitions in [1, 3] {
        let config = CheckMatrixConfig {
            repetitions,
            weights: Some(vec![2.41, 0.73, 1.91, 4.37]),
            timelike_weights: Some(vec![0.41, 0.97]),
            ..Default::default()
        };
        let mut virtual_graph =
            PyMatchingDecoder::from_check_matrix_with_config(&matrix, config.clone()).unwrap();
        let mut shared = PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                use_virtual_boundary: false,
                ..config
            },
        )
        .unwrap();
        let detectors = 2 * repetitions;
        assert_eq!(
            (virtual_graph.num_nodes(), virtual_graph.num_detectors()),
            (detectors, detectors)
        );
        assert_eq!(
            (shared.num_nodes(), shared.num_detectors()),
            (detectors + 1, detectors)
        );
        assert_eq!(shared.get_boundary(), vec![detectors]);
        assert_eq!(virtual_graph.get_boundary(), [] as [usize; 0]);
        // Two row-0 single columns merge to the lighter column 1 in each round.
        // Each round retains three spacelike edges; two timelike edges join rounds.
        assert_eq!(shared.num_edges(), 3 * repetitions + 2 * (repetitions - 1));
        assert_eq!(shared.num_edges(), virtual_graph.num_edges());
        assert_eq!(
            (0..detectors)
                .filter(|&n| shared.has_edge(n, detectors))
                .count(),
            2 * repetitions
        );
        let mut single = vec![0; detectors];
        single[0] = 1;
        let absolute = shared.decode(&single).unwrap();
        // Column 1 alone costs 0.73; column 0 costs 2.41, and any detour adds positive cost.
        assert_eq!(absolute.observable, [0, 1, 0, 0]);
        assert!((absolute.weight - 0.73).abs() < 1e-5);
        for a in 0..detectors {
            assert!(virtual_graph.has_boundary_edge(a));
            assert!(!shared.has_boundary_edge(a));
            assert!(shared.has_edge(a, detectors));
            for b in a..detectors {
                let mut syndrome = vec![0; detectors];
                syndrome[a] = 1;
                syndrome[b] = 1;
                let expected = virtual_graph.decode(&syndrome).unwrap();
                let actual = shared.decode(&syndrome).unwrap();
                assert_eq!(
                    actual.observable, expected.observable,
                    "repetitions={repetitions}, syndrome={syndrome:?}"
                );
                assert!((actual.weight - expected.weight).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn no_single_detector_column_creates_no_boundary_node() {
    let matrix = CheckMatrix::new(2, 1, vec![0, 1], vec![0, 0]);
    for repetitions in [1, 3] {
        let decoder = PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                repetitions,
                use_virtual_boundary: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            (decoder.num_nodes(), decoder.num_detectors()),
            (2 * repetitions, 2 * repetitions)
        );
        assert_eq!(decoder.get_boundary(), [] as [usize; 0]);
    }
}

#[test]
fn shared_boundary_count_overflow_is_configuration() {
    let matrix = CheckMatrix::new(3, 1, vec![0], vec![0]);
    configuration(
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                repetitions: usize::MAX / 3,
                use_virtual_boundary: false,
                ..Default::default()
            },
        ),
        "3 rows times",
    );
}

#[test]
fn noise_rejects_missing_probability_before_allocating() {
    for boundary in [false, true] {
        let mut decoder = graph(2, usize::MAX);
        if boundary {
            decoder
                .add_boundary_edge(0, &[0], Some(1.0), None, None)
                .unwrap();
        } else {
            decoder.add_edge(0, 1, &[0], Some(1.0), None, None).unwrap();
        }
        decoder
            .add_boundary_edge(1, &[1], None, Some(0.3), None)
            .unwrap();
        assert!(!decoder.all_edges_have_error_probabilities());
        let error = decoder.add_noise(1, 42).unwrap_err();
        let edge = if boundary {
            "boundary edge at node 0"
        } else {
            "edge (0, 1)"
        };
        assert!(
            matches!(error, PyMatchingError::InvalidGraph(ref message) if message.contains(edge) && message.contains("give every edge a probability or call set_all_error_probabilities")),
            "{error:?}"
        );
    }
}

#[test]
fn noise_recovers_after_independent_merge_and_probability_override() {
    let mut decoder = graph(2, 1);
    decoder.add_edge(0, 1, &[0], Some(1.0), None, None).unwrap();
    decoder
        .add_edge(
            0,
            1,
            &[0],
            None,
            Some(0.2),
            Some(MergeStrategy::Independent),
        )
        .unwrap();
    assert!(!decoder.all_edges_have_error_probabilities());
    decoder.set_all_error_probabilities(0.4).unwrap();
    assert!(decoder.all_edges_have_error_probabilities());
    let noise = decoder.add_noise(64, 42).unwrap();
    assert!(noise.errors.iter().any(|e| e[0] == 1));
    assert!(noise.errors.iter().any(|e| e[0] == 0));
}

#[test]
fn noise_rejects_missing_measurement_probabilities() {
    let matrix = CheckMatrix::new(2, 3, vec![0, 0, 1, 1], vec![0, 1, 1, 2]);
    let decoder = PyMatchingDecoder::from_check_matrix_with_config(
        &matrix,
        CheckMatrixConfig {
            repetitions: 3,
            error_probabilities: Some(vec![0.1; 3]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        matches!(decoder.add_noise(8, 42), Err(PyMatchingError::InvalidGraph(message)) if message.contains("edge (0, 2)"))
    );
}

#[test]
fn noise_probability_endpoints_always_or_never_fire() {
    let mut decoder = graph(2, 2);
    decoder
        .add_edge(0, 1, &[0], Some(1.0), Some(1.0), None)
        .unwrap();
    decoder
        .add_boundary_edge(0, &[1], Some(2.0), Some(0.0), None)
        .unwrap();
    assert!(decoder.all_edges_have_error_probabilities());
    let noise = decoder.add_noise(16, 42).unwrap();
    for (error, syndrome) in noise.errors.iter().zip(&noise.syndromes) {
        let mut expected = vec![0; 64];
        expected[0] = 1;
        assert_eq!(*error, expected);
        assert_eq!(*syndrome, [1, 1]);
    }
}

#[test]
fn shared_boundary_builder_and_trait_constructors() {
    use pecos_decoder_core::CheckMatrixDecoder;
    let matrix = CheckMatrix::new(2, 3, vec![0, 0, 1, 1], vec![0, 1, 1, 2]);
    let dense = ndarray::array![[1, 1, 0], [0, 1, 1]];
    for repetitions in [1, 3] {
        let config = CheckMatrixConfig {
            repetitions,
            use_virtual_boundary: false,
            weights: Some(vec![0.73, 1.91, 4.37]),
            timelike_weights: Some(vec![0.41, 0.97]),
            ..Default::default()
        };
        for mut decoder in [
            PyMatchingDecoder::builder()
                .from_check_matrix(&matrix, Some(config.clone()))
                .unwrap(),
            PyMatchingDecoder::from_dense_matrix_with_config(&dense.view(), config.clone())
                .unwrap(),
            PyMatchingDecoder::from_sparse_matrix_with_config(
                vec![0, 0, 1, 1],
                vec![0, 1, 1, 2],
                (2, 3),
                config,
            )
            .unwrap(),
        ] {
            let detectors = 2 * repetitions;
            assert_eq!(decoder.num_detectors(), detectors);
            assert_eq!(decoder.num_nodes(), detectors + 1);
            assert_eq!(decoder.get_boundary(), [detectors]);
            assert!(!decoder.has_boundary_edge(0));
            let mut syndrome = vec![0; detectors];
            syndrome[0] = 1;
            let result = decoder.decode(&syndrome).unwrap();
            assert_eq!(result.observable, [1, 0, 0]);
            assert!((result.weight - 0.73).abs() < 1e-5);
        }
    }
}

#[test]
fn used_columns_require_derivable_weights_but_empty_columns_do_not() {
    let matrix = CheckMatrix::new(1, 2, vec![0], vec![0]);
    for p in [0.0, 1.0] {
        configuration_guidance(
            PyMatchingDecoder::from_check_matrix_with_config(
                &matrix,
                CheckMatrixConfig {
                    error_probabilities: Some(vec![p, 0.3]),
                    ..Default::default()
                },
            ),
            &p.to_string(),
            "a weight cannot be derived",
        );
        let decoder = PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                error_probabilities: Some(vec![0.3, p]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(decoder.num_edges(), 1);
    }
}

#[test]
fn timelike_inputs_are_read_only_for_multiple_rounds() {
    let matrix = CheckMatrix::new(2, 1, vec![0, 1], vec![0, 0]);
    for p in [-0.1, 1.5, 0.0, 1.0] {
        let config = CheckMatrixConfig {
            repetitions: 3,
            measurement_error_probabilities: Some(vec![p; 2]),
            ..Default::default()
        };
        configuration_guidance(
            PyMatchingDecoder::from_check_matrix_with_config(&matrix, config.clone()),
            &p.to_string(),
            if p.to_bits() == 0.0_f64.to_bits() || p.to_bits() == 1.0_f64.to_bits() {
                "a weight cannot be derived"
            } else {
                "pass a probability in [0, 1] or omit it"
            },
        );
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                repetitions: 1,
                ..config
            },
        )
        .unwrap();
    }
    for weights in [vec![f64::NAN; 2], vec![1.0], vec![f64::NEG_INFINITY]] {
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                timelike_weights: Some(weights.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            PyMatchingDecoder::from_check_matrix_with_config(
                &matrix,
                CheckMatrixConfig {
                    repetitions: 3,
                    timelike_weights: Some(weights),
                    ..Default::default()
                }
            ),
            Err(PyMatchingError::Configuration(_))
        ));
    }
}

#[test]
fn derived_weights_match_setter_and_dem_bit_for_bit() {
    for p in [0.1, 0.2, 0.3, 0.37] {
        let mut decoder = graph(2, 1);
        decoder.add_edge(0, 1, &[0], None, Some(p), None).unwrap();
        let before = decoder.get_edge_data(0, 1).unwrap().weight.to_bits();
        decoder.set_all_error_probabilities(p).unwrap();
        assert_eq!(
            before,
            decoder.get_edge_data(0, 1).unwrap().weight.to_bits()
        );
        let dem = PyMatchingDecoder::from_dem(&format!("error({p}) D0 D1 L0")).unwrap();
        assert_eq!(before, dem.get_edge_data(0, 1).unwrap().weight.to_bits());
    }
}

#[test]
fn subnormal_probabilities_require_explicit_weights() {
    let p = f64::from_bits(1);
    let mut decoder = graph(2, 1);
    configuration_guidance(
        decoder.add_edge(0, 1, &[0], None, Some(p), None),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    configuration_guidance(
        decoder.add_boundary_edge(0, &[0], None, Some(p), None),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    configuration_guidance(
        PyMatchingDecoder::builder()
            .nodes(2)
            .add_edge(0, 1, vec![0], None, Some(p))
            .build(),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    let matrix = CheckMatrix::new(2, 1, vec![0, 1], vec![0, 0]);
    configuration_guidance(
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                error_probabilities: Some(vec![p]),
                ..Default::default()
            },
        ),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    configuration_guidance(
        PyMatchingDecoder::from_check_matrix_with_config(
            &matrix,
            CheckMatrixConfig {
                repetitions: 3,
                measurement_error_probabilities: Some(vec![p; 2]),
                ..Default::default()
            },
        ),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    decoder
        .add_edge(0, 1, &[0], Some(2.0), Some(p), None)
        .unwrap();
    let before = decoder.get_edge_data(0, 1).unwrap();
    configuration_guidance(
        decoder.set_all_error_probabilities(p),
        &p.to_string(),
        "pass a finite weight explicitly",
    );
    assert_eq!(before, decoder.get_edge_data(0, 1).unwrap());
    assert_eq!(decoder.decode(&[1, 1]).unwrap().observable, [1]);
}

#[test]
fn builder_presets_reject_invalid_sizes_without_panicking() {
    configuration_guidance(
        PyMatchingDecoder::builder().repetition_code(0, 0.1).build(),
        "size 0",
        "pass at least 1",
    );
    for (width, height) in [(0, 0), (0, 2), (2, 0)] {
        configuration_guidance(
            PyMatchingDecoder::builder()
                .square_lattice(width, height, 0.1)
                .build(),
            &format!("width {width} and height {height}"),
            "pass at least 1",
        );
    }
    configuration_guidance(
        PyMatchingDecoder::builder()
            .square_lattice(usize::MAX, 2, 0.1)
            .build(),
        &usize::MAX.to_string(),
        "pass smaller dimensions",
    );
    let single = PyMatchingDecoder::builder()
        .repetition_code(1, 0.1)
        .build()
        .unwrap();
    assert_eq!(
        (
            single.num_nodes(),
            single.num_edges(),
            single.num_decoded_observables()
        ),
        (1, 0, 0)
    );
    // A 1x1 lattice also has a valid boundary node and no edges.
    assert_eq!(
        PyMatchingDecoder::builder()
            .square_lattice(1, 1, 0.1)
            .build()
            .unwrap()
            .num_nodes(),
        1
    );
}

#[test]
fn endpoint_probabilities_consume_one_draw_per_edge() {
    let mut samples = Vec::new();
    for p in [1.0, 0.0, 0.37] {
        let mut decoder = graph(6, 4);
        decoder
            .add_edge(4, 5, &[3], Some(1.0), Some(p), None)
            .unwrap();
        decoder.add_edge(0, 1, &[0], None, Some(0.2), None).unwrap();
        decoder
            .add_boundary_edge(0, &[1], None, Some(0.35), None)
            .unwrap();
        decoder
            .add_edge(1, 2, &[1, 2], None, Some(0.45), None)
            .unwrap();
        decoder
            .add_boundary_edge(3, &[2], None, Some(0.6), None)
            .unwrap();
        decoder
            .add_edge(2, 3, &[0, 2], None, Some(0.25), None)
            .unwrap();
        samples.push(decoder.add_noise(32, 42).unwrap());
    }
    for shot in 0..32 {
        for sample in &samples {
            for obs in (0..64).filter(|&o| o != 3) {
                assert_eq!(sample.errors[shot][obs], samples[2].errors[shot][obs]);
            }
            assert_eq!(
                &sample.syndromes[shot][..4],
                &samples[2].syndromes[shot][..4]
            );
        }
        assert_eq!(samples[0].errors[shot][3], 1);
        assert_eq!(samples[1].errors[shot][3], 0);
        assert_eq!(&samples[0].syndromes[shot][4..], &[1, 1]);
        assert_eq!(&samples[1].syndromes[shot][4..], &[0, 0]);
    }
}
