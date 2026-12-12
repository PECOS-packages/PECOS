//! One test per binary: the upstream RNG is global and its mutex is per call.
//! The reference uses the platform's C++ distribution, not hard-coded samples.
use pecos_pymatching::{NoiseResult, PyMatchingConfig, PyMatchingDecoder};

fn graph(nodes: usize, observables: usize) -> PyMatchingDecoder {
    PyMatchingDecoder::new(PyMatchingConfig {
        num_nodes: Some(nodes),
        num_observables: observables,
        ..Default::default()
    })
    .unwrap()
}

fn reference(decoder: &PyMatchingDecoder, shots: usize) -> NoiseResult {
    // get_all_edges preserves UserGraph's edge-list insertion order, which is
    // also the sampling order. Seed 42 survives add_noise's u64-to-u32 cast.
    let edges = decoder.get_all_edges();
    let boundary = decoder.get_boundary();
    let mut result = NoiseResult {
        errors: vec![vec![0; decoder.num_observables()]; shots],
        syndromes: vec![vec![0; decoder.num_nodes()]; shots],
    };
    PyMatchingDecoder::set_seed(42).unwrap();
    for (errors, syndrome) in result.errors.iter_mut().zip(&mut result.syndromes) {
        for edge in &edges {
            // Draw even for endpoint probabilities, exactly as UserGraph does.
            if PyMatchingDecoder::rand_float(0.0, 1.0).unwrap() < edge.error_probability.unwrap() {
                for &obs in &edge.observables {
                    errors[obs] ^= 1;
                }
                syndrome[edge.node1] ^= 1;
                // Rust represents the upstream SIZE_MAX boundary sentinel as None.
                if let Some(node2) = edge.node2 {
                    syndrome[node2] ^= 1;
                }
            }
        }
        for &node in &boundary {
            syndrome[node] = 0;
        }
    }
    result
}

fn assert_reference(decoder: &PyMatchingDecoder, shots: usize) {
    let expected = reference(decoder, shots);
    let actual = decoder.add_noise(shots, 42).unwrap();
    assert_eq!(actual.errors, expected.errors);
    assert_eq!(actual.syndromes, expected.syndromes);
}

#[test]
fn seeded_noise_matches_upstream_sampling_reference() {
    for boundary in [false, true] {
        // None retains the original five-edge fixture. Extra disjoint edges
        // check that probabilities 0 and 1 each consume a draw too.
        for endpoint in [None, Some(0.0), Some(1.0), Some(0.37)] {
            let mut decoder = graph(if endpoint.is_some() { 6 } else { 4 }, 4);
            if let Some(p) = endpoint {
                decoder
                    .add_edge(4, 5, &[3], Some(1.0), Some(p), None)
                    .unwrap();
            }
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
            if boundary {
                decoder.set_boundary(&[0, 2]).unwrap();
            }
            assert_reference(&decoder, 32);
        }
    }
    // Former test_various_error_models pinned five counts from one platform's stream.
    // Compare the full samples and their counts against this platform's RNG.
    for p in [0.001, 0.01, 0.1, 0.3, 0.5] {
        let mut decoder = graph(10, 9);
        for i in 0..9 {
            decoder
                .add_edge(i, i + 1, &[i], Some(1.0), Some(p), None)
                .unwrap();
        }
        assert_reference(&decoder, 1000);
    }
}
