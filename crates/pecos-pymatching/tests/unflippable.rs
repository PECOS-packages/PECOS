use pecos_decoder_core::{DecoderError, ObservableDecoder};
use pecos_pymatching::{BatchConfig, PyMatchingDecoder};

#[test]
fn all_routes_reject_unflippable() {
    for correlated in [false, true] {
        for extra in ["detector D2", "error(0) D2"] {
            let dem = format!("error(0.02) D0 L0\nerror(0.03) D1\n{extra}");
            let mut decoder =
                PyMatchingDecoder::from_dem_with_correlations(&dem, correlated).unwrap();
            let error = decoder.decode_obs(&[0, 0, 1]).unwrap_err();
            assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("detector 2 fired"));
            assert_eq!(decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
            assert!(
                decoder
                    .decode_to_matched_pairs(&[0, 0, 1])
                    .unwrap_err()
                    .to_string()
                    .contains("detector 2 fired")
            );
            assert!(
                decoder
                    .decode_to_edges(&[0, 0, 1])
                    .unwrap_err()
                    .to_string()
                    .contains("detector 2 fired")
            );
            assert!(decoder.decode_into(&[0, 0, 1], &mut [0]).is_err());
            for packed in [false, true] {
                let data = if packed { vec![4] } else { vec![0, 0, 1] };
                assert!(
                    decoder
                        .decode_batch_with_config(
                            &data,
                            1,
                            3,
                            BatchConfig {
                                bit_packed_input: packed,
                                bit_packed_output: false,
                                return_weights: false
                            }
                        )
                        .unwrap_err()
                        .to_string()
                        .contains("detector 2 fired")
                );
            }
            decoder
                .add_boundary_edge(2, &[0], Some(1.0), None, None)
                .unwrap();
            assert_eq!(decoder.decode_obs(&[0, 0, 1]).unwrap().to_u64(), Some(1));
        }
    }
}

#[test]
fn explicit_zero_probability_edge_is_support() {
    let mut decoder = PyMatchingDecoder::from_dem("detector D1").unwrap();
    decoder
        .add_edge(0, 1, &[0], Some(2.0), Some(0.0), None)
        .unwrap();
    decoder
        .add_boundary_edge(1, &[], Some(1.0), None, None)
        .unwrap();
    assert_eq!(decoder.decode(&[1, 1]).unwrap().observable[0], 1);
}

#[test]
fn self_loop_is_not_support() {
    let mut decoder = PyMatchingDecoder::from_dem("detector D0").unwrap();
    decoder.add_edge(0, 0, &[], Some(2.0), None, None).unwrap();
    assert!(
        decoder
            .decode(&[1])
            .unwrap_err()
            .to_string()
            .contains("detector 0 fired")
    );
}

#[test]
fn boundary_changes_refresh_support() {
    let mut decoder = PyMatchingDecoder::from_dem("error(0.1) D0\ndetector D1").unwrap();
    decoder.set_boundary(&[1]).unwrap();
    decoder.decode(&[0, 1]).unwrap(); // Cache excludes boundary 1.
    decoder.set_boundary(&[]).unwrap();
    assert!(
        decoder
            .decode(&[0, 1])
            .unwrap_err()
            .to_string()
            .contains("detector 1 fired")
    );
}

#[test]
fn boundary_nodes_are_not_unflippable_detectors() {
    let mut decoder = PyMatchingDecoder::from_dem("error(0.1) D0\ndetector D1").unwrap();
    decoder.set_boundary(&[1]).unwrap();
    assert!(decoder.decode(&[0, 1]).is_ok());
}

#[test]
fn batches_name_shot_and_detector() {
    for packed in [false, true] {
        let mut decoder = PyMatchingDecoder::from_dem("error(0.1) D0\ndetector D9").unwrap();
        let data = if packed {
            vec![0, 0, 0, 2]
        } else {
            let mut data = vec![0; 20];
            data[19] = 1;
            data
        };
        let error = decoder
            .decode_batch_with_config(
                &data,
                2,
                10,
                BatchConfig {
                    bit_packed_input: packed,
                    bit_packed_output: false,
                    return_weights: false,
                },
            )
            .unwrap_err();
        let error = pecos_decoder_core::DecoderError::from(error);
        assert!(
            matches!(&error, DecoderError::Shot { shot: 1, source } if matches!(**source, DecoderError::InvalidSyndrome(_)))
        );
        assert!(
            error
                .to_string()
                .contains("shot 1: Invalid syndrome: detector 9 fired"),
            "{error}"
        );
        // Dense widths may omit the highest node when a lower node is boundary.
        let mut decoder = PyMatchingDecoder::from_dem("detector D1").unwrap();
        decoder.set_boundary(&[0]).unwrap();
        decoder
            .decode_batch_with_config(
                &[0],
                1,
                1,
                BatchConfig {
                    bit_packed_input: packed,
                    bit_packed_output: false,
                    return_weights: false,
                },
            )
            .unwrap();
    }
}

#[test]
fn parity_rules_batch_and_dirty_boundary() {
    for packed in [false, true] {
        let mut decoder =
            PyMatchingDecoder::from_dem("error(0.1) D0 D1 L0\nerror(0.1) D2").unwrap();
        let data = if packed {
            vec![0, 1]
        } else {
            vec![0, 0, 0, 2, 0, 0]
        };
        let error = decoder
            .decode_batch_with_config(
                &data,
                2,
                3,
                BatchConfig {
                    bit_packed_input: packed,
                    bit_packed_output: false,
                    return_weights: false,
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("shot 1:"));
        assert!(error.to_string().contains("must have even parity"));
        let error = decoder.decode_obs(&[2, 0, 0]).unwrap_err();
        assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
        decoder
            .add_boundary_edge(1, &[], Some(1.0), None, None)
            .unwrap();
        decoder.decode_obs(&[1, 0, 0]).unwrap();
    }
    let mut decoder = PyMatchingDecoder::from_dem("detector D2").unwrap();
    decoder.add_edge(0, 1, &[0], Some(1.0), None, None).unwrap();
    decoder.set_boundary(&[1, 2]).unwrap();
    decoder.decode(&[1]).unwrap();
    decoder.decode(&[1, 0, 0]).unwrap();
}
