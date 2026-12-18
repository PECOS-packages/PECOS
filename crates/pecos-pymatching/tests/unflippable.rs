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
            assert!(decoder.decode_to_matched_pairs(&[0, 0, 1]).is_err());
            assert!(decoder.decode_to_edges(&[0, 0, 1]).is_err());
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
fn explicit_zero_probability_edge_cannot_flip() {
    let mut decoder = PyMatchingDecoder::from_dem("error(0.1) D0 L0\ndetector D1").unwrap();
    decoder
        .add_boundary_edge(1, &[0], Some(1.0), Some(0.0), None)
        .unwrap();
    assert!(
        decoder
            .decode_obs(&[0, 1])
            .unwrap_err()
            .to_string()
            .contains("detector 1 fired")
    );
    decoder.set_all_error_probabilities(0.1).unwrap();
    assert_eq!(decoder.decode_obs(&[0, 1]).unwrap().to_u64(), Some(1));
}
