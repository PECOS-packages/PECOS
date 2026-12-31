use pecos_decoder_core::correlated_decoder::MatchingDecoder;
use pecos_decoder_core::{DecoderError, EdgeDecoder, ObservableDecoder};
use pecos_uf_decoder::{
    AStarConfig, AStarDecoder, BpUfConfig, BpUfDecoder, UfDecoder, UfDecoderConfig,
};

const DEM: &str = "error(0.02) D0 L0\nerror(0.03) D1\ndetector D2\n";

#[test]
fn unflippable_detector_and_valid_control() {
    let decoders: Vec<Box<dyn ObservableDecoder>> = vec![
        Box::new(AStarDecoder::from_dem(DEM, AStarConfig::default()).unwrap()),
        Box::new(AStarDecoder::from_dem_full(DEM, AStarConfig::default()).unwrap()),
        Box::new(UfDecoder::from_dem(DEM, UfDecoderConfig::default()).unwrap()),
        Box::new(BpUfDecoder::from_dem(DEM, BpUfConfig::default()).unwrap()),
    ];
    for mut decoder in decoders {
        for value in [1, 2, 255] {
            let error = decoder.decode_obs(&[0, 0, value]).unwrap_err();
            assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("detector 2 fired"));
            assert!(error.to_string().contains("1 unflippable detector fired"));
        }
        assert_eq!(decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
        assert_eq!(decoder.decode_obs(&[0, 0, 0]).unwrap().to_u64(), Some(0));
    }
}

#[test]
fn uf_all_fallible_routes() {
    let mut decoder = UfDecoder::from_dem(DEM, UfDecoderConfig::default()).unwrap();
    let syndrome = &[0, 0, 1];
    assert!(matches!(
        decoder.decode_with_matching(syndrome),
        Err(DecoderError::InvalidSyndrome(_))
    ));
    assert!(matches!(
        decoder.decode_full_matching(syndrome),
        Err(DecoderError::InvalidSyndrome(_))
    ));
    assert!(matches!(
        decoder.decode_to_edges(syndrome),
        Err(DecoderError::InvalidSyndrome(_))
    ));
    assert!(matches!(
        decoder.decode_with_weights(syndrome, &[1.0, 1.0]),
        Err(DecoderError::InvalidSyndrome(_))
    ));
    assert!(matches!(
        pecos_decoder_core::erasure::ObservableErasureDecoder::decode_with_erasures(
            &mut decoder,
            syndrome,
            &[]
        ),
        Err(DecoderError::InvalidSyndrome(_))
    ));
    // Extra indices do not hide an in-model unflippable firing.
    let error = decoder.decode_obs(&[0, 0, 1, 1]).unwrap_err();
    assert!(error.to_string().contains("detector 2 fired"));
}

#[test]
fn dual_dem_rejects_matching_isolated_detector() {
    let mut decoder =
        BpUfDecoder::from_dual_dem(DEM, "error(0.02) D0 L0\ndetector D2", BpUfConfig::default())
            .unwrap();
    let error = decoder.decode_obs(&[0, 1, 0]).unwrap_err();
    assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
    assert!(error.to_string().contains("detector 1 fired"));
    assert_eq!(decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
    let error = decoder.decode_obs(&[0, 1, 1]).unwrap_err();
    assert!(error.to_string().contains("detector 1 fired"));
    assert!(error.to_string().contains("2 unflippable detectors fired"));
    assert!(matches!(
        decoder.decode_obs(&[0, 0, 1]),
        Err(DecoderError::InvalidSyndrome(_))
    ));
}

#[test]
fn logical_projection_rejects_unflippable_detectors() {
    for membership in [vec![vec![3, 4]], vec![vec![0], vec![3, 4]]] {
        let dem = if membership.len() == 2 {
            "error(0.1) D0 L0\nerror(0.02) D3 L1\ndetector D4"
        } else {
            "error(0.02) D3 L0\ndetector D4"
        };
        let mut decoder =
            pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder::from_membership(
                dem,
                &membership,
                |g| {
                    Ok(Box::new(UfDecoder::from_matching_graph(
                        g,
                        UfDecoderConfig::default(),
                    )?))
                },
            )
            .unwrap();
        assert!(
            decoder
                .decode_obs(&[0, 0, 0, 0, 1])
                .unwrap_err()
                .to_string()
                .contains("detector 4 fired")
        );
        let expected = if membership.len() == 2 { 2 } else { 1 };
        assert_eq!(
            decoder.decode_obs(&[0, 0, 0, 1, 0]).unwrap().to_u64(),
            Some(expected)
        );
    }
}

#[test]
fn dual_dem_keeps_trailing_full_model_detectors() {
    let mut decoder =
        BpUfDecoder::from_dual_dem(DEM, "error(0.02) D0 L0", BpUfConfig::default()).unwrap();
    let error = decoder.decode_obs(&[0, 1, 0]).unwrap_err();
    assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
    assert!(error.to_string().contains("detector 1 fired"));
    assert_eq!(decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
    let error = decoder.decode_obs(&[0, 1, 1]).unwrap_err();
    assert!(error.to_string().contains("detector 1 fired"));
    assert!(error.to_string().contains("2 unflippable detectors fired"));
    let error = decoder.decode_obs(&[0, 0, 1]).unwrap_err();
    assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
    assert!(error.to_string().contains("detector 2"));
}

#[test]
fn css_rejects_both_sectors() {
    let mut decoder =
        pecos_uf_decoder::CssUfDecoder::from_dems(DEM, DEM, UfDecoderConfig::default()).unwrap();
    for (x, z) in [([0, 0, 1], [0, 0, 0]), ([0, 0, 0], [0, 0, 1])] {
        assert!(
            decoder
                .decode_css(&x, &z)
                .unwrap_err()
                .to_string()
                .contains("detector 2 fired")
        );
        assert!(decoder.count_intersection_erasures(&x, &z).is_err());
        let syndrome: Vec<_> = x.into_iter().chain(z).collect();
        assert!(decoder.decode_obs(&syndrome).is_err());
    }
    assert_eq!(decoder.decode_css(&[1, 0, 0], &[0, 0, 0]).unwrap(), (1, 0));
}

#[test]
fn css_indices_follow_input_layout() {
    let mut decoder =
        pecos_uf_decoder::CssUfDecoder::from_dems(DEM, DEM, UfDecoderConfig::default()).unwrap();
    let error = decoder
        .decode_obs(&[0, 0, 0, 0, 0, 1])
        .unwrap_err()
        .to_string();
    assert!(error.contains("detector 5 fired"), "{error}");
    let error = decoder
        .decode_css(&[0, 0, 0], &[0, 0, 1])
        .unwrap_err()
        .to_string();
    assert!(error.contains("Z sector: detector 2 fired"), "{error}");
}

#[test]
fn logical_batch_names_global_detector_and_shot() {
    let mut decoder =
        pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder::from_membership(
            "error(0.1) D3 L0\nerror(0.1) D0 L1\ndetector D4",
            &[vec![3, 4], vec![0]],
            |g| {
                Ok(Box::new(UfDecoder::from_matching_graph(
                    g,
                    UfDecoderConfig::default(),
                )?))
            },
        )
        .unwrap();
    let error = decoder
        .decode_count_batched(&[vec![0; 5], vec![0, 0, 0, 0, 1]], &[])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("shot 1: Invalid syndrome: detector 4 fired"),
        "{error}"
    );
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0, 0, 0, 0, 1]], &[], 7)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("shot 7: Invalid syndrome: detector 4 fired"),
        "{error}"
    );
}

#[test]
fn skipped_hyperedge_is_unflippable() {
    let mut decoder =
        pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder::from_membership(
            "error(0.1) D0 D1 D2 L0\ndetector D3",
            &[vec![0, 1, 2, 3]],
            |g| {
                Ok(Box::new(UfDecoder::from_matching_graph(
                    g,
                    UfDecoderConfig::default(),
                )?))
            },
        )
        .unwrap();
    assert!(
        decoder
            .decode_obs(&[1, 1, 1, 0])
            .unwrap_err()
            .to_string()
            .contains("detector 0 fired")
    );
}

#[test]
fn logical_batch_length_names_shot() {
    use pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder;
    let mut decoder = LogicalSubgraphDecoder::from_membership(
        "error(0.1) D3 L0\ndetector D4",
        &[vec![3, 4]],
        |sg| {
            Ok(Box::new(UfDecoder::from_matching_graph(
                sg,
                UfDecoderConfig::default(),
            )?) as Box<dyn ObservableDecoder + Send + Sync>)
        },
    )
    .unwrap();
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0; 5], vec![0; 4]], &[], 7)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("shot 8: Invalid input dimensions"),
        "{error}"
    );
}

#[test]
fn logical_batch_offset_overflow_is_rejected() {
    use pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder;
    let mut decoder = LogicalSubgraphDecoder::from_membership(
        "error(0.1) D3 L0\ndetector D4",
        &[vec![3, 4]],
        |sg| {
            Ok(Box::new(UfDecoder::from_matching_graph(
                sg,
                UfDecoderConfig::default(),
            )?) as Box<dyn ObservableDecoder + Send + Sync>)
        },
    )
    .unwrap();
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0; 5], vec![0; 4]], &[], usize::MAX)
        .unwrap_err();
    assert!(
        matches!(error, DecoderError::InvalidConfiguration(ref m) if m.contains("first_shot")),
        "{error}"
    );
    // A single shot at usize::MAX fits, so its own error is reported at that index.
    let error = decoder
        .decode_count_batched_with_offset(&[vec![0; 4]], &[], usize::MAX)
        .unwrap_err();
    assert!(
        matches!(
            error,
            DecoderError::Shot { shot: usize::MAX, ref source }
                if matches!(**source, DecoderError::InvalidDimensions { .. })
        ),
        "{error}"
    );
}

#[test]
fn parity_direct_and_nonbinary() {
    let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2";
    let decoders: Vec<Box<dyn ObservableDecoder>> = vec![
        Box::new(UfDecoder::from_dem(dem, UfDecoderConfig::default()).unwrap()),
        Box::new(AStarDecoder::from_dem(dem, AStarConfig::default()).unwrap()),
        Box::new(AStarDecoder::from_dem_full(dem, AStarConfig::default()).unwrap()),
        Box::new(BpUfDecoder::from_dem(dem, BpUfConfig::default()).unwrap()),
    ];
    for mut decoder in decoders {
        for byte in [1, 2, 255] {
            let error = decoder.decode_obs(&[byte, 0, 0]).unwrap_err();
            assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("must have even parity"));
        }
    }
}

#[test]
fn astar_parity_preserves_legacy_width_handling() {
    let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2";
    for mut decoder in [
        AStarDecoder::from_dem(dem, AStarConfig::default()).unwrap(),
        AStarDecoder::from_dem_full(dem, AStarConfig::default()).unwrap(),
    ] {
        assert_eq!(decoder.decode_obs(&[]).unwrap().to_u64(), Some(0));
        assert!(matches!(
            decoder.decode_obs(&[1]),
            Err(DecoderError::InvalidSyndrome(_))
        ));
        assert_eq!(decoder.decode_obs(&[1, 1, 0, 1]).unwrap().to_u64(), Some(1));
    }
}

#[test]
fn dual_dem_matching_width_does_not_index_past_bp_syndrome() {
    let mut decoder =
        BpUfDecoder::from_dual_dem("error(0.1) D0", "error(0.1) D0 D1", BpUfConfig::default())
            .unwrap();
    assert!(matches!(
        decoder.decode_obs(&[1]),
        Err(DecoderError::InvalidSyndrome(_))
    ));
}

#[test]
fn dual_dem_trailing_detector_precedes_uf_parity() {
    let mut decoder = BpUfDecoder::from_dual_dem(
        "error(0.1) D0 D1\nerror(0.1) D2",
        "error(0.1) D0 D1",
        BpUfConfig::default(),
    )
    .unwrap();
    assert!(
        decoder
            .decode_obs(&[1, 0, 1])
            .unwrap_err()
            .to_string()
            .contains("detector 2 fired")
    );
    assert!(
        decoder
            .decode_obs(&[1, 0, 0])
            .unwrap_err()
            .to_string()
            .contains("must have even parity")
    );
}

#[test]
fn css_parity_sector_and_concatenated_indices() {
    use pecos_uf_decoder::CssUfDecoder;
    let mut decoder = CssUfDecoder::from_dems(
        "error(0.1) D0 D1",
        "error(0.1) D0 D1",
        UfDecoderConfig::default(),
    )
    .unwrap();
    assert!(
        decoder
            .decode_css(&[0, 0], &[1, 0])
            .unwrap_err()
            .to_string()
            .contains("Z sector:")
    );
    assert!(
        decoder
            .count_intersection_erasures(&[1, 0], &[0, 0])
            .unwrap_err()
            .to_string()
            .contains("X sector:")
    );
    let error = decoder.decode_obs(&[0, 0, 1, 0]).unwrap_err().to_string();
    assert!(error.contains("detector 2 is set"), "{error}");
    decoder.decode_obs(&[2, 1, 0, 0]).unwrap();
}
