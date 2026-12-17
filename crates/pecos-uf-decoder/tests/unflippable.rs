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
            assert!(error.to_string().contains("1 unflippable detectors fired"));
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
    assert_eq!(decoder.decode_obs(&[]).unwrap().to_u64(), Some(0));
    assert_eq!(decoder.decode_obs(&[1]).unwrap().to_u64(), Some(1));
    assert!(decoder.decode_obs(&[0, 0, 1, 1]).is_err());
    assert_eq!(decoder.decode_syndrome(syndrome), 0);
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
    let dem = "error(0.1) D0 D1 D2 L0\nerror(0.02) D3 L0\ndetector D4";
    let mut decoder =
        pecos_decoder_core::logical_subgraph::LogicalSubgraphDecoder::from_membership(
            dem,
            &[vec![0, 1, 2, 3, 4]],
            |graph| {
                Ok(Box::new(UfDecoder::from_matching_graph(
                    graph,
                    UfDecoderConfig::default(),
                )?))
            },
        )
        .unwrap();
    let error = decoder.decode_obs(&[1, 1, 1, 0, 0]).unwrap_err();
    assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
    assert!(error.to_string().contains("detector 0 fired"));
    assert_eq!(
        decoder.decode_obs(&[0, 0, 0, 1, 0]).unwrap().to_u64(),
        Some(1)
    );
    let error = decoder.decode_obs(&[0, 0, 0, 0, 1]).unwrap_err();
    assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
    assert!(error.to_string().contains("detector 4"));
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
