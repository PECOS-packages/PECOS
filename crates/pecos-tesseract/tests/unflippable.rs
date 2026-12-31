use pecos_decoder_core::{DecoderError, ObservableDecoder};
use pecos_tesseract::{
    TesseractConfig, TesseractDecoder, TesseractTrellisConfig, TesseractTrellisDecoder,
};

#[test]
fn retained_engine_incidence_rejects_unflippable_detectors() {
    for extra in ["detector D2", "error(0) D2"] {
        let dem = format!("error(0.02) D0 L0\nerror(0.03) D1\n{extra}\n");
        let decoders: Vec<Box<dyn ObservableDecoder>> = vec![
            Box::new(TesseractDecoder::new(&dem, TesseractConfig::default()).unwrap()),
            Box::new(
                TesseractTrellisDecoder::new(&dem, TesseractTrellisConfig::default()).unwrap(),
            ),
        ];
        for mut decoder in decoders {
            assert!(matches!(
                decoder.decode_obs(&[0, 0, 1, 1]),
                Err(DecoderError::InvalidDimensions { .. })
            ));
            let error = decoder.decode_obs(&[0, 0, 1]).unwrap_err();
            assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("detector 2 fired"));
            assert_eq!(decoder.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
            assert_eq!(decoder.decode_obs(&[0, 0, 0]).unwrap().to_u64(), Some(0));
        }
    }
}

#[test]
fn projected_model_rejects_unflippable_detectors() {
    let dem = "error(0.02) D3 L0\ndetector D4";
    let decoders: Vec<Box<dyn ObservableDecoder>> = vec![
        Box::new(TesseractDecoder::new(dem, TesseractConfig::default()).unwrap()),
        Box::new(TesseractTrellisDecoder::new(dem, TesseractTrellisConfig::default()).unwrap()),
    ];
    for mut decoder in decoders {
        let error = decoder.decode_obs(&[1, 1, 1, 0, 0]).unwrap_err();
        assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
        assert!(error.to_string().contains("detector 0 fired"));
        assert_eq!(
            decoder.decode_obs(&[0, 0, 0, 1, 0]).unwrap().to_u64(),
            Some(1)
        );
        assert!(matches!(
            decoder.decode_obs(&[0, 0, 0, 0, 1]),
            Err(DecoderError::InvalidSyndrome(_))
        ));
    }
}

#[test]
fn parity_received_nonzero_bytes() {
    let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2";
    let decoders: Vec<Box<dyn ObservableDecoder>> = vec![
        Box::new(TesseractDecoder::new(dem, TesseractConfig::default()).unwrap()),
        Box::new(TesseractTrellisDecoder::new(dem, TesseractTrellisConfig::default()).unwrap()),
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
fn native_parity_failure_keeps_low_confidence_contract() {
    let dem = "error(0.1) D0 D1 L0\nerror(0.1) D2";
    let mut decoder = TesseractDecoder::new(dem, TesseractConfig::default()).unwrap();
    assert!(
        decoder
            .decode_detections(&pecos_decoder_core::ndarray::arr1(&[0]).view())
            .unwrap()
            .low_confidence
    );
    let mut trellis = TesseractTrellisDecoder::new(dem, TesseractTrellisConfig::default()).unwrap();
    assert!(
        trellis
            .decode_detections(&pecos_decoder_core::ndarray::arr1(&[0]).view())
            .unwrap()
            .low_confidence
    );
}
