use ndarray::arr1;
use pecos_decoder_core::{DecoderError, DemCheckMatrix, ObservableDecoder};
use pecos_ldpc_decoders::{
    LdpcError, SparseMatrix, UfMethod, UnionFindDecoder, WeightedUnionFindDecoder,
};

#[test]
fn zero_pcm_row_is_rejected_before_cpp() {
    let matrix =
        DemCheckMatrix::from_dem_str("error(0.02) D0 L0\nerror(0.03) D1\ndetector D2").unwrap();
    let pcm = SparseMatrix::from_dense(&matrix.check_matrix.view());
    for method in [UfMethod::Inversion, UfMethod::Peeling] {
        let mut decoder = UnionFindDecoder::new(&pcm, method).unwrap();
        let error = decoder
            .decode(&arr1(&[0, 0, 1]).view(), &[], 0)
            .unwrap_err();
        assert!(matches!(error, LdpcError::InvalidSyndrome(_)));
        assert!(error.to_string().contains("detector 2 fired"));
        assert_eq!(
            decoder
                .decode(&arr1(&[1, 0, 0]).view(), &[], 0)
                .unwrap()
                .decoding,
            arr1(&[1, 0])
        );
        // Upstream seeds clusters only for bytes equal to one.
        assert!(decoder.decode(&arr1(&[0, 0, 2]).view(), &[], 0).is_ok());
        assert!(matches!(
            decoder.decode(&arr1(&[0, 0, 1, 1]).view(), &[], 0),
            Err(LdpcError::InvalidDimensions { .. })
        ));
        let mut weighted = WeightedUnionFindDecoder::new(decoder, matrix.clone(), vec![]).unwrap();
        let error = weighted.decode_obs(&[0, 0, 1]).unwrap_err();
        assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
        assert!(error.to_string().contains("detector 2 fired"));
        assert_eq!(weighted.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
    }
}
