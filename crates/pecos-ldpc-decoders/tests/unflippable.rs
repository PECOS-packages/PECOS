fn with_timeout(test: impl FnOnce() + Send + 'static) {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        test();
        let _ = send.send(());
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("decoder failed or timed out");
}

use ndarray::arr1;
use pecos_decoder_core::{DecoderError, DemCheckMatrix, ObservableDecoder};
use pecos_ldpc_decoders::{
    LdpcError, SparseMatrix, UfMethod, UnionFindDecoder, WeightedUnionFindDecoder,
};

#[test]
fn zero_pcm_row_is_rejected_before_cpp() {
    with_timeout(|| {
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
            assert!(matches!(
                decoder.decode(&arr1(&[0, 0, 2]).view(), &[], 0),
                Err(LdpcError::InvalidSyndrome(_))
            ));
            assert!(matches!(
                decoder.decode(&arr1(&[0, 0, 1, 1]).view(), &[], 0),
                Err(LdpcError::InvalidDimensions { .. })
            ));
            let mut weighted =
                WeightedUnionFindDecoder::new(decoder, matrix.clone(), vec![]).unwrap();
            let error = weighted.decode_obs(&[0, 0, 1]).unwrap_err();
            assert!(matches!(error, DecoderError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("detector 2 fired"));
            assert_eq!(weighted.decode_obs(&[1, 0, 0]).unwrap().to_u64(), Some(1));
        }
    });
}

#[test]
fn nonbinary_and_invalid_rows_are_rejected() {
    with_timeout(|| {
        let pcm = SparseMatrix::from_dense(&ndarray::arr2(&[[1, 0], [1, 1]]).view());
        let mut decoder = UnionFindDecoder::new(&pcm, UfMethod::Inversion).unwrap();
        for syndrome in [[1, 2], [2, 1]] {
            let error = decoder.decode(&arr1(&syndrome).view(), &[], 0).unwrap_err();
            assert!(matches!(error, LdpcError::InvalidSyndrome(_)));
            assert!(error.to_string().contains("must be 0 or 1"));
        }
        let mut invalid = pcm;
        invalid.row_indices.push(2);
        invalid.col_indices.push(0);
        assert!(
            matches!(UnionFindDecoder::new(&invalid, UfMethod::Inversion), Err(LdpcError::InvalidInput(message)) if message.contains("row 2"))
        );
    });
}

#[test]
fn caller_matrix_is_validated() {
    for (rows, cols, text) in [
        (vec![0, 0], vec![0], "2 row indices but 1 column indices"),
        (vec![1], vec![0], "row 1"),
        (vec![0], vec![1], "column 1"),
    ] {
        let pcm = SparseMatrix {
            rows: 1,
            cols: 1,
            row_indices: rows,
            col_indices: cols,
        };
        let error = UnionFindDecoder::new(&pcm, UfMethod::Inversion)
            .err()
            .expect("invalid PCM must fail in Rust");
        assert!(matches!(error, LdpcError::InvalidInput(_)));
        assert!(error.to_string().contains(text), "{error}");
    }
}

#[test]
fn bposddecoder_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::BpOsdDecoder::builder(&invalid)
        .error_rate(0.1)
        .build()
        .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref message)) if message.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn bplsddecoder_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::BpLsdDecoder::builder(&invalid)
        .error_rate(0.1)
        .build()
        .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref message)) if message.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn softinfobpdecoder_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::SoftInfoBpDecoder::builder(&invalid)
        .error_rate(0.1)
        .build()
        .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref message)) if message.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn flipdecoder_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::FlipDecoder::builder(&invalid)
        .build()
        .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref message)) if message.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn belieffinddecoder_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::BeliefFindDecoder::builder(&invalid)
        .error_rate(0.1)
        .build()
        .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref message)) if message.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn dimensions_fit_ffi() {
    for (rows, cols, name) in [
        (i32::MAX as usize + 1, 1, "row"),
        (1, i32::MAX as usize + 1, "column"),
    ] {
        let pcm = SparseMatrix {
            rows,
            cols,
            row_indices: vec![],
            col_indices: vec![],
        };
        let error = pecos_ldpc_decoders::FlipDecoder::new(&pcm, 1, 1, 0)
            .err()
            .unwrap();
        assert!(
            matches!(error, LdpcError::InvalidInput(ref m) if m.contains(name) && m.contains("i32::MAX"))
        );
    }
    // Each dimension fits, but rows + columns + entries exceeds i32::MAX by one,
    // and dropping any one term brings it back under. The entry is out of range,
    // so a weakened total check fails on the coordinate check in Rust instead of
    // asking C++ for a huge allocation.
    let pcm = SparseMatrix {
        rows: i32::MAX as usize - 2,
        cols: 2,
        row_indices: vec![u32::MAX],
        col_indices: vec![0],
    };
    let error = pecos_ldpc_decoders::FlipDecoder::new(&pcm, 1, 1, 0)
        .err()
        .unwrap();
    assert!(
        matches!(error, LdpcError::InvalidInput(ref m) if m.contains("entries") && m.contains("i32::MAX")),
        "{error}"
    );
}

#[test]
fn mbp_validates_coordinates() {
    let invalid = SparseMatrix {
        rows: 1,
        cols: 1,
        row_indices: vec![0, 0],
        col_indices: vec![0],
    };
    let result = pecos_ldpc_decoders::MbpDecoder::new(
        &invalid,
        &invalid,
        0.1,
        [1.0; 3],
        1,
        pecos_ldpc_decoders::BpMethod::ProductSum,
        1.0,
        None,
    )
    .map(|_| ());
    assert!(
        matches!(result, Err(LdpcError::InvalidInput(ref m)) if m.contains("2 row indices but 1 column indices")),
        "{result:?}"
    );
}

#[test]
fn zero_dimension_has_actionable_error() {
    for (rows, cols) in [(0, 1), (1, 0)] {
        let pcm = SparseMatrix {
            rows,
            cols,
            row_indices: vec![0],
            col_indices: vec![0],
        };
        let error = UnionFindDecoder::new(&pcm, UfMethod::Inversion)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("remove coordinate entries"), "{error}");
        assert!(!error.contains("below 0"));
    }
}

#[test]
fn mbp_combined_matrix_fits_signed_ffi() {
    // The first overflows usize; the second puts the row sum alone past i32::MAX.
    // The last two fit rows + columns exactly and exceed the limit by one entry,
    // in HZ and then in HX, so each needs the row, column and its own entry term.
    // Those entries are out of range, so a weakened total check fails on the
    // coordinate check in Rust instead of asking C++ for a huge allocation.
    let entries = |count: usize| (vec![u32::MAX; count], vec![0; count]);
    for (rows, cols, hx_entries, hz_entries) in [
        (usize::MAX, 1, 0, 0),
        (i32::MAX as usize, 1, 0, 0),
        (i32::MAX as usize - 3, 2, 0, 1),
        (i32::MAX as usize - 3, 2, 1, 0),
    ] {
        let (row_indices, col_indices) = entries(hx_entries);
        let hx = SparseMatrix {
            rows,
            cols,
            row_indices,
            col_indices,
        };
        let (row_indices, col_indices) = entries(hz_entries);
        let hz = SparseMatrix {
            rows: 1,
            cols,
            row_indices,
            col_indices,
        };
        let error = pecos_ldpc_decoders::MbpDecoder::new(
            &hx,
            &hz,
            0.1,
            [1.0; 3],
            1,
            pecos_ldpc_decoders::BpMethod::ProductSum,
            1.0,
            None,
        )
        .err()
        .unwrap();
        assert!(
            matches!(error, LdpcError::InvalidInput(ref message) if message.contains("combined HX/HZ rows")),
            "{error}"
        );
    }
}

#[test]
fn parity_guards_direct_ldpc_decoders() {
    with_timeout(|| {
        use pecos_ldpc_decoders::{BeliefFindDecoder, BpLsdDecoder, BpOsdDecoder};
        for pcm in [
            SparseMatrix::from_dense(&ndarray::arr2(&[[1], [1]]).view()),
            SparseMatrix::from_coo(2, 1, vec![0, 0, 1], vec![0, 0, 0]).unwrap(),
        ] {
            let mut lsd = BpLsdDecoder::builder(&pcm).error_rate(0.1).build().unwrap();
            let mut osd = BpOsdDecoder::builder(&pcm).error_rate(0.1).build().unwrap();
            let mut belief = BeliefFindDecoder::builder(&pcm)
                .error_rate(0.1)
                .build()
                .unwrap();
            let mut uf = UnionFindDecoder::new(&pcm, UfMethod::Inversion).unwrap();
            for syndrome in [[0, 1], [2, 1]] {
                for result in [
                    lsd.decode(&arr1(&syndrome).view()),
                    osd.decode(&arr1(&syndrome).view()),
                    belief.decode(&arr1(&syndrome).view()),
                    uf.decode(&arr1(&syndrome).view(), &[], 0),
                ] {
                    let error = result.unwrap_err();
                    assert!(matches!(error, LdpcError::InvalidSyndrome(_)));
                    assert!(
                        error.to_string().contains(if syndrome[0] == 2 {
                            "must be 0 or 1"
                        } else {
                            "must have even parity"
                        }),
                        "{error}"
                    );
                }
            }
            for result in [
                lsd.decode(&arr1(&[1, 1]).view()),
                osd.decode(&arr1(&[1, 1]).view()),
                belief.decode(&arr1(&[1, 1]).view()),
                uf.decode(&arr1(&[1, 1]).view(), &[], 0),
            ] {
                assert_eq!(result.unwrap().decoding, arr1(&[1]));
            }
        }
        let pcm = SparseMatrix::from_dense(&ndarray::arr2(&[[1], [0]]).view());
        let mut decoder = BpLsdDecoder::builder(&pcm).error_rate(0.1).build().unwrap();
        let error = decoder.decode(&arr1(&[0, 1]).view()).unwrap_err();
        assert!(matches!(error, LdpcError::InvalidSyndrome(_)));
        assert!(
            error
                .to_string()
                .contains("detector 1 fired but no error mechanism")
        );
    });
}

#[test]
fn osd_received_vectors_skip_detector_checks() {
    with_timeout(|| {
        use pecos_ldpc_decoders::{BpOsdDecoder, InputVectorType, OsdMethod};
        let pcm = SparseMatrix::from_dense(&ndarray::arr2(&[[1, 1], [1, 1], [0, 0]]).view());
        for kind in [InputVectorType::ReceivedVector, InputVectorType::Auto] {
            let mut decoder = BpOsdDecoder::builder(&pcm)
                .error_rate(0.1)
                .osd_method(OsdMethod::Off)
                .input_vector_type(kind)
                .build()
                .unwrap();
            decoder.decode(&arr1(&[1, 0]).view()).unwrap();
        }
    });
}

#[test]
fn osd_square_auto_input_is_a_received_vector() {
    with_timeout(|| {
        use pecos_ldpc_decoders::{BpOsdDecoder, InputVectorType, OsdMethod};
        let pcm = SparseMatrix::from_dense(&ndarray::arr2(&[[1, 1], [1, 1]]).view());
        let build = |kind| {
            BpOsdDecoder::builder(&pcm)
                .error_rate(0.1)
                .osd_method(OsdMethod::Off)
                .input_vector_type(kind)
                .build()
                .unwrap()
        };
        let input = arr1(&[1, 0]);
        let error = build(InputVectorType::Syndrome)
            .decode(&input.view())
            .unwrap_err();
        assert!(error.to_string().contains("must have even parity"));
        let received = build(InputVectorType::ReceivedVector)
            .decode(&input.view())
            .unwrap();
        let auto = build(InputVectorType::Auto).decode(&input.view()).unwrap();
        assert_eq!(auto.decoding, received.decoding);
        assert_eq!(auto.converged, received.converged);
    });
}
