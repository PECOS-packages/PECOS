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
    // Each dimension fits, but rows + columns + entries exceeds i32::MAX by one.
    // The first case needs the column term, the second the entry term. The entry
    // is out of range, so a weakened total check fails on the coordinate check
    // in Rust instead of asking C++ for a huge allocation.
    for (rows, cols) in [(i32::MAX as usize - 2, 2), (i32::MAX as usize - 1, 1)] {
        let pcm = SparseMatrix {
            rows,
            cols,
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
    // The first two overflow the row sum. The last two fit rows + columns exactly
    // and exceed the limit by one entry: in HZ, which also needs the column term,
    // then in HX. Those entries are out of range, so a weakened total check fails
    // on the coordinate check in Rust instead of asking C++ for a huge allocation.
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
