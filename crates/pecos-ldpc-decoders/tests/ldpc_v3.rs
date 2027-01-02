#![cfg(feature = "ldpc-v3")]

use ndarray::{arr1, arr2};
use pecos_decoder_core::{Decoder as _, DecodingResultTrait};
use pecos_ldpc_decoders::v3::{Algorithm, Config, Decoder};
use pecos_ldpc_decoders::{LdpcError, SparseMatrix};

const PRIORS: [f64; 7] = [0.08, 0.13, 0.11, 0.01, 0.04, 0.02, 0.03];

fn checks() -> SparseMatrix {
    let mut pcm = SparseMatrix::from_dense(
        &arr2(&[
            [1, 1, 0, 1, 0, 0, 0],
            [1, 0, 1, 0, 1, 0, 0],
            [0, 1, 1, 0, 0, 1, 0],
            [1, 1, 1, 0, 0, 0, 1],
        ])
        .view(),
    );
    pcm.row_indices.reverse();
    pcm.col_indices.reverse();
    pcm
}

#[test]
fn matches_ldpc_3_matrix_api() {
    // ldpc==3.0.0 CPU wheel, each class called with H, channel_probs=PRIORS,
    // max_iterations=1. This shot distinguishes Vibe from single-path repair.
    for (algorithm, expected) in [
        (Algorithm::Vibe, [0, 1, 0, 0, 0, 1, 0]),
        (Algorithm::Bp, [0, 1, 1, 0, 0, 0, 0]),
        (Algorithm::BpLsd, [1, 1, 1, 1, 0, 0, 0]),
        (Algorithm::BpOsd, [1, 1, 1, 1, 0, 0, 0]),
    ] {
        let config = Config {
            algorithm,
            max_iterations: 1,
            ..Config::default()
        };
        let mut decoder = Decoder::new(&checks(), &PRIORS, config).unwrap();
        let shot = decoder.decode(&arr1(&[1, 0, 0, 1]).view()).unwrap();
        assert_eq!(shot.correction(), expected, "{algorithm:?}");
        assert_eq!(shot.iterations, 1);
        assert!(!shot.bp_converged);
        assert_eq!(shot.is_successful(), algorithm != Algorithm::Bp);
        let next = decoder.decode_syndrome(&[1, 0, 1, 1]).unwrap();
        assert!(next.converged && next.bp_converged);
        assert_eq!(next.decoding, [0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(shot.decoding, expected);
    }
}

#[test]
fn v3_tuning_changes_the_selected_correction() {
    // The 3.0.0 CPU wheel changes its answer on these shots. Checking only
    // syndrome satisfaction would miss a silently ignored option.
    let base = Config {
        algorithm: Algorithm::BpOsd,
        max_iterations: 1,
        ..Config::default()
    };
    let decode = |config, syndrome: &[u8]| {
        Decoder::new(&checks(), &PRIORS, config)
            .unwrap()
            .decode_syndrome(syndrome)
            .unwrap()
            .decoding
    };
    let shot = &[0, 1, 1, 0];
    assert_eq!(decode(base, shot), [0, 0, 1, 0, 0, 0, 1]);
    for config in [
        Config {
            refinement: 32,
            ..base
        },
        Config {
            min_sum_normalization: 0.625,
            ..base
        },
    ] {
        assert_eq!(decode(config, shot), [1, 1, 0, 0, 0, 0, 0]);
    }
    let vibe = Config {
        algorithm: Algorithm::Vibe,
        ensemble_size: 4,
        ..base
    };
    let shot = &[1, 0, 1, 0];
    assert_eq!(decode(vibe, shot), [1, 0, 1, 0, 0, 0, 0]);
    assert_eq!(
        decode(Config { seed: 91, ..vibe }, shot),
        [0, 1, 0, 0, 0, 0, 1]
    );
}

#[test]
fn batches_preserve_syndromes_and_row_order() {
    let pcm = checks();
    let matrix = pcm.to_dense();
    let syndromes: Vec<Vec<u8>> = (0u8..16)
        .map(|s| (0..4).map(|i| (s >> i) & 1).collect())
        .collect();
    for algorithm in [Algorithm::Vibe, Algorithm::BpOsd, Algorithm::BpLsd] {
        let config = Config {
            algorithm,
            refinement: 32,
            max_iterations: 1,
            ..Config::default()
        };
        let mut decoder = Decoder::new(&pcm, &PRIORS, config).unwrap();
        assert_eq!(decoder.decode_batch(vec![]).unwrap(), Vec::<Vec<u8>>::new());
        let batch = decoder.decode_batch(syndromes.clone()).unwrap();
        assert_eq!(batch.len(), syndromes.len());
        for (syndrome, correction) in syndromes.iter().zip(batch) {
            let actual = matrix.dot(&arr1(&correction)).mapv(|x| x % 2);
            assert_eq!(actual.to_vec(), *syndrome);
            assert_eq!(
                decoder.decode_syndrome(syndrome).unwrap().decoding,
                correction
            );
        }
    }
}

#[test]
fn zero_iterations_runs_only_repair() {
    for algorithm in [Algorithm::BpOsd, Algorithm::BpLsd] {
        let config = Config {
            algorithm,
            max_iterations: 0,
            ..Config::default()
        };
        let mut decoder = Decoder::new(&checks(), &PRIORS, config).unwrap();
        let result = decoder.decode_syndrome(&[1, 0, 0, 0]).unwrap();
        assert_eq!(result.iterations, 0);
        assert!(result.converged && !result.bp_converged);
    }
}

#[test]
fn single_check_complements_high_priors() {
    let pcm = SparseMatrix::from_dense(&arr2(&[[1, 1]]).view());
    let mut decoder = Decoder::new(&pcm, &[0.9, 0.2], Config::default()).unwrap();
    // Conditioned on even parity, 11 is twice as probable as 00.
    assert_eq!(decoder.decode_syndrome(&[0]).unwrap().decoding, [1, 1]);
    assert_eq!(
        decoder.decode_batch(vec![vec![1], vec![0]]).unwrap(),
        [[1, 0], [1, 1]]
    );
}

#[test]
fn rejects_bad_input_and_recovers_after_bad_shots() {
    let pcm = checks();
    for p in [0.0, 1.0, f64::NAN, f64::INFINITY, -0.1] {
        assert!(Decoder::uniform(&pcm, p, Config::default()).is_err());
    }
    assert!(Decoder::new(&pcm, &[0.1], Config::default()).is_err());
    for config in [
        Config {
            max_iterations: 0,
            ..Config::default()
        },
        Config {
            min_sum_normalization: f32::NAN,
            ..Config::default()
        },
        Config {
            refinement: 65_536,
            ..Config::default()
        },
        Config {
            ensemble_size: -1,
            ..Config::default()
        },
        Config {
            algorithm: Algorithm::Bp,
            refinement: 1,
            ..Config::default()
        },
    ] {
        assert!(Decoder::new(&pcm, &PRIORS, config).is_err(), "{config:?}");
    }
    let mut invalid = checks();
    invalid.row_indices[0] = 5;
    assert!(Decoder::new(&invalid, &PRIORS, Config::default()).is_err());
    let duplicate = SparseMatrix::from_coo(1, 1, vec![0, 0], vec![0, 0]).unwrap();
    assert!(Decoder::uniform(&duplicate, 0.1, Config::default()).is_err());
    let pcm = SparseMatrix::from_dense(&arr2(&[[1, 1], [0, 0]]).view());
    let mut decoder = Decoder::uniform(&pcm, 0.1, Config::default()).unwrap();
    assert!(matches!(
        decoder.decode_syndrome(&[0]),
        Err(LdpcError::InvalidDimensions { .. })
    ));
    for bits in [vec![0, 1], vec![2, 0]] {
        assert!(matches!(
            decoder.decode_batch(vec![vec![0, 0], bits]),
            Err(LdpcError::InvalidSyndrome(_))
        ));
    }
    assert!(decoder.decode_syndrome(&[0, 0]).unwrap().converged);
}

#[test]
fn inconsistent_syndrome_does_not_discard_neighbouring_shots() {
    let pcm = SparseMatrix::from_dense(&arr2(&[[1, 1], [1, 1]]).view());
    for algorithm in [
        Algorithm::Vibe,
        Algorithm::BpOsd,
        Algorithm::BpLsd,
        Algorithm::Bp,
    ] {
        let config = Config {
            algorithm,
            ..Config::default()
        };
        let mut decoder = Decoder::uniform(&pcm, 0.1, config).unwrap();
        let shots = vec![vec![0, 0], vec![1, 0], vec![1, 1]];
        let expected: Vec<_> = shots
            .iter()
            .map(|s| decoder.decode_syndrome(s).unwrap())
            .collect();
        assert!(!expected[1].converged);
        assert_eq!(
            decoder.decode_batch(shots).unwrap(),
            expected.into_iter().map(|r| r.decoding).collect::<Vec<_>>()
        );
    }
}

#[test]
fn rejects_empty_matrix_before_allocating_uniform_prior() {
    let empty = SparseMatrix::new(0, i32::MAX as usize);
    assert!(Decoder::uniform(&empty, 0.1, Config::default()).is_err());
}
