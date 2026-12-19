use pecos_decoder_core::dem::SparseDem;
use pecos_decoder_core::feasibility::{DemFeasibility, ParityRules, ParityViolation};

fn oracle(n: usize, columns: &[Vec<usize>]) {
    let rules = ParityRules::new(n, columns.iter().cloned());
    let masks: Vec<usize> = columns
        .iter()
        .map(|c| c.iter().fold(0, |a, &d| a ^ (1 << d)))
        .collect();
    let mut span = vec![false; 1 << n];
    span[0] = true;
    for &c in &masks {
        for s in 0..1 << n {
            if span[s] {
                span[s ^ c] = true;
            }
        }
    }
    let untouched: Vec<_> = (0..n)
        .filter(|&d| masks.iter().all(|&c| c & (1 << d) == 0))
        .collect();
    assert_eq!(rules.untouched(), untouched);
    for &singleton in &untouched {
        assert!(
            rules.check(|d| d == singleton).is_none(),
            "singleton rules belong only in untouched()"
        );
    }
    for (s, &in_span) in span.iter().enumerate() {
        let fired = |d: usize| s & (1 << d) != 0;
        let accepted = !untouched.iter().any(|&d| fired(d)) && rules.check(fired).is_none();
        assert_eq!(
            accepted, in_span,
            "n={n}, columns={columns:?}, syndrome={s}"
        );
    }
}

#[test]
fn brute_force_span() {
    oracle(0, &[vec![]]);
    oracle(
        8,
        &[
            vec![],
            vec![0, 0],
            vec![0, 0, 1],
            vec![2, 3],
            vec![2, 3, 4, 5],
            vec![2, 3, 4, 5],
            vec![4, 5, 6],
        ],
    );
    let mut state = 17u64;
    for n in 1..=10 {
        for _ in 0..120 {
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let count = usize::try_from(next() % 14).unwrap();
            let columns: Vec<Vec<_>> = (0..count)
                .map(|_| {
                    let len = usize::try_from(next() % (n + 3) as u64).unwrap();
                    (0..len)
                        .map(|_| usize::try_from(next() % n as u64).unwrap())
                        .collect()
                })
                .collect();
            oracle(n, &columns);
        }
    }
}

#[test]
fn multiword_matches_feasibility() {
    let columns: Vec<Vec<usize>> = (0..135)
        .map(|d| vec![d, (d + 1) % 140, (d + 4) % 140, (d + 7) % 140])
        .collect();
    let rules = ParityRules::new(140, columns.iter().cloned());
    assert_eq!(rules.untouched(), &[]);
    let dem = SparseDem {
        num_detectors: 140,
        num_observables: 0,
        detector_coords: std::collections::BTreeMap::default(),
        mechanisms: columns
            .iter()
            .map(|c| {
                (
                    0.1,
                    c.iter().map(|&d| u32::try_from(d).unwrap()).collect(),
                    vec![],
                )
            })
            .collect(),
    };
    let oracle = DemFeasibility::new(&dem).unwrap();
    for d in 0..140 {
        let mut syndrome = vec![0; 140];
        syndrome[d] = 1;
        assert_eq!(
            rules.check(|i| syndrome[i] != 0).is_none(),
            oracle.solve(&syndrome).unwrap().is_some()
        );
    }
    for c in columns {
        let mut syndrome = vec![0; 140];
        for d in c {
            syndrome[d] ^= 1;
        }
        assert!(rules.check(|d| syndrome[d] != 0).is_none());
        assert!(oracle.solve(&syndrome).unwrap().is_some());
    }
}

#[test]
fn violation_keeps_all_indices_and_formats_received() {
    let rules = ParityRules::new(14, (0..12).map(|d| [d, d + 1]));
    let violation = rules.check(|_| true).unwrap();
    assert_eq!(violation.rule_size, 13);
    assert_eq!(violation.set_detectors, (0..13).collect::<Vec<_>>());
    assert!(violation.message().contains(
        "detectors 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ... are set in the syndrome the decoder received"
    ));
    let singular = ParityViolation {
        set_detectors: vec![3],
        rule_size: 2,
    };
    assert!(singular.message().contains(
        "detector 3 is set in the syndrome the decoder received, inside a set of 2 detectors"
    ));
}

#[test]
fn renamed_violation_indices_are_sorted() {
    let violation = ParityViolation {
        set_detectors: vec![7, 0, 3],
        rule_size: 8,
    };
    assert!(violation.message().contains("detectors 0, 3, 7 are set"));
    assert!(!violation.message().contains(", ..."));
}

#[test]
fn deep_components_accept_their_columns() {
    let columns = [
        vec![1, 2],
        vec![0, 1],
        vec![3, 4],
        vec![3, 5],
        vec![3, 6],
        vec![1, 3],
        vec![7, 8],
        vec![7, 9],
        vec![7, 10],
        vec![7, 11],
        vec![7, 12],
        vec![7, 13],
        vec![7, 14],
        vec![3, 7],
    ];
    let rules = ParityRules::new(15, columns);
    assert!(rules.check(|d| d == 0 || d == 1).is_none());

    // The graph-only DEM reproducer also creates a deep union tree.
    let columns = [
        [0, 14],
        [1, 9],
        [2, 16],
        [3, 8],
        [4, 16],
        [5, 9],
        [6, 13],
        [7, 10],
        [7, 16],
        [8, 14],
        [9, 12],
        [10, 15],
        [11, 15],
        [12, 14],
        [13, 15],
        [14, 16],
    ];
    let rules = ParityRules::new(17, columns);
    for [a, b] in columns {
        assert!(rules.check(|d| d == a || d == b).is_none());
    }
}

#[test]
fn larger_shuffled_matrices_match_independent_span_oracle() {
    // Detector-wide elimination is independent of the component quotient.
    fn in_span(mut syndrome: u128, basis: &[u128; 128]) -> bool {
        while syndrome != 0 {
            let p = syndrome.ilog2() as usize;
            if basis[p] == 0 {
                return false;
            }
            syndrome ^= basis[p];
        }
        true
    }
    let mut state = 0x1868_2026_1219_u64;
    let mut next = |limit: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % u64::try_from(limit).unwrap()).unwrap()
    };
    let mut rejected = 0;
    for n in [15, 31, 65, 96, 120] {
        for trial in 0..200 {
            let mut columns = vec![vec![], vec![n - 1], vec![0, 0], vec![1, 1, 2]];
            for _ in 0..n + next(n) {
                // Leave several components free even with singleton columns.
                let width = n - 1;
                let weight = match next(10) {
                    0 => 0,
                    1..=7 => 2,
                    _ => 3 + next(6),
                };
                let mut column: Vec<_> = (0..weight).map(|_| next(width)).collect();
                if next(3) == 0 {
                    let d = next(width);
                    column.extend([d, d]);
                }
                columns.push(column);
            }
            for i in (1..columns.len()).rev() {
                let j = next(i + 1);
                columns.swap(i, j);
            }
            let masks: Vec<u128> = columns
                .iter()
                .map(|c| c.iter().fold(0, |mask, &d| mask ^ (1u128 << d)))
                .collect();
            let mut basis = [0u128; 128];
            for &column in &masks {
                let mut remainder = column;
                while remainder != 0 {
                    let p = remainder.ilog2() as usize;
                    if basis[p] == 0 {
                        basis[p] = remainder;
                        break;
                    }
                    remainder ^= basis[p];
                }
            }
            let rules = ParityRules::new(n, columns.iter().cloned());
            for sample in 0..100 {
                let syndrome = if sample < 50 {
                    masks.iter().filter(|_| next(2) == 1).fold(0, |s, c| s ^ c)
                } else {
                    (0..n)
                        .filter(|_| next(2) == 1)
                        .fold(0, |s, d| s | (1u128 << d))
                };
                let expected = in_span(syndrome, &basis);
                if sample < 50 {
                    assert!(expected);
                }
                if !expected {
                    rejected += 1;
                }
                let fired = |d| syndrome & (1u128 << d) != 0;
                let accepted =
                    !rules.untouched().iter().any(|&d| fired(d)) && rules.check(fired).is_none();
                assert_eq!(
                    accepted, expected,
                    "n={n}, trial={trial}, sample={sample}, syndrome={syndrome:x}, columns={columns:?}"
                );
            }
        }
    }
    assert!(
        rejected > 1000,
        "exercise out-of-span syndromes as well as H·e"
    );
}
