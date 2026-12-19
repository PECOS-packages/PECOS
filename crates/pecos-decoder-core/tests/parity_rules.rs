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
