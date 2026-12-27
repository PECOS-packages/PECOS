// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Check both public collapse paths on every signed two-qubit tableau.
//! The oracle composes operators by acting on the four computational basis
//! states, independently of packed masks, crossing counts and pivot scoring.
use pecos_simulators::{DenseStab, DenseStabColOnly, QubitId, StabilizerSimulator};
use std::collections::{HashSet, VecDeque};

/// Column b of a Pauli matrix has one nonzero entry, i^phase at row r.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Operator([(usize, u8); 4]);

impl Operator {
    fn from_row(row: &str) -> Self {
        // The tableau prints XZ as Y and the factor of i separately.
        let (sign, body) = row.split_at(1);
        assert!(matches!(sign, "+" | "-"));
        let phase = 2 * u8::from(sign == "-") + u8::from(body.starts_with('i'));
        let sites = body.strip_prefix('i').unwrap_or(body);
        assert_eq!(sites.len(), 2);
        assert!(sites.bytes().all(|b| b"IXYZ".contains(&b)));
        Self(std::array::from_fn(|b| {
            let mut r = b;
            let mut e = phase;
            for (q, op) in sites.bytes().enumerate() {
                if matches!(op, b'Z' | b'Y') && b & (1 << q) != 0 {
                    e += 2;
                }
                if matches!(op, b'X' | b'Y') {
                    r ^= 1 << q;
                }
            }
            (r, e % 4)
        }))
    }

    fn times(self, rhs: Self) -> Self {
        Self(rhs.0.map(|(b, e)| {
            let (r, f) = self.0[b];
            (r, (e + f) % 4)
        }))
    }

    fn negative(self) -> Self {
        Self(self.0.map(|(r, e)| (r, (e + 2) % 4)))
    }
}

// S0, S1, D0, D1. The canonical commutators imply linear independence.
type Basis = [Operator; 4];

fn basis(sim: &impl StabilizerSimulator) -> Basis {
    let s = sim.stab_tableau();
    let d = sim.destab_tableau();
    let mut rows = s.lines().chain(d.lines());
    std::array::from_fn(|_| Operator::from_row(rows.next().unwrap()))
}

fn check_basis(rows: Basis) {
    for (i, a) in rows.iter().enumerate() {
        assert_eq!(a.times(*a), Operator::from_row("+II"));
        for (j, b) in rows[..i].iter().enumerate() {
            let ba = b.times(*a);
            assert_eq!(a.times(*b), if i == j + 2 { ba.negative() } else { ba });
        }
    }
}

fn check_branches(sim: &impl StabilizerSimulator, before: Basis) -> usize {
    let mut checked = 0;
    for (q, z) in [Operator::from_row("+ZI"), Operator::from_row("+IZ")]
        .into_iter()
        .enumerate()
    {
        let anticommutes = |a: &Operator| a.times(z) != z.times(*a);
        if !before[..2].iter().any(anticommutes) {
            continue;
        }
        for outcome in [false, true] {
            let mut branch = sim.clone();
            let result = branch.mz_forced(q, outcome);
            assert!(!result.is_deterministic && result.outcome == outcome);
            let after = basis(&branch);
            check_basis(after);

            // Accept either eligible pivot. All other signed rows must
            // implement the corresponding operator product exactly.
            let signed_z = if outcome { z.negative() } else { z };
            let p = after[..2].iter().position(|&a| a == signed_z).unwrap();
            let pivot = before[p];
            assert!(anticommutes(&pivot));
            assert_eq!(after[p + 2], pivot);
            for i in [1 - p, 3 - p] {
                let a = before[i];
                assert_eq!(after[i], if anticommutes(&a) { pivot.times(a) } else { a });
            }
            let repeat = branch.mz_forced(q, !outcome);
            assert!(repeat.is_deterministic && repeat.outcome == outcome);
            assert_eq!(basis(&branch), after);
            checked += 1;
        }
    }
    checked
}

fn enumerate<S: StabilizerSimulator>() {
    let initial = S::with_seed(2, 42);
    let mut visited = HashSet::from([basis(&initial)]);
    let mut queue = VecDeque::from([initial]);
    let mut checked = 0;
    while let Some(sim) = queue.pop_front() {
        let before = basis(&sim);
        check_basis(before);
        checked += check_branches(&sim, before);

        // H and S on either wire and CX generate the Clifford group.
        for gate in 0..5 {
            let mut next = sim.clone();
            match gate {
                0 | 1 => next.h(&[QubitId(gate)]),
                2 | 3 => next.sz(&[QubitId(gate - 2)]),
                _ => next.cx(&[(QubitId(0), QubitId(1))]),
            };
            if visited.insert(basis(&next)) {
                queue.push_back(next);
            }
        }
    }
    // 15 choices for S0, 8 for D0, then 3 and 2 in their complement.
    // Each row has two signs. A given Z lies in 3/15 of stabilizer spans.
    assert_eq!(visited.len(), 15 * 8 * 3 * 2 * 16);
    assert_eq!(checked, visited.len() * 2 * 2 * 12 / 15);
}

#[test]
fn dense_two_qubit_collapse() {
    enumerate::<DenseStab>();
}

#[test]
fn column_only_two_qubit_collapse() {
    enumerate::<DenseStabColOnly>();
}
