// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Check public Clifford gates and collapse on every signed two-qubit tableau.
//! Also test disjoint batches across packed word boundaries.
//! The oracle composes operators by acting on the four computational basis
//! states, independently of packed masks, crossing counts and pivot scoring.
//! Random wider tableaux check collapse across word boundaries.
use num_complex::Complex64;
use pecos_core::{Clifford, Gate};
use pecos_random::{PecosRng, RngExt};
use pecos_simulators::{
    CliffordGateable, DenseStab, DenseStabColOnly, DenseStabRowOnly, GpuStab, GpuStabOpt,
    GpuStabParallel, QubitId, SparseColOnly, SparseRowOnly, StabilizerSimulator,
    StabilizerTableauSimulator, try_apply_gate,
};
use std::collections::{HashSet, VecDeque};

/// Split a printed row into its power of i and its Pauli sites.
fn parse_row(row: &str) -> (u8, &[u8]) {
    // The tableau prints XZ as Y and the factor of i separately.
    let (sign, body) = row.split_at(1);
    assert!(matches!(sign, "+" | "-"));
    let phase = 2 * u8::from(sign == "-") + u8::from(body.starts_with('i'));
    let sites = body.strip_prefix('i').unwrap_or(body).as_bytes();
    assert!(sites.iter().all(|b| b"IXYZ".contains(b)));
    (phase, sites)
}

/// Column b of a Pauli matrix has one nonzero entry, i^phase at row r.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Operator([(usize, u8); 4]);

impl Operator {
    fn from_row(row: &str) -> Self {
        let (phase, sites) = parse_row(row);
        assert_eq!(sites.len(), 2);
        Self(std::array::from_fn(|b| {
            let mut r = b;
            let mut e = phase;
            for (q, op) in sites.iter().enumerate() {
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

// Check U P = P' U on every basis vector. All gates except H are
// permutations with phases. Use their matrices on qubit 0 (the low bit)
// directly, without using tableau conjugation rules.
fn check_gates<S: StabilizerSimulator>(sim: &S, before: Basis) {
    let a = QubitId(0);
    let b = QubitId(1);
    let check = |u: Operator, after: &S| {
        for (p, image) in before.into_iter().zip(basis(after)) {
            assert_eq!(u.times(p), image.times(u), "gate {u:?} on {p:?}");
        }
    };
    check(Operator::from_row("+XI"), sim.clone().x(&[a]));
    check(Operator::from_row("+iYI"), sim.clone().y(&[a]));
    check(Operator::from_row("+ZI"), sim.clone().z(&[a]));
    check(
        Operator([(0, 0), (1, 1), (2, 0), (3, 1)]),
        sim.clone().sz(&[a]),
    );
    check(
        Operator([(0, 0), (1, 3), (2, 0), (3, 3)]),
        sim.clone().szdg(&[a]),
    );
    check(
        Operator([(0, 0), (3, 0), (2, 0), (1, 0)]),
        sim.clone().cx(&[(a, b)]),
    );
    check(
        Operator([(0, 0), (1, 0), (2, 0), (3, 2)]),
        sim.clone().cz(&[(a, b)]),
    );

    // H sends |b⟩ to two amplitudes of equal magnitude, with a relative
    // minus on odd inputs. Drop the common normalization on both sides.
    for (p, image) in before.into_iter().zip(basis(sim.clone().h(&[a]))) {
        for (input, (r, phase)) in p.0.into_iter().enumerate() {
            let mut left = [None; 4];
            let mut right = [None; 4];
            for bit in 0..2 {
                left[(r & 2) | bit] = Some((phase + 2 * u8::from(r & bit != 0)) % 4);
                let (out, e) = image.0[(input & 2) | bit];
                right[out] = Some((e + 2 * u8::from(input & bit != 0)) % 4);
            }
            assert_eq!(left, right, "H on {p:?} at {input}");
        }
    }
}

// The canonical two-qubit matrices index the first operand as the
// high bit. Use (1, 0) to match Operator's little-endian basis.
fn apply_clifford(sim: &mut DenseStab, gate: Clifford) {
    let one = [QubitId(0)];
    let pair = [(QubitId(1), QubitId(0))];
    apply_batch(sim, gate, &one, &pair);
}

fn apply_batch(sim: &mut DenseStab, gate: Clifford, one: &[QubitId], pair: &[(QubitId, QubitId)]) {
    if let Some(tag) = gate.to_gate_type() {
        let qubits = if gate.is_1q() {
            one.to_vec()
        } else {
            pair.iter().flat_map(|&(a, b)| [a, b]).collect()
        };
        let mut results = Vec::new();
        try_apply_gate(sim, &Gate::simple(tag, qubits), &mut results).unwrap();
        assert!(results.is_empty());
    } else {
        // The remaining Cliffords are only available via the trait.
        match gate {
            Clifford::H2 => sim.h2(one),
            Clifford::H3 => sim.h3(one),
            Clifford::H4 => sim.h4(one),
            Clifford::H5 => sim.h5(one),
            Clifford::H6 => sim.h6(one),
            Clifford::F2 => sim.f2(one),
            Clifford::F2dg => sim.f2dg(one),
            Clifford::F3 => sim.f3(one),
            Clifford::F3dg => sim.f3dg(one),
            Clifford::F4 => sim.f4(one),
            Clifford::F4dg => sim.f4dg(one),
            Clifford::ISWAP => sim.iswap(pair),
            Clifford::ISWAPdg => sim.iswapdg(pair),
            Clifford::G => sim.g(pair),
            Clifford::Gdg => sim.gdg(pair),
            _ => panic!("missing Clifford {gate:?}"),
        };
    }
}

// Compare U P and P' U directly on |00>, ..., |11>. This uses neither
// a tableau update rule nor the gate's decomposition to predict P'.
fn check_dispatch(sim: &DenseStab, before: Basis) {
    for &gate in Clifford::all() {
        let mut next = sim.clone();
        apply_clifford(&mut next, gate);
        let entry = |row: usize, col: usize| {
            if let Some(u) = gate.canonical_1q_matrix() {
                if row / 2 != col / 2 {
                    return Complex64::ZERO;
                }
                let k = 2 * (2 * (row % 2) + col % 2);
                Complex64::new(u[k], u[k + 1])
            } else {
                let u = gate.canonical_2q_matrix().unwrap();
                let k = 2 * (4 * row + col);
                Complex64::new(u[k], u[k + 1])
            }
        };
        for (p, image) in before.into_iter().zip(basis(&next)) {
            for (col, (r, phase)) in p.0.into_iter().enumerate() {
                for (k, (row, e)) in image.0.into_iter().enumerate() {
                    let left = entry(row, r) * Complex64::i().powu(phase.into());
                    let right = entry(k, col) * Complex64::i().powu(e.into());
                    assert!(
                        (left - right).norm() < 1e-12,
                        "{gate:?} on {p:?} at ({row}, {col})"
                    );
                }
            }
        }
    }
}

/// Signed two-qubit tableaux: 15 choices for S0, 8 for D0, then 3 and 2 in
/// their complement. Each row has two signs.
const TABLEAUX: usize = 15 * 8 * 3 * 2 * 16;

fn enumerate_collapse<S: StabilizerSimulator>(mut check_step: impl FnMut(&S, Basis)) {
    let mut checked = 0;
    let initial = S::with_seed(2, 42);
    assert_eq!(
        basis(&initial),
        ["+ZI", "+IZ", "+XI", "+IX"].map(Operator::from_row)
    );
    let mut visited = HashSet::from([basis(&initial)]);
    let mut queue = VecDeque::from([initial]);
    while let Some(sim) = queue.pop_front() {
        let before = basis(&sim);
        check_basis(before);
        check_step(&sim, before);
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
    assert_eq!(visited.len(), TABLEAUX);
    // A given Z lies in 3/15 of stabilizer spans.
    assert_eq!(checked, TABLEAUX * 2 * 2 * 12 / 15);
}

#[test]
fn dense_two_qubit_collapse() {
    let mut seen = HashSet::new();
    enumerate_collapse::<DenseStab>(|sim, before| {
        check_gates(sim, before);
        if before.iter().any(|p| !seen.contains(p)) {
            check_dispatch(sim, before);
            seen.extend(before);
        }
    });
    assert_eq!(seen.len(), 30); // all signed nonidentity two-qubit Paulis
}

#[test]
fn column_only_two_qubit_collapse() {
    enumerate_collapse::<DenseStabColOnly>(check_gates);
}

#[test]
fn other_layouts_two_qubit_collapse() {
    enumerate_collapse::<DenseStabRowOnly>(check_gates);
    enumerate_collapse::<SparseColOnly>(check_gates);
    enumerate_collapse::<SparseRowOnly>(check_gates);
    enumerate_collapse::<GpuStab>(check_gates);
    enumerate_collapse::<GpuStabOpt>(check_gates);
    enumerate_collapse::<GpuStabParallel>(check_gates);
}

/// i^phase X^x Z^z on up to 128 qubits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WideRow {
    phase: u8,
    x: u128,
    z: u128,
}

impl WideRow {
    fn from_row(row: &str) -> Self {
        let (phase, sites) = parse_row(row);
        let mask = |ops: [u8; 2]| {
            let bit = |(q, op)| u128::from(ops.contains(op)) << q;
            sites.iter().enumerate().map(bit).sum()
        };
        Self {
            phase,
            x: mask(*b"XY"),
            z: mask(*b"ZY"),
        }
    }

    fn times(self, rhs: Self) -> Self {
        // Each Z of self that moves past an X of rhs adds a minus.
        let crossings = (self.z & rhs.x).count_ones() % 2;
        Self {
            phase: (self.phase + rhs.phase + 2 * u8::from(crossings == 1)) % 4,
            x: self.x ^ rhs.x,
            z: self.z ^ rhs.z,
        }
    }
}

// The two-qubit tableaux fit in one word. Check the signed collapse rule
// where rows and columns span three 32-bit words and two 64-bit words.
fn check_wide_collapse<S: StabilizerSimulator>() {
    let n = 70;
    let rows = |sim: &S| -> Vec<WideRow> {
        let (s, d) = (sim.stab_tableau(), sim.destab_tableau());
        s.lines().chain(d.lines()).map(WideRow::from_row).collect()
    };
    let mut rng = PecosRng::seed_from_u64(1954);
    let mut sim = S::with_seed(n, 42);
    for _ in 0..40 {
        for _ in 0..4 * n {
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            sim.h(&[QubitId(a)])
                .sz(&[QubitId(b)])
                .cx(&[(QubitId(a), QubitId(b))]);
        }
        let before = rows(&sim);
        let q = rng.random_range(0..n);
        let outcome = rng.random_bool(0.5);
        let result = sim.mz_forced(q, outcome);
        assert!(!result.is_deterministic && result.outcome == outcome);

        let after = rows(&sim);
        let signed_z = WideRow {
            phase: 2 * u8::from(outcome),
            x: 0,
            z: 1 << q,
        };
        let p = after[..n].iter().position(|&a| a == signed_z).unwrap();
        let pivot = before[p];
        let anticommutes = |a: WideRow| a.x >> q & 1 == 1;
        assert!(anticommutes(pivot));
        assert_eq!(after[n + p], pivot);
        for i in (0..2 * n).filter(|i| i % n != p) {
            let a = before[i];
            let expected = if anticommutes(a) { pivot.times(a) } else { a };
            assert_eq!(after[i], expected, "row {i}, pivot {p}, site {q}");
        }
    }
}

#[test]
fn collapse_across_word_boundaries() {
    check_wide_collapse::<DenseStab>();
    check_wide_collapse::<DenseStabColOnly>();
    check_wide_collapse::<DenseStabRowOnly>();
    check_wide_collapse::<SparseColOnly>();
    check_wide_collapse::<SparseRowOnly>();
    check_wide_collapse::<GpuStab>();
    check_wide_collapse::<GpuStabOpt>();
    check_wide_collapse::<GpuStabParallel>();
}

#[test]
fn cz_conjugates_signed_destabilizers() {
    let mut sim = DenseStab::with_seed(2, 42);
    let pair = [(QubitId(0), QubitId(1))];
    sim.cx(&pair);
    let before = basis(&sim);
    assert_eq!(before[2], Operator::from_row("+XX"));
    let cz = Operator([(0, 0), (1, 0), (2, 0), (3, 2)]);
    sim.cz(&pair);
    assert_eq!(basis(&sim), before.map(|p| cz.times(p).times(cz)));
}

// Compare both families against a 64x64 Kronecker product. Factor out
// only the unchanged spectator operators, keeping the entire row phase.
fn batch_matrix(gate: Clifford) -> Vec<Complex64> {
    let mut product = vec![Complex64::ONE];
    let mut size = 1;
    let local = if gate.is_1q() {
        gate.canonical_1q_matrix().unwrap().to_vec()
    } else {
        gate.canonical_2q_matrix().unwrap().to_vec()
    };
    let dim = 1 << gate.num_qubits();
    while size < 64 {
        let mut next = Vec::with_capacity(size * dim * size * dim);
        for row in product.chunks_exact(size) {
            for factor in local.chunks_exact(2 * dim) {
                for &entry in row {
                    for z in factor.as_chunks::<2>().0 {
                        next.push(entry * Complex64::new(z[0], z[1]));
                    }
                }
            }
        }
        product = next;
        size *= dim;
    }
    product
}

fn restrict_row(row: &str, wires: &[usize; 6]) -> [(usize, Complex64); 64] {
    let (sign, ops) = row.split_at(row.len() - 129);
    let coefficient = match sign {
        "+" => Complex64::ONE,
        "-" => -Complex64::ONE,
        "+i" => Complex64::i(),
        "-i" => -Complex64::i(),
        _ => panic!("invalid sign {sign:?}"),
    };
    std::array::from_fn(|basis| {
        let mut image = basis;
        let mut phase = coefficient;
        for (bit, &wire) in wires.iter().rev().enumerate() {
            let op = ops.as_bytes()[wire];
            if matches!(op, b'Z' | b'Y') && basis & (1 << bit) != 0 {
                phase = -phase;
            }
            if matches!(op, b'X' | b'Y') {
                image ^= 1 << bit;
            }
        }
        (image, phase)
    })
}

#[test]
fn disjoint_cliffords_conjugate_entangled_rows_across_words() {
    let wires = [128, 1, 0, 127, 64, 63];
    let targets = wires.map(QubitId);
    let pairs = targets
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[a, b]| (a, b))
        .collect::<Vec<_>>();
    let mut sim = DenseStab::with_seed(129, 42);
    // A GHZ generator spans all six operands and two spectators. Include
    // both real and imaginary stored phases and nontrivial dual rows.
    sim.h(&[targets[0]]);
    for q in [1, 0, 127, 64, 63, 3, 126] {
        sim.cx(&[(targets[0], QubitId(q))]);
    }
    sim.sz(&[targets[1], targets[3], targets[5]]);
    sim.h(&[targets[2], targets[4]]);
    sim.x(&[QubitId(126)]);
    let before = sim.stab_tableau() + &sim.destab_tableau();
    assert_eq!(before.lines().count(), 258);

    for &gate in Clifford::all() {
        let mut next = sim.clone();
        apply_batch(&mut next, gate, &targets, &pairs);
        let after = next.stab_tableau() + &next.destab_tableau();
        assert_eq!(after.lines().count(), 258);
        let u = batch_matrix(gate);
        for (i, (p, image)) in before.lines().zip(after.lines()).enumerate() {
            let sites = &p.as_bytes()[p.len() - 129..];
            let out = &image.as_bytes()[image.len() - 129..];
            for j in 0..129 {
                if !wires.contains(&j) {
                    assert_eq!(sites[j], out[j], "{gate:?} row {i}, spectator {j}");
                }
            }
            if wires.iter().all(|&q| sites[q] == b'I') {
                assert_eq!(p, image, "{gate:?} row {i}");
                continue;
            }
            let right = restrict_row(image, &wires);
            for (col, (input, f)) in restrict_row(p, &wires).into_iter().enumerate() {
                for (k, &(row, g)) in right.iter().enumerate() {
                    let diff = u[64 * row + input] * f - g * u[64 * k + col];
                    assert!(diff.norm() < 1e-12, "{gate:?} row {i} entry ({row}, {col})");
                }
            }
        }
    }
}
