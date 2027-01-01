// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Compare `DenseStab` with explicit state-vector projectors. Embed five
//! active wires into a larger zero register to test packed boundaries.
use num_complex::Complex64;
use pecos_core::{Gate, QubitId, RngManageable};
use pecos_quantum::TickCircuit;
use pecos_random::{SeedableRng, TryRng};
use pecos_simulators::state_vector_test_utils::normalized_z_projection;
use pecos_simulators::{
    CircuitExecutor, CliffordGateable, DenseStab, StabilizerTableauSimulator, StateVecSoA,
    try_apply_gate,
};
use std::convert::Infallible;

const EPS: f64 = 1e-12;

fn prepare(sim: &mut impl CliffordGateable, wires: [usize; 5]) {
    let [a, b, c, d, fixed] = wires.map(QubitId);
    // The first three controls are still zero. The fixed negative Z
    // now needs the product of four stabilizers to recover its sign.
    sim.x(&[fixed])
        .cx(&[(a, fixed)])
        .cx(&[(b, fixed)])
        .cx(&[(c, fixed)])
        .h(&[a, b, c])
        .sz(&[b])
        .szdg(&[c])
        .cx(&[(a, d)])
        .cz(&[(b, c)])
        .cx(&[(b, a)])
        .h(&[a])
        .x(&[d]);
}

// Check each signed operator on the entire normalized state, including
// relative phases between basis strings with the same readout bit.
fn check_ket(sim: &impl StabilizerTableauSimulator, wires: [usize; 5], ket: &[Complex64]) {
    assert!((ket.iter().map(Complex64::norm_sqr).sum::<f64>() - 1.0).abs() < EPS);
    let rows = sim.stab_tableau();
    assert_eq!(rows.lines().count(), sim.num_qubits());
    for row in rows.lines() {
        let (sign, body) = row.split_at(1);
        let mut factor = match sign {
            "+" => Complex64::ONE,
            "-" => -Complex64::ONE,
            _ => panic!("invalid sign in {row}"),
        };
        let sites = if let Some(ops) = body.strip_prefix('i') {
            factor *= Complex64::I;
            ops
        } else {
            body
        };
        assert_eq!(sites.len(), sim.num_qubits());
        let mut flip = 0;
        let mut negate = 0;
        for (q, op) in sites.bytes().enumerate() {
            assert!(matches!(op, b'I' | b'X' | b'Y' | b'Z'));
            let Some(i) = wires.iter().position(|&wire| wire == q) else {
                assert!(matches!(op, b'I' | b'Z'), "spectator flipped by {row}");
                continue;
            };
            // In the printed tableau Y denotes XZ, with i in the prefix.
            if matches!(op, b'X' | b'Y') {
                flip |= 1 << i;
            }
            if matches!(op, b'Z' | b'Y') {
                negate |= 1 << i;
            }
        }
        for (x, &amplitude) in ket.iter().enumerate() {
            let signed = if (x & negate).count_ones().is_multiple_of(2) {
                factor
            } else {
                -factor
            };
            assert!(
                (ket[x ^ flip] - signed * amplitude).norm() < EPS,
                "{row}, {x}"
            );
        }
    }
}

fn weight(ket: &[Complex64], q: usize, outcome: bool) -> f64 {
    ket.iter()
        .enumerate()
        .filter(|(x, _)| (x & (1 << q) != 0) == outcome)
        .map(|(_, c)| c.norm_sqr())
        .sum()
}

fn branches(sim: &DenseStab, wires: [usize; 5], ket: &[Complex64], order: &[usize]) -> usize {
    check_ket(sim, wires, ket);
    let Some((&q, rest)) = order.split_first() else {
        return 1;
    };
    let mut leaves = 0;
    for b in [false, true] {
        let p = weight(ket, q, b);
        let mut branch = sim.clone();
        let result = branch.mz_forced(wires[q], b);
        if p < EPS {
            assert!(result.is_deterministic && result.outcome != b);
            check_ket(&branch, wires, ket);
            continue;
        }
        assert_eq!(result.outcome, b);
        let expected = if result.is_deterministic { 1.0 } else { 0.5 };
        assert!((p - expected).abs() < EPS);
        let post = normalized_z_projection(ket, q, b, "forced branch");
        leaves += branches(&branch, wires, &post, rest);
    }
    leaves
}

#[test]
fn signed_collapse_matches_every_nonzero_projected_state() {
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, [0, 1, 2, 3, 4]);
    let full = oracle.state();
    // Undo the last H. Now d = !(a XOR b), so measuring any two of
    // these sites determines the third, with a branch-dependent sign.
    oracle.h(&[QubitId(0)]);
    let correlated = oracle.state();
    for wires in [[0, 1, 2, 3, 4], [0, 64, 128, 63, 127]] {
        let mut sim = DenseStab::with_seed(1 + *wires.iter().max().unwrap(), 9);
        prepare(&mut sim, wires);
        let orders = [[4, 0, 0, 3, 1, 2], [2, 1, 3, 4, 3, 0]];
        for order in orders {
            assert_eq!(branches(&sim, wires, &full, &order), 16);
        }
        sim.h(&[QubitId(wires[0])]);
        for order in orders {
            assert_eq!(branches(&sim, wires, &correlated, &order), 8);
        }
    }
}

// A scripted stream checks the exact threshold and number of draws
// without a statistical test or any assumption about a seeded PRNG.
#[derive(Debug, Clone)]
struct Words(std::vec::IntoIter<u32>);

impl SeedableRng for Words {
    type Seed = [u8; 4];

    fn from_seed(seed: Self::Seed) -> Self {
        Self(vec![u32::from_le_bytes(seed)].into_iter())
    }
}

impl TryRng for Words {
    type Error = Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.0.next().expect("unexpected draw"))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        panic!("unexpected u64")
    }

    fn try_fill_bytes(&mut self, _: &mut [u8]) -> Result<(), Self::Error> {
        panic!("unexpected byte request")
    }
}

#[test]
fn sampled_batch_consumes_one_word_per_random_read() {
    let wires = [0, 64, 128, 63, 127];
    let order = [4, 0, 0, 3, 1, 2, 4];
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, [0, 1, 2, 3, 4]);
    for bits in 0..16 {
        let words = (0..4)
            .map(|i| match (i % 2, bits & (1 << i) != 0) {
                (0, false) => 0x7fff_ffff,
                (0, true) => 0x8000_0000,
                (_, false) => 0,
                (_, true) => u32::MAX,
            })
            .collect::<Vec<_>>();
        let mut sim = DenseStab::with_rng(129, Words(words.into_iter()));
        prepare(&mut sim, wires);
        // Repeated reads must cross a batch boundary. Each batch has
        // distinct operands, as required by CliffordGateable.
        let targets = order.map(|q| QubitId(wires[q]));
        let mut results = sim.mz(&targets[..2]);
        results.extend(sim.mz(&targets[2..]));
        assert_eq!(results.len(), order.len());
        let mut ket = oracle.state();
        let mut draws = 0;
        for (q, result) in order.into_iter().zip(results) {
            let p = weight(&ket, q, result.outcome);
            if result.is_deterministic {
                assert!((p - 1.0).abs() < EPS);
            } else {
                assert!((p - 0.5).abs() < EPS);
                assert_eq!(result.outcome, bits & (1 << draws) != 0);
                draws += 1;
            }
            ket = normalized_z_projection(&ket, q, result.outcome, "sampled branch");
        }
        assert_eq!(draws, 4);
        assert_eq!(sim.rng().0.len(), 0);
        check_ket(&sim, wires, &ket);
    }
}

// Build |v><v| from the eigenket in the input basis, independently of
// the simulator's H, SX and SX-dagger implementations.
fn project_axis(ket: &[Complex64], q: usize, y: bool, minus: bool) -> (f64, Vec<Complex64>) {
    let phase = if y { Complex64::I } else { Complex64::ONE };
    let v = if minus { -phase } else { phase } * std::f64::consts::FRAC_1_SQRT_2;
    let mut projected = vec![Complex64::ZERO; ket.len()];
    let mut probability = 0.0;
    for x in 0..ket.len() {
        let other = x | (1 << q);
        if x != other {
            let overlap = ket[x] * std::f64::consts::FRAC_1_SQRT_2 + v.conj() * ket[other];
            probability += overlap.norm_sqr();
            projected[x] = overlap * std::f64::consts::FRAC_1_SQRT_2;
            projected[other] = overlap * v;
        }
    }
    (probability, projected)
}

#[test]
fn xy_batches_match_original_basis_projectors() {
    let wires = [0, 64, 128, 63, 127];
    let mut oracle = StateVecSoA::new(5);
    prepare(&mut oracle, [0, 1, 2, 3, 4]);
    let order = [2, 0, 3, 1, 4];
    let sites = order.map(|q| QubitId(wires[q]));
    for y in [false, true] {
        // Check every prefix independently so collapse is checked while
        // spectators can still be entangled. Include the empty batch.
        for len in 0..=order.len() {
            for bits in 0..(1 << len) {
                let words: Vec<u32> = (0..len)
                    .map(|i| {
                        if bits & (1 << i) == 0 {
                            0x7fff_ffff
                        } else {
                            0x8000_0000
                        }
                    })
                    .collect();
                let mut sim = DenseStab::with_rng(129, Words(words.into_iter()));
                prepare(&mut sim, wires);
                let targets = &sites[..len];
                let results = if y { sim.my(targets) } else { sim.mx(targets) };
                assert_eq!(results.len(), len);
                let mut ket = oracle.state();
                let mut draws = 0;
                for (&q, result) in order.iter().zip(&results) {
                    let (p, mut post) = project_axis(&ket, q, y, result.outcome);
                    let (other, _) = project_axis(&ket, q, y, !result.outcome);
                    assert!((p + other - 1.0).abs() < EPS);
                    if result.is_deterministic {
                        assert!((p - 1.0).abs() < EPS);
                    } else {
                        assert!((p - 0.5).abs() < EPS);
                        assert_eq!(result.outcome, bits & (1 << draws) != 0);
                        draws += 1;
                    }
                    for z in &mut post {
                        *z /= p.sqrt();
                    }
                    ket = post;
                }
                check_ket(&sim, wires, &ket);
                let repeated = if y { sim.my(targets) } else { sim.mx(targets) };
                assert_eq!(repeated.len(), len);
                for (a, b) in results.iter().zip(repeated) {
                    assert!(b.is_deterministic && b.outcome == a.outcome);
                }
                assert_eq!(sim.rng().0.len(), len - draws);
                check_ket(&sim, wires, &ket);
            }
        }
    }
}

#[test]
fn dense_bell_batch_conditions_on_earlier_outcomes() {
    let q = [0, 1, 2, 3].map(QubitId);
    for word in [0, u32::MAX] {
        // Exactly one draw is available. The second qubit is marginally
        // random, but its outcome is fixed once the first has been read.
        let mut sim = DenseStab::with_rng(4, Words(vec![word].into_iter()));
        sim.h(&q[..1]).cx(&[(q[0], q[1])]);
        let results = sim.mz(&q);
        let bit = word != 0;
        assert_eq!(
            results
                .iter()
                .map(|m| (m.outcome, m.is_deterministic))
                .collect::<Vec<_>>(),
            [(bit, false), (bit, true), (false, true), (false, true)]
        );
    }
}

#[test]
fn deterministic_measurement_can_require_a_preparation_correction() {
    let [xp, xn, yp, yn, zp, zn] = [0, 1, 2, 3, 4, 5].map(QubitId);
    // Prepare the opposite eigenstate for each signed observable. All six
    // outcomes are known before correction, so the RNG has no words.
    let mut sim = DenseStab::with_rng(6, Words(Vec::new().into_iter()));
    sim.x(&[xp, yp, zp]).h(&[xp, xn, yp, yn]).sz(&[yp, yn]);
    for result in [
        sim.mpx(&[xp]),
        sim.mpnx(&[xn]),
        sim.mpy(&[yp]),
        sim.mpny(&[yn]),
        sim.mpz(&[zp]),
        sim.mpnz(&[zn]),
    ] {
        assert_eq!(result.len(), 1);
        assert!(result[0].outcome && result[0].is_deterministic);
    }
    // Read the corrected states in the positive basis on each axis.
    for pair in [sim.mx(&[xp, xn]), sim.my(&[yp, yn]), sim.mz(&[zp, zn])] {
        assert_eq!(pair.len(), 2);
        assert!(!pair[0].outcome && pair[1].outcome);
        assert!(pair.iter().all(|m| m.is_deterministic));
    }
}

#[test]
fn bell_x_agrees_and_y_anticorrelates() {
    let [a, b] = [QubitId(128), QubitId(0)];
    for (word, bit) in [(0, false), (u32::MAX, true)] {
        let mut bell = DenseStab::with_rng(129, Words(vec![word].into_iter()));
        bell.h(&[a]).cx(&[(a, b)]);
        let mut x = bell.clone();
        let mut results = Vec::new();
        try_apply_gate(&mut x, &Gate::mx(&[a, b]), &mut results).unwrap();
        assert_eq!(results.len(), 2);
        assert!(!results[0].is_deterministic && results[0].outcome == bit);
        assert!(results[1].is_deterministic && results[1].outcome == bit);
        let first = &bell.my(&[b])[0];
        let second = &bell.my(&[a])[0];
        assert!(!first.is_deterministic && first.outcome == bit);
        assert!(second.is_deterministic && second.outcome != bit);
    }
}

#[test]
fn signed_y_eigenstates_need_no_draws() {
    let mut sim = DenseStab::with_rng(2, Words(Vec::new().into_iter()));
    let [a, b] = [QubitId(0), QubitId(1)];
    sim.h(&[a, b]).sz(&[a]).szdg(&[b]);
    for _ in 0..2 {
        let r = sim.my(&[b, a]);
        assert!(r[0].is_deterministic && r[0].outcome);
        assert!(r[1].is_deterministic && !r[1].outcome);
    }
}

fn fair_bits(bits: usize, count: usize) -> Words {
    Words(
        (0..count)
            .map(|i| {
                if bits & (1 << i) == 0 {
                    0x7fff_ffff
                } else {
                    0x8000_0000
                }
            })
            .collect::<Vec<_>>()
            .into_iter(),
    )
}

#[test]
fn interleaved_joint_outcomes_and_conditional_states() {
    let wires = [0, 64, 128, 63, 127];
    let [a, b, c, d, e] = wires;
    let mut circuit = TickCircuit::new();
    circuit.tick().h(&[a, c]);
    circuit.tick().cx(&[(a, b), (c, d)]);
    circuit.tick().mx(&[a]);
    circuit.tick().h(&[b]);
    circuit.tick().x(&[b]);
    circuit.tick().mz(&[b]);
    circuit.tick().pz(&[c]);
    circuit.tick().mpz(&[a]);
    circuit.tick().mz(&[a, c]);
    circuit.tick().h(&[b, d]);
    circuit.tick().sz(&[d]).szdg(&[b]);
    circuit.tick().cx(&[(d, e)]);
    circuit.tick().px(&[c]);
    circuit.tick().cx(&[(c, a)]);
    circuit.tick().mx(&[c, a]);
    circuit.tick().h(&[a, c]);
    circuit.tick().cx(&[(c, a)]);

    // The first Bell pair has opposite X outcomes. The hidden Z read
    // on the second selects d. Reading a in Z is fresh, as is the first
    // X read on the new Bell pair. Enumerate the entire four-bit space.
    let mut counts = [0; 8];
    let mut yx = [0; 8];
    for bits in 0..16 {
        let [x, hidden, y, w] = [1, 2, 4, 8].map(|mask| bits & mask != 0);
        let mut sim = DenseStab::with_rng(129, fair_bits(bits, 5));
        // Start from |1> on a. Its H produces the minus Bell state,
        // so b has the opposite X outcome until the subsequent flip.
        sim.x(&[QubitId(a)]);
        let result = CircuitExecutor::new(&circuit).run(&mut sim).unwrap();
        assert_eq!(sim.rng().0.len(), 1); // reserve one word for the YX probe
        assert_eq!(
            result
                .iter()
                .map(|r| (r.outcome, r.is_deterministic))
                .collect::<Vec<_>>(),
            [
                (x, false),
                (x, true),
                (y, false),
                (false, true),
                (false, true),
                (w, false),
                (w, true)
            ]
        );
        let id = usize::from(result[0].outcome)
            + 2 * usize::from(result[2].outcome)
            + 4 * usize::from(result[5].outcome);
        counts[id] += 1;

        // a=0, c=w. b has relative phase -i*(-1)^x. The d,e pair is
        // (|00> + i*(-1)^hidden |11>)/sqrt(2). Check every signed row.
        let mut ket = [Complex64::ZERO; 32];
        let base = usize::from(w) << 2;
        let pair = (1 << 3) | (1 << 4);
        let b_phase = if x { Complex64::I } else { -Complex64::I };
        let de_phase = if hidden { -Complex64::I } else { Complex64::I };
        ket[base] = Complex64::new(0.5, 0.0);
        ket[base | 2] = b_phase * 0.5;
        ket[base | pair] = de_phase * 0.5;
        ket[base | pair | 2] = b_phase * de_phase * 0.5;
        check_ket(&sim, wires, &ket);

        // Y_d X_e has eigenvalue (-1)^hidden. Either first outcome
        // gives the same parity, so the extra probe bit can be fixed.
        let yd = &sim.my(&[QubitId(d)])[0];
        let xe = &sim.mx(&[QubitId(e)])[0];
        assert!(!yd.is_deterministic && xe.is_deterministic);
        assert_eq!(yd.outcome ^ xe.outcome, hidden);
        assert_eq!(sim.rng().0.len(), 0);
        yx[id] += if yd.outcome == xe.outcome { 1 } else { -1 };
    }
    // Each public string has probability 2/16. Conditioning on it leaves
    // a mixture on d,e with zero coherence between |00> and |11>.
    assert_eq!(counts, [2; 8]);
    assert_eq!(yx, [0; 8]);
}

#[test]
fn hidden_random_read_can_produce_a_public_deterministic_bit() {
    let mut circuit = TickCircuit::new();
    circuit.tick().h(&[0]);
    circuit.tick().cx(&[(0, 64)]);
    circuit.tick().qalloc(&[0]);
    circuit.tick().mz(&[64, 0]);
    let mut counts = [0; 2];
    for bit in 0..2 {
        let mut sim = DenseStab::with_rng(65, fair_bits(bit, 1));
        let r = CircuitExecutor::new(&circuit).run(&mut sim).unwrap();
        assert_eq!(sim.rng().0.len(), 0);
        assert_eq!(r.len(), 2);
        assert!(r.iter().all(|m| m.is_deterministic));
        assert!(!r[1].outcome);
        assert_eq!(r[0].outcome, bit != 0);
        counts[usize::from(r[0].outcome)] += 1;
    }
    assert_eq!(counts, [1, 1]);
}
