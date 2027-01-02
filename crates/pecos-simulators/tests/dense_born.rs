// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Compare `DenseStab` with explicit state-vector projectors. Embed five
//! active wires into a larger zero register to test packed boundaries.
use num_complex::Complex64;
use pecos_core::{ClassicalBitId, Gate, QubitId, RngManageable};
use pecos_quantum::{DagCircuit, TickCircuit};
use pecos_random::{SeedableRng, TryRng};
use pecos_simulators::state_vector_test_utils::normalized_z_projection;
use pecos_simulators::{
    AdaptiveResult, CircuitExecutor, CliffordGateable, DenseStab, StabilizerTableauSimulator,
    StateVecSoA, run_adaptive, run_adaptive_deferred, try_apply_gate,
};
use std::convert::Infallible;

#[path = "dense_born/noisy.rs"]
mod noisy;
#[path = "dense_born/product.rs"]
mod product;
#[path = "dense_born/syndrome.rs"]
mod syndrome;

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

// The deferred run is also the one checked against the analytic ket.
// Compare the full paired tableau, including physically invisible dual signs.
fn compare_execution(sim: &mut DenseStab<Words>, dag: &DagCircuit) -> AdaptiveResult {
    let mut eager = sim.clone();
    let reference = run_adaptive(&mut eager, dag).unwrap();
    let result = run_adaptive_deferred(sim, dag).unwrap();
    let log = |r: &AdaptiveResult| {
        r.measurements
            .iter()
            .map(|m| (m.outcome, m.is_deterministic))
            .collect::<Vec<_>>()
    };
    assert_eq!(log(&result), log(&reference));
    assert_eq!(result.classical_bits, reference.classical_bits);
    assert_eq!(sim.rng().0.as_slice(), eager.rng().0.as_slice());
    assert_eq!(sim.full_tableau(), eager.full_tableau());
    result
}

#[test]
fn adaptive_teleportation_preserves_entanglement_on_every_branch() {
    let wires = [0, 64, 128, 63, 127];
    let [data, ancilla, target, partner, _] = wires;
    let mut dag = DagCircuit::new();
    dag.h(&[ancilla]).cx(&[(ancilla, target)]);
    dag.cx(&[(data, ancilla)]).h(&[data]);
    let z_bit = ClassicalBitId::new(3);
    let x_bit = ClassicalBitId::new(1);
    let z = dag.add_gate_auto_wire(Gate::mz(&[data]));
    let x = dag.add_gate_auto_wire(Gate::mz(&[ancilla]));
    dag.set_measurement_target(z, z_bit);
    dag.set_measurement_target(x, x_bit);
    let correct_x = dag.add_gate_auto_wire(Gate::x(&[target]));
    let correct_z = dag.add_gate_auto_wire(Gate::z(&[target]));
    dag.set_condition(correct_x, x_bit, true);
    dag.set_condition(correct_z, z_bit, true);

    for bits in 0..4 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bits, 2));
        // The incoming state has a relative i phase with a spectator.
        let a = QubitId(data);
        sim.h(&[a]).sz(&[a]).cx(&[(a, QubitId(partner))]);
        let r = compare_execution(&mut sim, &dag);
        assert_eq!(sim.rng().0.len(), 0);
        assert_eq!(
            r.classical_bits,
            [false, bits & 2 != 0, false, bits & 1 != 0]
        );
        assert_eq!(r.measurements.len(), 2);
        for (j, m) in r.measurements.iter().enumerate() {
            assert!(!m.is_deterministic);
            assert_eq!(m.outcome, bits & (1 << j) != 0);
        }
        // The two Bell outcomes are still on data and ancilla. After the
        // corrections, the target and partner must be (|00>+i|11>)/sqrt(2).
        let mut ket = [Complex64::ZERO; 32];
        ket[bits] = Complex64::ONE * std::f64::consts::FRAC_1_SQRT_2;
        ket[bits | 0b1100] = Complex64::I * std::f64::consts::FRAC_1_SQRT_2;
        check_ket(&sim, wires, &ket);
    }
}

#[test]
fn adaptive_branch_lengths_overwrites_and_hidden_preparations() {
    let wires = [0, 64, 128, 63, 127];
    let [a, b, c, d, e] = wires;
    let mut dag = DagCircuit::new();
    let flag = ClassicalBitId::new(0);
    let copy = ClassicalBitId::new(2);
    dag.h(&[a, d]).cx(&[(d, e)]);
    let first = dag.add_gate_auto_wire(Gate::mz(&[a]));
    dag.set_measurement_target(first, flag);
    // If the first outcome is one, consume a new random bit and
    // overwrite that very flag. MX must still finish its return rotation.
    let second = dag.add_gate_auto_wire(Gate::mx(&[b]));
    dag.set_condition(second, flag, true);
    dag.set_measurement_target(second, flag);
    let reset = dag.add_gate_auto_wire(Gate::mpz(&[a]));
    dag.set_condition(reset, flag, false);
    dag.set_measurement_target(reset, copy);
    let flip = dag.add_gate_auto_wire(Gate::x(&[c]));
    dag.set_condition(flip, copy, true);
    let hidden = dag.add_gate_auto_wire(Gate::pz(&[d]));
    dag.set_condition(hidden, flag, true);
    let phase = dag.add_gate_auto_wire(Gate::cz(&[(c, e)]));
    dag.set_condition(phase, flag, false);
    dag.mz(&[c]);

    let mut counts = [0; 3];
    let mut hidden_counts = [0; 2];
    for bits in 0..8 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bits, 3));
        let r = compare_execution(&mut sim, &dag);
        let x = bits & 1 != 0;
        let y = x && bits & 2 != 0;
        let copied = x && !y;
        let mut expected = vec![(x, false)];
        if x {
            expected.push((y, false));
        }
        if !y {
            expected.push((x, true));
        }
        expected.push((copied, true));
        assert_eq!(r.classical_bits, [y, false, copied]);
        assert_eq!(
            r.measurements
                .iter()
                .map(|m| (m.outcome, m.is_deterministic))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(sim.rng().0.len(), 2 - usize::from(x) - usize::from(y));
        counts[usize::from(r.measurements[0].outcome) + usize::from(r.classical_bits[0])] += 1;

        // On the short paths d,e remain entangled. On the longest
        // path d is reset and e holds the unreported preparation bit.
        let mut ket = [Complex64::ZERO; 32];
        let h = std::f64::consts::FRAC_1_SQRT_2;
        if y {
            let unreported = (bits >> 2) & 1;
            let base = 1 | (unreported << 4);
            ket[base] = Complex64::ONE * h;
            ket[base | 2] = -Complex64::ONE * h;
            let probe = &sim.mz(&[QubitId(e)])[0];
            assert!(probe.is_deterministic);
            hidden_counts[usize::from(probe.outcome)] += 1;
        } else if copied {
            for i in [4, 6] {
                ket[i] = Complex64::ONE * 0.5;
                ket[i | 0b1_1000] = -Complex64::ONE * 0.5;
            }
        } else {
            ket[0] = Complex64::ONE * h;
            ket[24] = Complex64::ONE * h;
        }
        check_ket(&sim, wires, &ket);
    }
    assert_eq!(counts, [4, 2, 2]);
    assert_eq!(hidden_counts, [1, 1]);
}

#[test]
fn adaptive_preflight_checks_even_untaken_gates_before_mutation() {
    let mut sim = DenseStab::with_rng(2, fair_bits(0, 1));
    sim.h(&[QubitId(0)]);
    let before = sim.full_tableau();
    let zero = ClassicalBitId::new(0);
    let high = ClassicalBitId::new(2);
    for (gate, condition, target, width) in [
        (Gate::x(&[2]), zero, None, 1),
        (Gate::t(&[1]), zero, None, 1),
        (Gate::mz(&[0, 1]), zero, Some(zero), 1),
        (Gate::x(&[0]), high, None, 1),
        (Gate::mz(&[1]), zero, Some(high), 1),
    ] {
        let mut dag = DagCircuit::new();
        dag.mz(&[0]);
        let node = dag.add_gate_auto_wire(gate);
        dag.set_condition(node, condition, true);
        if let Some(dest) = target {
            dag.set_measurement_target(node, dest);
        }
        dag.set_num_cbits(width);
        assert!(run_adaptive(&mut sim, &dag).is_err());
        assert!(run_adaptive_deferred(&mut sim, &dag).is_err());
        assert_eq!(sim.full_tableau(), before);
        assert_eq!(sim.rng().0.len(), 1);
    }
}

#[test]
fn adaptive_feedback_requires_absolute_measurement_outcomes() {
    use pecos_simulators::{BitmaskPauliProp, Mast, PauliProp};

    let mut dag = DagCircuit::new();
    dag.h(&[2]); // Would conjugate a tracked X into Z before the first read.
    let bit = ClassicalBitId::new(0);
    let read = dag.add_gate_auto_wire(Gate::mz(&[0]));
    dag.set_measurement_target(read, bit);
    let flip = dag.add_gate_auto_wire(Gate::x(&[1]));
    dag.set_condition(flip, bit, true);
    dag.mz(&[1]);

    // A state simulator reports 00 or 11. Propagating an X error through
    // the conditional X alone cannot account for the change of branch.
    for expected in [false, true] {
        let mut state = StateVecSoA::new(3);
        if expected {
            state.x(&[QubitId(0)]);
        }
        let result = run_adaptive(&mut state, &dag).unwrap();
        assert_eq!(result.classical_bits, [expected]);
        assert_eq!(result.measurements.len(), 2);
        assert!(result.measurements.iter().all(|r| r.outcome == expected));
    }
    let mut sparse = PauliProp::new();
    let mut packed = BitmaskPauliProp::new();
    sparse.track_x(&[0, 2]);
    packed.track_x(&[0, 2]);
    assert!(run_adaptive(&mut sparse, &dag).is_err());
    assert!(run_adaptive(&mut packed, &dag).is_err());
    assert!(sparse.contains_x(2) && packed.contains_x(2));
    let mut counter = Mast::new(3, 1).injection_counter();
    assert!(run_adaptive(&mut counter, &dag).is_err());
}

#[test]
fn adaptive_unrepresentable_classical_register_fails_before_mutation() {
    let mut dag = DagCircuit::new();
    dag.h(&[0]).mz(&[0]);
    dag.set_num_cbits(usize::MAX);
    let mut sim = DenseStab::with_rng(1, fair_bits(0, 1));
    let before = sim.full_tableau();
    for run in [
        run_adaptive::<DenseStab<Words>>,
        run_adaptive_deferred::<Words>,
    ] {
        assert!(run(&mut sim, &dag).is_err());
        assert_eq!(sim.full_tableau(), before);
        assert_eq!(sim.rng().0.len(), 1);
    }
}

#[test]
fn adaptive_register_starts_fresh_and_follows_insertion_order() {
    let mut sim = DenseStab::with_rng(3, fair_bits(0, 0));
    let mut dag = DagCircuit::new();
    dag.set_num_cbits(1);
    let empty = compare_execution(&mut sim, &dag);
    assert!(empty.measurements.is_empty());
    assert_eq!(empty.classical_bits, [false]);

    let flag = ClassicalBitId::new(0);
    let hole = dag.add_gate_auto_wire(Gate::h(&[2]));
    let write = dag.add_gate_auto_wire(Gate::mz(&[0]));
    dag.set_measurement_target(write, flag);
    dag.remove_gate(hole);
    // A recycled earlier node on a different wire still tests the new bit.
    let flip = dag.add_gate_auto_wire(Gate::x(&[1]));
    dag.set_condition(flip, flag, true);
    dag.mz(&[1]);
    sim.x(&[QubitId(0)]);
    let first = compare_execution(&mut sim, &dag);
    assert_eq!(first.classical_bits, [true]);
    assert!(first.measurements[1].outcome);

    // The next run retains the quantum state. Its classical register
    // starts false, so neither the read nor the flip should fire.
    dag.set_condition(write, flag, true);
    let second = compare_execution(&mut sim, &dag);
    assert_eq!(second.classical_bits, [false]);
    assert_eq!(second.measurements.len(), 1);
    assert!(second.measurements[0].is_deterministic && second.measurements[0].outcome);
}

#[test]
fn deferred_feedforward_survives_skips_and_changes_the_next_decision() {
    let mut dag = DagCircuit::new();
    let flag = ClassicalBitId::new(0);
    dag.h(&[64]);
    let coin = dag.add_gate_auto_wire(Gate::mz(&[64]));
    dag.set_measurement_target(coin, flag);
    let y = dag.add_gate_auto_wire(Gate::y(&[0]));
    dag.set_condition(y, flag, true);
    let reset = dag.add_gate_auto_wire(Gate::pz(&[0]));
    dag.set_condition(reset, flag, false);
    // |b,0> -> |b,b> -> |b,+/- >. Reading X must recover b without
    // drawing a word. Overwriting the flag controls a final correction.
    dag.cx(&[(0, 128)]).h(&[128]);
    let read = dag.add_gate_auto_wire(Gate::mx(&[128]));
    dag.set_measurement_target(read, flag);
    let undo = dag.add_gate_auto_wire(Gate::x(&[0]));
    dag.set_condition(undo, flag, true);
    dag.h(&[0]);
    for bit in 0..2 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bit, 1));
        let r = compare_execution(&mut sim, &dag);
        assert_eq!(r.measurements.len(), 2);
        assert_eq!(r.classical_bits, [bit == 1]);
        assert!(r.measurements[1].is_deterministic);
        assert_eq!(r.measurements[1].outcome, bit == 1);
        let probe = sim.mx(&[QubitId(0)])[0].outcome;
        assert!(!probe);
    }
}

#[test]
fn deferred_signs_cross_packed_words_and_composite_gates() {
    let sites = [0, 1, 2, 63, 64, 65, 127, 128, 192, 256];
    let pairs = [(0, 256), (1, 128), (65, 63), (64, 127), (192, 2)];
    let mut dag = DagCircuit::new();
    for gate in [
        Gate::y(&sites),
        Gate::cx(&pairs),
        Gate::f(&[1, 65, 128]),
        Gate::z(&[2, 65, 256]),
        Gate::syy(&pairs),
        Gate::cy(&pairs),
        Gate::x(&[63, 64]),
        Gate::swap(&pairs),
        Gate::sxxdg(&pairs),
        Gate::szz(&pairs),
        Gate::mx(&[0, 128]),
        Gate::x(&sites),
        Gate::mpz(&[1, 127]),
        Gate::y(&[2]),
        Gate::qalloc(&[2]),
        Gate::x(&[192, 256]),
        Gate::px(&[192]),
        Gate::z(&[192]),
        Gate::mz_free(&[256]),
        Gate::z(&[63, 65]),
        Gate::pz(&[63]),
        Gate::x(&sites),
        Gate::x(&sites),
        Gate::z(&[256]),
    ] {
        dag.add_gate_auto_wire(gate);
    }
    for tape in [0, 0x155, 0x0aa, 0x1ff] {
        let mut sim = DenseStab::with_rng(257, fair_bits(tape, 9));
        sim.h(&sites.map(QubitId)).sz(&[QubitId(256)]);
        compare_execution(&mut sim, &dag);
    }
}

#[test]
fn unresolved_bell_read_controls_spectator_phase_and_reset() {
    let wires = [64, 128, 0, 63, 127];
    let [a, b, c, d, e] = wires;
    let flag = ClassicalBitId::new(0);
    let mut dag = DagCircuit::new();
    dag.h(&[a, c]).sz(&[c]).cx(&[(a, b), (c, d)]);
    dag.y(&[b]);
    let coin = dag.add_gate_auto_wire(Gate::mz(&[b]));
    dag.set_measurement_target(coin, flag);
    let phase = dag.add_gate_auto_wire(Gate::z(&[d]));
    dag.set_condition(phase, flag, true);
    dag.mz(&[a]);
    let reset = dag.add_gate_auto_wire(Gate::mpz(&[b]));
    dag.set_measurement_target(reset, flag);
    let copy = dag.add_gate_auto_wire(Gate::x(&[e]));
    dag.set_condition(copy, flag, true);
    dag.mz(&[b, e]);
    for bit in 0..2 {
        let mut sim = DenseStab::with_rng(129, fair_bits(bit, 1));
        let r = compare_execution(&mut sim, &dag);
        let value = bit != 0;
        assert_eq!(r.classical_bits, [value]);
        assert_eq!(
            r.measurements
                .iter()
                .map(|m| (m.outcome, m.is_deterministic))
                .collect::<Vec<_>>(),
            [
                (value, false),
                (!value, true),
                (value, true),
                (false, true),
                (value, true)
            ]
        );
        assert_eq!(sim.rng().0.len(), 0);
        // a = 1-b_original, b = 0 after reset, e = b_original.
        // The c,d amplitudes retain their relative phase i*(-1)^b_original.
        let mut ket = [Complex64::ZERO; 32];
        let base = (1 - bit) | (bit << 4);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        ket[base] = Complex64::ONE * h;
        ket[base | 0b1100] = Complex64::I * if value { -h } else { h };
        check_ket(&sim, wires, &ket);
    }
}

#[test]
fn every_two_qubit_frame_preserves_bell_correlations_and_repeatability() {
    use pecos_core::Pauli::{I, X, Y, Z};
    let [a, b] = [64, 128];
    for left in [I, X, Y, Z] {
        for right in [I, X, Y, Z] {
            for basis in [X, Y, Z] {
                let mut dag = DagCircuit::new();
                dag.h(&[a]).cx(&[(a, b)]);
                for (q, op) in [(a, left), (b, right)] {
                    match op {
                        I => continue,
                        X => dag.x(&[q]),
                        Y => dag.y(&[q]),
                        Z => dag.z(&[q]),
                    };
                }
                // The adaptive gate set expresses MY via a basis change.
                if basis == Y {
                    dag.sx(&[b, a]);
                }
                dag.add_gate_auto_wire(if basis == X {
                    Gate::mx(&[b, a])
                } else {
                    Gate::mz(&[b, a])
                });
                if basis == Y {
                    dag.sxdg(&[b, a]);
                }
                // |Phi+> has signs +XX, -YY and +ZZ. Each local
                // anticommutation reverses the corresponding sign.
                let flips = |op| op != I && op != basis;
                let opposite = (basis == Y) ^ flips(left) ^ flips(right);
                for bit in 0..2 {
                    let mut sim = DenseStab::with_rng(129, fair_bits(bit, 1));
                    let r = compare_execution(&mut sim, &dag);
                    let expected = [bit != 0, (bit != 0) ^ opposite];
                    assert_eq!(r.measurements.len(), 2);
                    let qs = [QubitId(b), QubitId(a)];
                    let repeat = match basis {
                        X => sim.mx(&qs),
                        Y => sim.my(&qs),
                        Z => sim.mz(&qs),
                        I => unreachable!(),
                    };
                    for (i, value) in expected.into_iter().enumerate() {
                        assert_eq!(r.measurements[i].is_deterministic, i == 1);
                        assert_eq!(r.measurements[i].outcome, value);
                        assert!(repeat[i].is_deterministic);
                        assert_eq!(repeat[i].outcome, value);
                    }
                }
            }
        }
    }
}
