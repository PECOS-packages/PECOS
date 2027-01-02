// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Exercise the concrete tick and DAG executors, validation, buffers and public dispatch.
use pecos_core::{Angle64, ClassicalBitId, Gate, PauliString};
use pecos_quantum::{DagCircuit, TickCircuit};
use pecos_simulators::{
    CircuitExecutor, CliffordGateable, DenseStab, QubitId, StabilizerTableauSimulator,
    run_adaptive, run_adaptive_deferred, try_apply_gate,
};

#[test]
fn bell_batches_report_in_encounter_order_across_reuse() {
    // Spill both SmallVec adapters and cross the word boundary. Each
    // control is random. Its partner has the same bit except where X
    // preceded entanglement. The i phase from CY cannot affect Z reads.
    let controls = [9, 6, 5, 4, 1, 7, 3, 0, 2];
    let targets = [64, 62, 67, 65, 63, 70, 68, 69, 66];
    let pairs = std::array::from_fn::<_, 9, _>(|i| (controls[i], targets[i]));
    let mut reversed = targets;
    reversed.reverse();
    let mut c = TickCircuit::new();
    c.tick().h(&controls).x(&[64, 62, 70]);
    c.tick().cy(&pairs);
    c.tick().mz(&controls);
    c.tick().mpz(&reversed);
    c.tick().mz_free(&targets);
    c.tick().qalloc(&targets);
    c.tick().px(&targets);
    c.tick().z(&[67, 70]);
    c.tick().mx(&reversed);
    c.tick().mz(&controls);
    let mut sim = DenseStab::with_seed(71, 42);
    let values = CircuitExecutor::new(&c).run(&mut sim).unwrap();
    let n = pairs.len();
    assert_eq!(values.len(), 5 * n);
    for (i, &target) in targets.iter().enumerate() {
        let j = n - 1 - i;
        let bit = values[i].outcome;
        assert!(!values[i].is_deterministic);
        assert_eq!(values[n + j].outcome, bit ^ matches!(target, 64 | 62 | 70));
        assert!(!values[2 * n + i].outcome);
        assert_eq!(values[3 * n + j].outcome, matches!(target, 67 | 70));
        assert_eq!(values[4 * n + i].outcome, bit);
    }
    assert!(values[n..].iter().all(|r| r.is_deterministic));
}

#[test]
fn adaptive_and_product_measurements_share_the_corrected_state() {
    let bit = ClassicalBitId::new(0);
    for expected in [false, true] {
        let mut sim = DenseStab::with_seed(65, 42);
        let mut dag = DagCircuit::new();
        dag.h(&[0]).cx(&[(0, 64)]).y(&[64]);
        let measurement = dag.add_gate_auto_wire(Gate::mz(&[64]));
        dag.set_measurement_target(measurement, bit);
        let flip = dag.add_gate_auto_wire(Gate::x(&[0]));
        dag.set_condition(flip, bit, expected);

        // Pending Y makes the Bell bits opposite. After reading b on wire 64,
        // flipping wire 0 when b == expected leaves wire 0 equal to expected.
        let result = run_adaptive_deferred(&mut sim, &dag).unwrap();
        let [read] = result.measurements.as_slice() else {
            panic!("expected one Bell readout");
        };
        assert!(!read.is_deterministic);
        assert_eq!(result.classical_bits, [read.outcome]);

        // The second frame flips wire 64. XX projects onto a Bell state
        // in the same parity sector, with YY = -(XX)(ZZ).
        let pair = [0, 64];
        let checks = [
            PauliString::zs(&pair),
            PauliString::xs(&pair),
            PauliString::ys(&pair),
        ];
        let results = sim
            .measure_pauli_products_with_frame(&PauliString::x(64), &checks)
            .unwrap();
        let [zz, xx, yy] = results.as_slice() else {
            panic!("expected three parity readouts");
        };
        assert!(zz.is_deterministic && !xx.is_deterministic && yy.is_deterministic);
        assert_eq!(zz.outcome, expected ^ !read.outcome);
        assert_eq!(yy.outcome, !(xx.outcome ^ zz.outcome));

        // Decode with the eager executor. Both Bell labels must survive
        // after the product call has discarded its local frame.
        let mut decode = DagCircuit::new();
        decode.cx(&[(0, 64)]).mz(&[64]);
        decode.add_gate_auto_wire(Gate::mx(&[0]));
        let decoded = run_adaptive(&mut sim, &decode).unwrap();
        assert_eq!(decoded.measurements.len(), 2);
        assert!(decoded.measurements.iter().all(|r| r.is_deterministic));
        assert_eq!(decoded.measurements[0].outcome, zz.outcome);
        assert_eq!(decoded.measurements[1].outcome, xx.outcome);
    }
}

#[test]
fn rotations_preserve_axis_sign_and_composition_order() {
    let mut sim = DenseStab::with_seed(2, 42);
    let mut out = Vec::new();
    let zero = Angle64::ZERO;
    let quarter = Angle64::QUARTER_TURN;
    let half = Angle64::HALF_TURN;
    // XX(pi) flips both inputs, then Ry(-pi/2) on q1 maps |1> to
    // |+>. Reversing the order leaves |-> and changes the first bit.
    let gate = Gate::u2q(
        [[-quarter, zero, zero], [zero; 3]],
        [half, zero, zero],
        [[zero; 3]; 2],
        &[(1, 0)],
    );
    try_apply_gate(&mut sim, &gate, &mut out).unwrap();
    try_apply_gate(&mut sim, &Gate::h(&[1]), &mut out).unwrap();
    try_apply_gate(&mut sim, &Gate::mz(&[1, 0]), &mut out).unwrap();
    // Positive Rx(pi/2) maps +Z to -Y. Positive Rz(pi/2) then maps -Y to +X.
    try_apply_gate(&mut sim, &Gate::rx(quarter, &[1]), &mut out).unwrap();
    try_apply_gate(&mut sim, &Gate::rz(quarter, &[1]), &mut out).unwrap();
    try_apply_gate(&mut sim, &Gate::mx(&[1]), &mut out).unwrap();
    assert_eq!(
        out.iter().map(|r| r.outcome).collect::<Vec<_>>(),
        [false, true, false]
    );
    assert!(out.iter().all(|r| r.is_deterministic));
}

#[test]
fn capacity_is_preflighted_but_late_unsupported_gates_keep_the_prefix() {
    let mut sim = DenseStab::with_seed(3, 42);
    let initial = sim.full_tableau();
    let mut c = TickCircuit::new();
    c.tick().x(&[2]);
    c.tick().cx(&[(2, 3)]);
    assert!(CircuitExecutor::new(&c).run(&mut sim).is_err());
    assert_eq!(sim.full_tableau(), initial);

    let mut c = TickCircuit::new();
    c.tick().x(&[2]);
    c.tick().rz(Angle64::from_turn_ratio(1, 8), &[0]);
    c.tick().x(&[1]);
    assert!(CircuitExecutor::new(&c).run(&mut sim).is_err());
    let mut expected = DenseStab::with_seed(3, 42);
    expected.x(&[QubitId(2)]);
    assert_eq!(sim.full_tableau(), expected.full_tableau());

    let mut out = sim.mz(&[QubitId(2)]);
    for bad in [
        Gate::cx(&[(2, 1), (1, 0)]),
        Gate::mz(&[1, 1]),
        Gate::x(&[1, 3]),
    ] {
        assert!(try_apply_gate(&mut sim, &bad, &mut out).is_err());
        assert_eq!(out.len(), 1);
        assert!(out[0].outcome && out[0].is_deterministic);
        assert_eq!(sim.full_tableau(), expected.full_tableau());
    }
}

#[test]
fn reject_entire_rotation_before_any_component_runs() {
    let bad = Angle64::from_turn_ratio(1, 8);
    let z = Angle64::ZERO;
    let q = Angle64::QUARTER_TURN;
    let late = [[bad, z, z], [z; 3]];
    let early = [[q, z, z], [z; 3]];
    let empty: [(usize, usize); 0] = [];
    let mut sim = DenseStab::with_seed(2, 42);
    let mut results = sim.mz(&[QubitId(1)]);
    sim.h(&[QubitId(0)]);
    let initial = sim.full_tableau();
    for gate in [
        Gate::u(bad, z, q, &[0]),
        Gate::rxxryyrzz(q, q, bad, &[(0, 1)]),
        Gate::u2q(late, [q; 3], early, &[(0, 1)]),
        Gate::u2q(late, [q; 3], early, &empty),
        Gate::rxyxy2q(bad, q, &empty),
    ] {
        gate.validate().unwrap();
        assert!(try_apply_gate(&mut sim, &gate, &mut results).is_err());
        assert_eq!(sim.full_tableau(), initial);
        assert_eq!(results.len(), 1);
        assert!(!results[0].outcome && results[0].is_deterministic);
    }
}
