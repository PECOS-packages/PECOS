use super::*;

fn tiny_noise(spread: f64) -> GeneralNoiseModel {
    GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(1e-200)
                .with_default_recovery(false)
                .with_reload_on_prep(true)
                .with_lost_partner_loss_probability(spread)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build()
}

fn walk_qubits(
    catalog: &LossCatalog,
    qubits: &[usize],
    cutoff: f64,
) -> crate::loss_dem::trajectory::WalkResult {
    let program = &catalog.replay.program;
    let seeds = program
        .roots
        .iter()
        .filter(|seed| seed.qubits.iter().any(|q| qubits.contains(q)))
        .collect::<Vec<_>>();
    program
        .walk(&seeds, cutoff, 1000, ReplayOptions::default())
        .unwrap()
}

#[test]
fn jr_nonempty_group_underflow_diagnoses_empty_group() {
    for empty_first in [false, true] {
        let mut c = TickCircuit::new();
        for empty in [empty_first, !empty_first] {
            let (a, b) = if empty { (0, 1) } else { (2, 3) };
            c.tick().idle(1, &[a]);
            c.tick()
                .try_add_gate(Gate::idle(4e199, vec![b.into()]))
                .unwrap();
            probe(&mut c, &[a, b]);
            c.tick().cz(&[(a, b)]);
            if empty {
                c.tick().x(&[1]);
                // Keep the groups separate when Y is scheduled second: A is
                // healthy at Y's later CX30, after its requested probe fired.
                c.tick().pz(&[0]);
            } else {
                c.tick().cx(&[(3, 0)]);
            }
        }
        let cutoff = 6e-201;
        let catalog = physical(&c, &tiny_noise(1e-200), cutoff);
        assert!(catalog.underflows.is_empty());
        let x = walk_qubits(&catalog, &[0, 1], cutoff);
        let y = walk_qubits(&catalog, &[2, 3], cutoff);
        // X's .5e-200/.5e-200 recovery children prune, with no underflow.
        assert!(x.paths.is_empty());
        assert!(x.underflows.is_empty());
        assert!(!x.dropped.is_empty());
        // Y's no-spread path keeps prior 1e-200*.4. Its spread child vanishes
        // at 1e-200*1e-200, before the later prior. Solo q3's .4e-200 child
        // merely prunes, so only the joint walk supplies underflow evidence.
        assert_eq!(y.paths.len(), 1);
        close(y.paths[0].weight / 1e-200, 0.4);
        assert_eq!(y.underflows.len(), 1);
        let x_flags = if empty_first {
            flags(&[0, 1])
        } else {
            flags(&[2, 3])
        };
        let y_flags = if empty_first {
            flags(&[2, 3])
        } else {
            flags(&[0, 1])
        };
        assert_eq!(y.underflows[0].flags, y_flags);
        assert!(matches!(
            ShotDemBuilder::new(&catalog).unwrap().assignments(&flags(&[0, 1, 2, 3]), limits()),
            Err(AssignmentError::Replay { probes, message })
                if probes == x_flags
                    && message.contains("no positive alternatives in joint replay")
                    && message.contains("shot-compatible joint path in this refinement pass")
                    && message.contains("lower min_branch_weight")
        ));
    }
}

#[test]
fn jr_flagless_roots_leave_underflowing_connector() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick()
        .try_add_gate(Gate::idle(4e199, vec![1.into()]))
        .unwrap();
    c.tick().cz(&[(0, 1)]);
    for _ in 0..7 {
        c.tick().x(&[1]);
    }
    probe(&mut c, &[0, 1]);
    c.tick().idle(1, &[2, 3]);
    c.tick().cz(&[(2, 3)]);
    c.tick().cx(&[(2, 4)]);
    c.tick().x(&[2, 3]);
    probe(&mut c, &[2, 3, 4]);
    let cutoff = 1e-202;
    let catalog = physical(&c, &tiny_noise(0.5), cutoff);
    assert!(catalog.underflows.is_empty());
    assert!(catalog.report.dropped_mass_by_flags.is_empty());
    let x = walk_qubits(&catalog, &[0, 1], cutoff);
    assert!(x.underflows.is_empty());
    assert!(x.paths.iter().all(|path| path.flags != flags(&[0, 1])));
    let y = walk_qubits(&catalog, &[2, 3], cutoff);
    assert!(y.dropped.is_empty());
    // All eight completed Y paths vanish on multiplication by the later prior,
    // so Y is empty too. The pass-wide diagnosis is not specific to the {p4}
    // example: spread to q4 followed by both roots recovering flagless leaves p4 at
    // 1e-200*.5*.5*.5 before the later 1e-200: its 1.25e-401 product vanishes,
    // and its cone {p4} misses empty X's probes.
    assert_eq!(y.paths.len(), 8);
    assert!(y.paths.iter().all(|path| path.weight == 0.0));
    assert_eq!(y.underflows.len(), 8);
    assert!(!x.dropped.is_empty());
    let loss = y
        .underflows
        .iter()
        .find(|loss| loss.flags == flags(&[4]))
        .unwrap();
    assert_eq!(loss.possible_probes(&catalog.replay.program), flags(&[4]));
    // With both groups empty, this also pins that the first empty group, X,
    // is reported. X supplies pruning evidence; requesting only Y has none.
    for include_x in [true, false] {
        let requested = if include_x {
            flags(&[0, 1, 2, 3, 4])
        } else {
            flags(&[2, 3, 4])
        };
        let empty = if include_x {
            flags(&[0, 1])
        } else {
            flags(&[2, 3, 4])
        };
        assert!(matches!(
            ShotDemBuilder::new(&catalog).unwrap().assignments(&requested, limits()),
            Err(AssignmentError::Replay { probes, message })
                if probes == empty
                    && message.contains("no positive alternatives in joint replay")
                    && !message.contains("no catalog explanation")
                    && message.contains("lower min_branch_weight") == include_x
        ));
    }
}

#[test]
fn jr_underflow_hint_includes_catalog_only_pruning() {
    for cutoff in [0.0, 1e-201] {
        let mut c = TickCircuit::new();
        c.tick().idle(1, &[0, 1]);
        probe(&mut c, &[0, 1]);
        c.tick().cz(&[(0, 1)]);
        c.tick()
            .try_add_gate(Gate::idle(0.01, vec![2.into()]))
            .unwrap();
        let catalog = physical(&c, &tiny_noise(0.0), cutoff);
        let joint = walk_qubits(&catalog, &[0, 1], cutoff);
        assert!(joint.dropped.is_empty());
        assert_eq!(joint.underflows.len(), 1);
        // The joint product is 1e-400. Only the unflagged .01*1e-200 catalog
        // seed prunes at the positive cutoff; its empty key fits the shot.
        assert_eq!(
            catalog.report.dropped_mass_by_flags.is_empty(),
            cutoff == 0.0
        );
        let error = ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0, 1]), limits())
            .unwrap_err();
        assert!(matches!(&error, AssignmentError::Replay { message, .. }
            if message.contains("no positive alternatives in joint replay")));
        assert_eq!(
            error.to_string().contains("lower min_branch_weight"),
            cutoff > 0.0
        );
    }
}

#[test]
fn jr_cross_group_joint_pruning_alone_marks_dynamics() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(9, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(1, 4)]);
    c.tick().idle(4, &[2]);
    probe(&mut c, &[2]);
    c.tick().x(&[4]);
    probe(&mut c, &[1]); // p3 is outside the requested shot.
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(1.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.04);
    // Solo B recovers at X1 (.45), or spreads and splits at X4 (.225 each).
    // The latter leaves also flag p3, so only the recovered branch fits F.
    // A=.1 and D=.4 survive too: no catalog path prunes at all.
    assert!(catalog.report.dropped_mass_by_flags.is_empty());
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots[..2].iter().collect::<Vec<_>>(),
            0.04,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // Joint AB recovers at X1 (.05), or spreads and splits at X4 (.025 each).
    // Both X4 children prune after p2 but before p3. Later prior B=.9 makes
    // their total omitted mass .045, solely at the cross-group key {p0,p1,p2}.
    assert_eq!(walk.dropped.len(), 1);
    close(walk.dropped[&flags(&[0, 1, 2])], 0.045);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 1]
    );
    close(shot.assignments[0][0].weight, 0.045 / (0.9 * 0.1));
    close(shot.assignments[1][0].weight, 0.4 / 0.6);
    close(shot.pruned_mass_upper_bound, 0.045);
    assert!(shot.approximations.contains(&Approximation::PrunedDynamics));
}

#[test]
fn jr_deferred_underflow_hint_uses_whole_pass() {
    for empty_first in [true, false] {
        let mut c = TickCircuit::new();
        for empty in [empty_first, !empty_first] {
            if empty {
                c.tick().idle(1, &[0, 1]);
                probe(&mut c, &[0, 1]);
                c.tick().cz(&[(0, 1)]);
            } else {
                c.tick().idle(1, &[2]);
                c.tick()
                    .try_add_gate(Gate::idle(4e199, vec![3.into()]))
                    .unwrap();
                probe(&mut c, &[2, 3]);
                c.tick().cz(&[(2, 3)]);
                for _ in 0..4 {
                    c.tick().x(&[3]);
                }
            }
        }
        let noise = GeneralNoiseModel::builder()
            .with_noiseless_gate(GateType::CZ)
            .with_loss(
                QubitLoss::builder()
                    .with_idle_rate(1e-200)
                    .with_default_recovery(false)
                    .with_lost_partner_loss_probability(0.0)
                    .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                    .build()
                    .unwrap(),
            )
            .build();
        let catalog = physical(&c, &noise, 1e-201);
        assert!(catalog.report.dropped_mass_by_flags.is_empty());
        assert!(catalog.underflows.is_empty());
        let builder = ShotDemBuilder::new(&catalog).unwrap();
        let empty_flags = if empty_first {
            flags(&[0, 1])
        } else {
            flags(&[2, 3])
        };
        // X's two 1e-200 priors underflow jointly, without pruning. Y starts
        // at 1e-200 and its fourth recovery splits 1.25e-201 into two pruned
        // 6.25e-202 children; later prior .4 gives dropped mass 5e-202.
        // Solo Y's .4 recovery tree never approaches the cutoff.
        for all in [false, true] {
            let requested = if all {
                flags(&[0, 1, 2, 3])
            } else {
                empty_flags.clone()
            };
            let error = builder.assignments(&requested, limits()).unwrap_err();
            assert!(matches!(
                &error,
                AssignmentError::Replay { probes, message }
                    if probes == &empty_flags
                        && message.contains("no positive alternatives in joint replay")
            ));
            assert_eq!(error.to_string().contains("lower min_branch_weight"), all);
        }
    }
}

#[test]
fn jr_catalog_cover_errors_require_missing_probe_relevance() {
    for incompatible in [false, true] {
        let mut c = TickCircuit::new();
        c.tick().idle(1, &[2]);
        probe(&mut c, &[2]); // p0: an unrelated, already covered probe.
        c.tick().x(&[2]);
        if incompatible {
            c.tick().cx(&[(0, 1)]);
        }
        probe(&mut c, if incompatible { &[0, 1] } else { &[0] });
        let noise = model(
            QubitLoss::builder()
                .with_idle_rate(1e-200)
                .with_default_recovery(false)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0)
                .add_events_channel(
                    LossSite::BeforeTwoQubit,
                    0.2,
                    &BTreeMap::from([("LI".into(), 0.5), ("IL".into(), 0.5)]),
                )
                .build()
                .unwrap(),
        );
        let catalog = physical(&c, &noise, 0.0);
        let loss = &catalog.underflows.values().next().unwrap()[0];
        assert_eq!(loss.possible_probes(&catalog.replay.program), flags(&[0]));
        let requested = if incompatible {
            flags(&[0, 1, 2])
        } else {
            flags(&[0, 1])
        };
        // The 1e-400 tail only flags p0. It cannot supply uncovered p1, nor
        // replace an incompatible LI/IL cover member for {p1,p2}.
        assert!(matches!(
            ShotDemBuilder::new(&catalog)
                .unwrap()
                .assignments(&requested, limits()),
            Err(AssignmentError::NoAssignment {
                pruning_possible: false,
                ..
            })
        ));
    }
}

#[test]
fn jr_empty_joint_group_checks_catalog_connector_cone() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(4, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().idle(2, &[2]);
    probe(&mut c, &[2]);
    c.tick().cx(&[(2, 3)]);
    c.tick().cz(&[(2, 0)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_recovery_channel(LossSite::BeforeTwoQubit, f64::from_bits(1), 0.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.06);
    // AB's two .05 recovery children prune. Its own walk has no underflow.
    // C's .2 * smallest-subnormal FN branch vanishes with p2 already set.
    // Its surviving recovery branch is healthy at CZ20. The vanished FN tail
    // would still be lost there, sharing that action with A, so it could have
    // joined the components. Noiseless CZ cannot spread to p0 or p1; the cone
    // still meets only p2, outside AB's probes.
    let loss = &catalog.underflows.values().next().unwrap()[0];
    assert_eq!(loss.possible_probes(&catalog.replay.program), flags(&[2]));
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0, 1, 2]), limits()),
        Err(AssignmentError::Replay { probes, message })
            if probes == flags(&[0, 1])
                && message.contains("no positive joint path")
                && message.contains("no catalog explanation")
    ));
}

#[test]
fn jr_partner_pauli_range_loss_is_not_pruning() {
    let mut c = TickCircuit::new();
    c.tick().idle(2, &[0]);
    probe(&mut c, &[0]);
    c.tick().cx(&[(0, 1)]);
    let noise = GeneralNoiseModel::builder()
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .with_lost_partner_pauli_model(&BTreeMap::from([
                    ("I".into(), 1.0),
                    ("X".into(), f64::from_bits(1)),
                ]))
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.06);
    let walk = walk_qubits(&catalog, &[0], 0.06);
    // The I child retains .2. The X child is .2 * the smallest subnormal,
    // which rounds to zero before the cutoff: range loss, not pruning.
    assert_eq!(walk.paths.len(), 1);
    close(walk.paths[0].weight, 0.2);
    assert_eq!(walk.underflows.len(), 1);
    assert!(walk.dropped.is_empty());
    assert!(catalog.report.dropped_mass_by_flags.is_empty());
    let program = &catalog.replay.program;
    let (_, dropped, _) = program
        .walk_reference(&program.roots[0], 0.06, 100, ReplayOptions::default())
        .unwrap();
    assert!(dropped.is_empty());
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert!(!shot.approximations.contains(&Approximation::PrunedDynamics));
}
