use super::*;

fn expect_underflow(catalog: &LossCatalog, probes: &BTreeSet<ProbeId>) {
    let builder = ShotDemBuilder::new(catalog).unwrap();
    for error in [
        builder.assignments(probes, limits()).unwrap_err(),
        match builder.build(probes, limits()).unwrap_err() {
            ShotBuildError::Assignment(error) => error,
            other @ ShotBuildError::Dem(_) => panic!("expected assignment diagnostic, got {other}"),
        },
    ] {
        assert!(
            matches!(error, AssignmentError::Replay { probes: p, message }
            if p == *probes && message.contains("underflow") && message.contains("representable path weights"))
        );
    }
}

#[test]
fn jr_catalog_only_flagging_tail_underflows() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().x(&[0]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Only the 1e-400 FN leaf could flag p0. The recovered 1e-200 leaf has no flags.
    assert_eq!(catalog.roots[0].branches.len(), 1);
    assert!(catalog.roots[0].branches[0].flags.is_empty());
    assert!(
        catalog
            .report
            .underflowed_roots
            .contains(&catalog.roots[0].key)
    );
    expect_underflow(&catalog, &flags(&[0]));
    // The forward loss cone cannot reach the unrelated q1 probe.
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[1]), limits()),
        Err(AssignmentError::NoAssignment { .. })
    ));
}

#[test]
fn jr_vanished_event_seed_is_actionable() {
    let mut c = TickCircuit::new();
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_default_recovery(false)
            .add_events_channel(
                LossSite::BeforeTwoQubit,
                1e-200,
                &BTreeMap::from([("IX".into(), 1.0), ("LI".into(), 1e-200)]),
            )
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    assert!(catalog.roots.is_empty());
    assert_eq!(catalog.report.underflowed_roots.len(), 1);
    expect_underflow(&catalog, &flags(&[0]));
}

#[test]
fn jr_vanished_event_seed_restores_missing_cover() {
    let mut c = TickCircuit::new();
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_default_recovery(false)
            .add_events_channel(
                LossSite::BeforeTwoQubit,
                1e-200,
                &BTreeMap::from([
                    ("LI".into(), 0.5),
                    ("IL".into(), 0.5),
                    ("LL".into(), 1e-200),
                ]),
            )
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Each flag has a retained candidate, but LI and IL belong to the same draw.
    // The only possible cover was LL, whose 1e-400 seed vanished.
    assert_eq!(catalog.roots.len(), 2);
    expect_underflow(&catalog, &flags(&[0, 1]));
}

#[test]
fn jr_catalog_underflow_with_extra_flags_is_irrelevant() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    c.tick().x(&[0]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // The vanished FN path already has p0, so it cannot explain {p1} alone.
    assert_eq!(
        catalog.underflows.values().next().unwrap()[0].flags,
        flags(&[0])
    );
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[1]), limits()),
        Err(AssignmentError::NoAssignment { .. })
    ));
}

#[test]
fn jr_overflow_is_not_misattributed_to_underflow() {
    let mut c = TickCircuit::new();
    let qs: Vec<_> = (0..20).collect();
    c.tick().idle(1, &qs);
    probe(&mut c, &qs);
    for q in 0..19 {
        c.tick().cx(&[(q, q + 1)]);
    }
    for _ in 0..400 {
        c.tick().x(&[0]);
    }
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1.0 - f64::EPSILON)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.1, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    assert!(!catalog.report.underflowed_roots.is_empty());
    // Near-unit draw odds overflow even though the unrelated final FN tail
    // also underflows. Surviving positive weights cannot sum to zero.
    assert!(
        matches!(ShotDemBuilder::new(&catalog).unwrap().build(&flags(&qs), limits()),
        Err(ShotBuildError::Assignment(AssignmentError::Replay { probes, message }))
        if probes == flags(&qs) && message.contains("weight total inf")
            && message.contains("overflow") && !message.contains("underflow"))
    );
}

#[test]
fn jr_joint_cover_prunes_without_underflow() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(4, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.06);
    // Solo weights .1 and .4*.5=.2 survive. The joint walk starts at .1;
    // both recovery children .05 prune, before multiplying the later .4 prior.
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            0.06,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    assert!(walk.paths.is_empty());
    assert!(walk.underflows.is_empty());
    close(walk.dropped.values().sum(), 0.04);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| n.set(0));
    assert!(matches!(
        builder.assignments(&flags(&[0, 1]), limits()),
        Err(AssignmentError::NoAssignment { .. })
    ));
    // A joint walk runs only after root_sets finds a cover, so these visits
    // prove that the error came from selected(), not from cover enumeration.
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| assert!(n.get() > 0));
}

#[test]
fn jr_spread_underflow_is_recorded() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(1e-200)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // The vanished spread leaf has weight 1e-400, already has p0 and can hit p1.
    expect_underflow(&catalog, &flags(&[0, 1]));
}

#[test]
fn jr_no_spread_underflow_is_recorded() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(f64::from_bits(1))
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(1.0 - f64::EPSILON)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Spread rounds back to the smallest subnormal; no-spread times 2^-52 is zero.
    assert_eq!(catalog.roots[0].branches[0].flags, flags(&[0, 1]));
    expect_underflow(&catalog, &flags(&[0]));
}

#[test]
fn jr_partner_pauli_underflow_is_recorded() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    c.tick().cx(&[(0, 1)]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .with_lost_partner_pauli_model(&BTreeMap::from([
                ("I".into(), 1.0),
                ("X".into(), 1e-200),
            ]))
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // I survives at 1e-200; X vanishes at 1e-400, after accumulating p0.
    assert_eq!(
        catalog.underflows[&catalog.roots[0].key][0].flags,
        flags(&[0])
    );
    assert!(
        catalog
            .report
            .underflowed_roots
            .contains(&catalog.roots[0].key)
    );
}

#[test]
fn jr_three_seed_prior_underflow_requires_completed_paths() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1, 2]);
    probe(&mut c, &[0, 1, 2]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let program = &catalog.replay.program;
    let seeds = program.roots.iter().collect::<Vec<_>>();
    let pruned = program
        .walk(&seeds, 1e-199, 100, ReplayOptions::default())
        .unwrap();
    assert!(pruned.paths.is_empty());
    assert!(pruned.underflows.is_empty());
    let completed = program
        .walk(&seeds, 0.0, 100, ReplayOptions::default())
        .unwrap();
    assert_eq!(completed.paths.len(), 1);
    assert_eq!(completed.paths[0].weight.to_bits(), 0.0_f64.to_bits());
    assert_eq!(completed.underflows.len(), 1);
    let loss = &completed.underflows[0];
    assert_eq!(loss.flags, flags(&[0, 1, 2]));
    assert!(loss.relevant(&flags(&[0, 1, 2])));
    assert!(!loss.relevant(&flags(&[0, 1])));
}

#[test]
fn jr_zero_event_weight_is_not_underflow() {
    let mut c = TickCircuit::new();
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_default_recovery(false)
            .add_events_channel(
                LossSite::BeforeTwoQubit,
                1e-200,
                &BTreeMap::from([("IX".into(), 1.0), ("LI".into(), 0.0)]),
            )
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    assert!(catalog.report.underflowed_roots.is_empty());
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0]), limits()),
        Err(AssignmentError::NoAssignment { .. })
    ));
}

#[test]
fn jr_scalar_seed_underflow_is_actionable() {
    for after_pair in [false, true] {
        let mut c = TickCircuit::new();
        if after_pair {
            c.tick().cx(&[(0, 1)]);
        } else {
            c.tick()
                .try_add_gate(Gate::idle(0.25, vec![pecos_core::QubitId(0)]))
                .unwrap();
        }
        probe(&mut c, &[0]);
        let mut builder = GeneralNoiseModel::builder().with_loss(
            QubitLoss::builder()
                .with_idle_rate(f64::from_bits(1))
                .with_default_recovery(false)
                .build()
                .unwrap(),
        );
        if after_pair {
            builder = builder.with_idle_after_2q(0.25);
        }
        let catalog = physical(&c, &builder.build(), 0.0);
        assert!(catalog.roots.is_empty());
        assert_eq!(
            catalog.report.underflowed_roots.len(),
            if after_pair { 2 } else { 1 }
        );
        expect_underflow(&catalog, &flags(&[0]));
    }
}

#[test]
fn jr_hidden_roots_check_distinct_branches_once() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().x(&[0]);
    c.tick().x(&[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    crate::loss_dem::shot::HIDDEN_CHECKS.with(|n| n.set(0));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 3);
    assert!(
        shot.assignments[0]
            .iter()
            .all(|a| a.branches == shot.assignments[0][0].branches)
    );
    crate::loss_dem::shot::HIDDEN_CHECKS.with(|n| assert_eq!(n.get(), 1));
}

#[test]
fn jr_joint_underflow_with_extra_flags_is_irrelevant() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(2, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 2)]);
    probe(&mut c, &[2]);
    c.tick().x(&[2]);
    c.tick().cx(&[(1, 3)]);
    c.tick().cz(&[(0, 1)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.2)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.5)
                .add_recovery_channel(LossSite::BeforeSingleQubit, f64::from_bits(1), 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.07);
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            0.07,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // CX02 splits .2 into .1 paths. Only the spread path accumulates p2;
    // its FN product .1 * smallest-subnormal underflows at X2. Then CX13
    // splits each remaining joint path into .05 children, all pruned.
    // Solo root1 starts at .4, so its .2 children are retained candidates.
    assert!(walk.paths.is_empty());
    assert_eq!(walk.underflows.len(), 1);
    assert_eq!(walk.underflows[0].flags, flags(&[0, 1, 2]));
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| n.set(0));
    assert!(matches!(
        builder.assignments(&flags(&[0, 1]), limits()),
        Err(AssignmentError::NoAssignment { .. })
    ));
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| assert!(n.get() > 0));
}

#[test]
fn jr_catalog_underflow_cone_follows_future_spread() {
    for noisy in [false, true] {
        let mut c = TickCircuit::new();
        probe(&mut c, &[0]);
        c.tick().idle(1, &[0]);
        c.tick().x(&[0]);
        c.tick().cx(&[(0, 1)]);
        probe(&mut c, &[1]);
        let mut builder = GeneralNoiseModel::builder().with_loss(
            QubitLoss::builder()
                .with_idle_rate(1e-200)
                .with_default_recovery(false)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0)
                .build()
                .unwrap(),
        );
        if !noisy {
            builder = builder.with_noiseless_gate(GateType::CX);
        }
        let catalog = physical(&c, &builder.build(), 0.0);
        // The vanished q0 loss cannot flag the earlier p0. It could reach the
        // later q1 probe p1 only through a noisy CX with positive spread.
        assert!(matches!(
            ShotDemBuilder::new(&catalog)
                .unwrap()
                .assignments(&flags(&[0]), limits()),
            Err(AssignmentError::NoAssignment { .. })
        ));
        if noisy {
            expect_underflow(&catalog, &flags(&[1]));
        } else {
            assert!(matches!(
                ShotDemBuilder::new(&catalog)
                    .unwrap()
                    .assignments(&flags(&[1]), limits()),
                Err(AssignmentError::NoAssignment { .. })
            ));
        }
    }
}
