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
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .assignments(&flags(&[0]), limits())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no catalog explanation for a requested probe")
    );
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
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .assignments(&flags(&[0, 1]), limits())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no catalog explanation for a requested probe")
    );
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
    let error = builder.assignments(&flags(&[0, 1]), limits()).unwrap_err();
    assert!(matches!(
        error,
        AssignmentError::NoAssignment {
            pruning_possible: true,
            ..
        }
    ));
    assert!(error.to_string().contains("lower min_branch_weight"));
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

#[test]
fn jr_catalog_underflow_can_bridge_components() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]); // p0
    c.tick().x(&[0]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0, 1]); // p1,p2
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(1.0)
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
    let requested = flags(&[0, 1, 2]);
    // Retained root 0 explains p0 and recovers before the CX. The CX draw's
    // LI/IL roots explain p1 or p2 individually but cannot coexist, and their
    // own event suppresses spread. Thus {p0} and {p1,p2} are distinct surviving
    // components, and the latter has no cover.
    // The vanished FN tail has weight 1e-400 and accumulated p0. It would
    // suppress the CX event draw, then spread q0's loss to q1 with probability
    // one, flagging p1,p2 too. It is a physical explanation for the full shot.
    let loss = &catalog.underflows[&catalog.roots[0].key][0];
    assert_eq!(loss.flags, flags(&[0]));
    assert!(loss.relevant(&requested));
    assert!(!loss.relevant(&flags(&[1, 2])));
    assert_eq!(loss.possible_probes(&catalog.replay.program), requested);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    assert!(matches!(
        builder.assignments(&requested, limits()),
        Err(AssignmentError::Replay { probes, message })
            if probes == flags(&[1, 2]) && message.contains("underflow")
    ));
}

#[test]
fn jr_joint_recovered_underflow_has_empty_cone() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().x(&[0]);
    c.tick()
        .try_add_gate(Gate::idle(1e307, vec![pecos_core::QubitId(1)]))
        .unwrap();
    c.tick().cx(&[(1, 2)]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(1e-308)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 1.0 - f64::EPSILON, 0.0)
                .add_recovery_channel(LossSite::BeforeTwoQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let cutoff = 7.5e-309;
    let catalog = physical(&c, &noise, cutoff);
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            cutoff,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // At X0, recovery has weight 1e-308*2^-52, which rounds to zero.
    // No flag has fired, q0 recovered, and the q1 seed has not fired yet:
    // the current cone is empty. The pending q1 seed has its own solo catalog
    // evidence. An empty-cone root that remained lost could block a pending
    // seed, but that only removes flags; it cannot add a shot flag.
    // The FN path survives at about 1e-308. At CX12, its two q1 recovery
    // children weigh about 5e-309, both below cutoff. Solo roots survive at
    // about 1e-308 and .1*.5=.05; the noiseless CZ puts them in one group.
    assert!(walk.paths.is_empty());
    assert_eq!(walk.underflows.len(), 1);
    let loss = &walk.underflows[0];
    assert!(loss.flags.is_empty());
    assert!(loss.possible_probes(program).is_empty());
    assert!(loss.relevant(&flags(&[0, 1])));
    assert!(!loss.can_explain(program, &flags(&[0, 1]), &flags(&[0, 1])));
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| n.set(0));
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0, 1]), limits()),
        Err(AssignmentError::NoAssignment { probes, .. }) if probes == flags(&[0, 1])
    ));
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| assert!(n.get() > 0));
}

#[test]
fn jr_joint_no_alternative_checks_catalog_bridge() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[2]);
    probe(&mut c, &[2]); // p0 belongs to a separate surviving component.
    c.tick().x(&[2]);
    c.tick().cx(&[(2, 0)]);
    c.tick().idle(2, &[0]);
    c.tick().idle(4, &[1]);
    probe(&mut c, &[0, 1]); // p1,p2
    c.tick().cz(&[(0, 1)]);
    c.tick().cx(&[(0, 3)]);
    c.tick().cx(&[(1, 4)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(1.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, f64::from_bits(1), 0.0)
                .add_recovery_channel(LossSite::BeforeTwoQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.06);
    let program = &catalog.replay.program;
    // q0/q1 have a compatible cover and surviving solo weights .1 and .2.
    // Jointly, two recovery factors .5 shrink the initial .2 to .05, pruning
    // every path. That joint walk has no underflow of its own.
    let walk = program
        .walk(
            &program.roots[1..].iter().collect::<Vec<_>>(),
            0.06,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    assert!(walk.paths.is_empty());
    assert!(walk.underflows.is_empty());
    // The vanished q2 FN tail already has p0 and can spread to p1 before
    // q0's idle. Catalog range loss could thus have connected the components.
    let loss = &catalog.underflows[&catalog.roots[0].key][0];
    assert_eq!(loss.flags, flags(&[0]));
    assert!(loss.can_explain(program, &flags(&[0, 1, 2]), &flags(&[1, 2])));
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| n.set(0));
    assert!(matches!(
        builder.assignments(&flags(&[0, 1, 2]), limits()),
        Err(AssignmentError::Replay { probes, message })
            if probes == flags(&[1, 2]) && message.contains("underflow")
                && message.contains("no catalog explanation")
                && message.contains("no positive joint path")
                && message.contains("lower min_branch_weight")
    ));
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| assert!(n.get() > 0));
    // Without p0 in the shot, that catalog tail is irrelevant.
    assert!(matches!(
        builder.assignments(&flags(&[1, 2]), limits()),
        Err(AssignmentError::NoAssignment { probes, .. }) if probes == flags(&[1, 2])
    ));
}

#[test]
fn jr_joint_underflow_cone_omits_pending_seeds() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().cx(&[(0, 2)]);
    c.tick()
        .try_add_gate(Gate::idle(1e307, vec![pecos_core::QubitId(1)]))
        .unwrap();
    c.tick().x(&[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(1e-308)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .with_lost_partner_pauli_model(&BTreeMap::from([
                    ("I".into(), 1.0),
                    ("X".into(), f64::from_bits(1)),
                ]))
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let cutoff = 7.5e-309;
    let catalog = physical(&c, &noise, cutoff);
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            cutoff,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // The partner-X child underflows before q1's seed fires. Its current loss
    // can reach p0, while the pending q1 seed could supply p1. The surviving
    // partner-I child's two X1 recovery children both prune at about 5e-309.
    assert!(walk.paths.is_empty());
    assert_eq!(walk.underflows.len(), 1);
    let loss = &walk.underflows[0];
    assert!(loss.flags.is_empty());
    assert_eq!(loss.possible_probes(program), flags(&[0]));
    assert!(loss.can_explain(program, &flags(&[0, 1]), &flags(&[0, 1])));
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0, 1]), limits()),
        Err(AssignmentError::Replay { probes, message })
            if probes == flags(&[0, 1]) && message.contains("underflow")
                && message.contains("no positive alternatives in joint replay")
                && !message.contains("no catalog explanation")
                && message.contains("lower min_branch_weight")
    ));
}

pub(super) fn insertion_overlap_fixture(nested: bool) -> (TickCircuit, GeneralNoiseModel) {
    // As in coupling.rs, posteriors condition on retained catalog explanations;
    // pruned_mass_upper_bound accounts for omitted physical explanations.
    let mut c = TickCircuit::new();
    c.tick().idle(if nested { 8 } else { 4 }, &[0]);
    c.tick().idle(1, &[1]);
    c.tick().idle(4, &[2]);
    if nested {
        c.tick().idle(4, &[4]);
    }
    probe(&mut c, if nested { &[0, 1, 2, 4] } else { &[0, 1, 2] });
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(2, 1)]);
    c.tick().x(&[1]);
    if nested {
        c.tick().x(&[1]);
        c.tick().cx(&[(4, 1)]);
    }
    let r = c.tick().mz(&[3]);
    c.detector(&r).unwrap();
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.9)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    (c, noise)
}

#[test]
fn jr_joint_insertions_couple_pruned_solo_groups() {
    let (c, noise) = insertion_overlap_fixture(false);
    let catalog = physical(&c, &noise, 0.035);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1, 2]);
    // Solo B's FN .1*.3=.03 prunes; AB's .4*.3=.12 survives.
    // Its spread/recovery inserts at the same actions as D's retained path,
    // so AB and D must become one dynamics group, with roots A,B,D in order.
    let shot = builder.build(&f, limits()).unwrap();
    // B recovers at X1 (.7), then D spreads (.9) and X2 chooses .7/.3:
    // .4*.7*.9*.7=.1764 and .4*.7*.9*.3=.0756. If B remains lost at X1,
    // both operands are lost at CX21: no spread factor, giving .4*.3*.7=.084
    // and .4*.3*.3=.036. The common later priors and draw odds cancel in pi.
    assert_joint_alternatives(
        &shot,
        &[0, 1, 2],
        &[0.1764, 0.0756, 0.084, 0.036],
        0.1 * 0.4 / (0.6 * 0.93 * 0.6),
    );
    assert_eq!(shot.hidden_root_mass, 0.0);
    assert_eq!(shot.preempted_mass, 0.0);
    // Catalog: B's .03 FN tail. Final A+B+D walk: B recovers (.7), D does
    // not spread (.1), giving .4*.7*.1*.1*.4=.00112. Intermediate AB
    // pruning is discarded, not accumulated into the final shot diagnostic.
    close(shot.pruned_mass_upper_bound, 0.03 + 0.00112);
    // AB and then A+B+D are distinct required walks even with both cached.
    assert!(matches!(
        builder.build(
            &f,
            ShotLimits {
                max_joint_walks: 1,
                ..limits()
            }
        ),
        Err(ShotBuildError::Assignment(
            AssignmentError::JointWalkLimit { max: 1, .. }
        ))
    ));
    assert!(
        builder
            .build(
                &f,
                ShotLimits {
                    max_joint_walks: 2,
                    ..limits()
                }
            )
            .is_ok()
    );
}

#[test]
fn jr_joint_insertions_couple_to_fixed_point() {
    let (c, noise) = insertion_overlap_fixture(true);
    let catalog = physical(&c, &noise, 0.035);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1, 2, 3]);
    // Initial AB and D cannot remain lost on q1 past both late X recoveries:
    // AB: .8*.3*.9*.3*.3=.01944; D: .4*.9*.3*.3=.0324, both pruned.
    // Once A+B+D is walked, B can recover at the first X and be lost again by D:
    // .8*.7*.9*.3*.3=.04536. Spreading at CX41 leaves .040824, retained.
    // It now inserts at CX41 alongside E. Thus AB -> A+B+D -> A+B+D+E needs two
    // overlap refinements and three distinct walks, not just one overlap pass.
    let shot = builder.build(&f, limits()).unwrap();
    // Before CX41 the surviving q1-healthy paths weigh .0504, .10584,
    // .168, .3528 and .056. Their .9 spread children survive; only .3528's
    // .1 child (.03528) also survives. The q1-lost path .04536 needs no spread
    // because E is already lost. Total .740376; D's solo flag mass is .3676.
    assert_joint_alternatives(
        &shot,
        &[0, 1, 2, 3],
        &[
            0.04536, 0.095_256, 0.1512, 0.31752, 0.0504, 0.03528, 0.04536,
        ],
        0.1 * 0.4 * 0.4 / (0.2 * 0.93 * 0.6324 * 0.6),
    );
    // Catalog B-FN .03 and D's two-FN tail .4*.9*.3*.3=.0324 prune.
    // The final walk prunes .0216 at the third X, then no-spread children
    // .0056+.0168+.010584+.00504 at CX41. Later priors multiply their sum
    // .059624 by .1*.4*.4=.016, giving joint omitted mass .000953984.
    close(shot.pruned_mass_upper_bound, 0.03 + 0.0324 + 0.000_953_984);
    assert!(matches!(
        builder.build(&f, ShotLimits { max_joint_walks: 2, ..limits() }),
        Err(ShotBuildError::Assignment(AssignmentError::JointWalkLimit { probes, max: 2 }))
            if probes == f
    ));
    assert!(
        builder
            .build(
                &f,
                ShotLimits {
                    max_joint_walks: 3,
                    ..limits()
                }
            )
            .is_ok()
    );
}
