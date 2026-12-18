// These posteriors are conditional on retained catalog explanations. Each
// fixture prunes a solo branch: they do not claim the complete physical
// conditional distribution. pruned_mass_upper_bound bounds the omitted mass.
use super::*;

#[test]
fn jr_joint_history_couples_seed_and_fn_without_insertions() {
    let (_, noise) = super::range::insertion_overlap_fixture(false);
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().idle(4, &[1]);
    c.tick().x(&[1]);
    probe(&mut c, &[1]);
    let catalog = physical(&c, &noise, 0.035);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    // Three clauses fire here: blocking D's seed, shared lost actions (idle/X2),
    // and the AB FN path reaching p2. jr_joint_blocks_after_hook_connected_set
    // isolates seed blocking without the other clauses.
    // B must recover at X1 so D's seed is not blocked, then D must remain
    // lost at X2 to flag p2. Prior .4*.7*.1*.4*.3=.00336. Catalog flag
    // masses are .4, .07 and .12; the sole alternative has posterior one.
    assert_joint_alternatives(&shot, &[0, 1, 2], &[0.00336], 1.0 / (0.6 * 0.93 * 0.88));
    // B's solo FN .1*.3=.03 prunes; the final joint walk prunes no mass.
    close(shot.pruned_mass_upper_bound, 0.03);
}

#[test]
fn jr_joint_blocks_after_hook_connected_set() {
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(1, 3)]);
    probe(&mut c, &[2, 3]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
                .add_events_channel(
                    LossSite::AfterTwoQubit,
                    0.4,
                    &BTreeMap::from([("IL".into(), 1.0)]),
                )
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.035);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1, 2, 3]);
    // AB's FN path loses the I partner at each AfterHook seed. Neither event
    // root is lost at its preceding CX or touches q1 later, so lost-action
    // overlap alone cannot connect them. Both join AB in the same pass.
    // Only B recovered at X1 survives: .4*.7*.1*.4*.4=.00448, pi=1.
    let shot = builder
        .build(
            &f,
            ShotLimits {
                max_joint_walks: 2,
                ..limits()
            },
        )
        .unwrap();
    assert_joint_alternatives(
        &shot,
        &[0, 1, 2, 3],
        &[0.00448],
        1.0 / (0.6 * 0.93 * 0.6 * 0.6),
    );
    // B's solo FN .1*.3=.03 prunes; the final joint walk prunes no mass.
    close(shot.pruned_mass_upper_bound, 0.03);
    // Discarded AB plus final A+B+D+E consume two walks, even on cache hits.
    let error = builder
        .build(
            &f,
            ShotLimits {
                max_joint_walks: 1,
                ..limits()
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        ShotBuildError::Assignment(AssignmentError::JointWalkLimit { max: 1, .. })
    ));
    assert!(
        error
            .to_string()
            .contains("increase ShotLimits::max_joint_walks")
    );
}

#[test]
fn jr_joint_flags_connect_skipped_paths() {
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().idle(1, &[2]);
    c.tick().cx(&[(1, 2)]);
    probe(&mut c, &[2]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(1.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.035);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    // The solo .03 B-FN path prunes. Joint AB's .12 FN path spreads to p2,
    // so its flags, not its exact-group alternatives, require joining D.
    // In A+B+D, B FN/recovery have priors .4*.3*.1*.1 and .4*.7*.1*.1.
    // The omitted AB explanation without D has physical prior
    // .4*.1*.3*(1-.1)=.0108; the .03 catalog-pruned bound covers it.
    assert_joint_alternatives(
        &shot,
        &[0, 1, 2],
        &[0.0012, 0.0028],
        1.0 / (0.6 * 0.93 * 0.9),
    );
    // B's solo FN .1*.3=.03 prunes; the final joint walk prunes no mass.
    close(shot.pruned_mass_upper_bound, 0.03);
}

#[test]
fn jr_refined_group_pruning_hint() {
    let (_, noise) = super::range::insertion_overlap_fixture(false);
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().idle(9, &[1]);
    c.tick().x(&[1]);
    c.tick().x(&[1]);
    probe(&mut c, &[1, 3]);
    let catalog = physical(&c, &noise, 0.035);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1, 2]);
    // Solo D's two-FN weight .9*.3*.3=.081 survives. In A+B+D, B must
    // recover first: .4*.7*.3*.3=.0252 prunes before the later priors.
    let error = builder.assignments(&f, limits()).unwrap_err();
    assert!(matches!(
        error,
        AssignmentError::NoAssignment {
            pruning_possible: true,
            ..
        }
    ));
    assert!(error.to_string().contains("lower min_branch_weight"));
    assert!(matches!(
        builder.assignments(
            &f,
            ShotLimits {
                max_joint_walks: 1,
                ..limits()
            }
        ),
        Err(AssignmentError::JointWalkLimit { max: 1, .. })
    ));
    // q3 has no possible loss. A positive cutoff alone is not evidence that
    // pruning removed its explanation: recorded keys contain other probes.
    let error = builder.assignments(&flags(&[3]), limits()).unwrap_err();
    assert!(!error.to_string().contains("min_branch_weight"));
    assert!(matches!(
        error,
        AssignmentError::NoAssignment {
            pruning_possible: false,
            ..
        }
    ));
    // A zero cutoff must not suggest lowering it either.
    let catalog = physical(&c, &noise, 0.0);
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .assignments(&flags(&[3]), limits())
        .unwrap_err();
    assert!(matches!(
        error,
        AssignmentError::NoAssignment {
            pruning_possible: false,
            ..
        }
    ));
    assert!(!error.to_string().contains("min_branch_weight"));
}

fn cover_error_precedence(no_cover: bool) {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    if no_cover {
        c.tick().cx(&[(2, 3)]);
        probe(&mut c, &[2, 3]);
    } else {
        for _ in 0..3 {
            c.tick().idle(1, &[2]);
        }
        probe(&mut c, &[2]);
    }
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_events_channel(
                    LossSite::BeforeTwoQubit,
                    0.2,
                    &BTreeMap::from([("LI".into(), 0.5), ("IL".into(), 0.5)]),
                )
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.0);
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| n.set(0));
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .assignments(
            &if no_cover {
                flags(&[0, 1, 2, 3])
            } else {
                flags(&[0, 1, 2])
            },
            ShotLimits {
                max_joint_walks: 0,
                max_search_nodes: if no_cover { 100 } else { 6 },
                ..limits()
            },
        )
        .unwrap_err();
    if no_cover {
        // LI and IL belong to one draw, so cannot cover both late probes.
        assert!(matches!(
            error,
            AssignmentError::NoAssignment { probes, .. } if probes == flags(&[2, 3])
        ));
    } else {
        // AB's cover needs six entries; three late singleton covers need ten.
        assert!(matches!(
            error,
            AssignmentError::SearchNodeLimit {
                probes,
                visited: 7,
                max: 6,
            } if probes == flags(&[2])
        ));
    }
    crate::loss_dem::trajectory::ACTION_VISITS.with(|n| assert_eq!(n.get(), 0));
}

#[test]
fn jr_cover_errors_precede_refinement_walks() {
    cover_error_precedence(true);
}

#[test]
fn jr_search_limit_precedes_refinement_walks() {
    cover_error_precedence(false);
}

#[test]
fn jr_joint_lost_actions_without_insertions() {
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    c.tick().idle(4, &[2]);
    probe(&mut c, &[0, 1, 2]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(1, 2)]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.035);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    // AB's .12 FN path and D are lost at CX12 but insert no gates there.
    // All seeds and probes preceded the interaction: neither blocking nor new
    // flags can connect them. Recovery/FN priors .4*(.7/.3)*.1*.4 give pi .7/.3.
    assert_joint_alternatives(
        &shot,
        &[0, 1, 2],
        &[0.0112, 0.0048],
        1.0 / (0.6 * 0.93 * 0.6),
    );
    // B's solo FN .1*.3=.03 prunes; the final joint walk prunes no mass.
    close(shot.pruned_mass_upper_bound, 0.03);
    assert!(shot.approximations.contains(&Approximation::PrunedDynamics));
}
