use super::*;

fn noise(spread: f64, false_negative: f64) -> GeneralNoiseModel {
    GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(spread)
                .add_recovery_channel(LossSite::BeforeSingleQubit, false_negative, 0.0)
                .build()
                .unwrap(),
        )
        .build()
}

fn rescued_group(unrelated: bool) -> (TickCircuit, GeneralNoiseModel) {
    let mut c = TickCircuit::new();
    c.tick().idle(5, &[0]);
    c.tick().idle(7, &[1]);
    c.tick().idle(9, &[2]);
    if unrelated {
        c.tick().idle(7, &[3]);
    }
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    probe(&mut c, if unrelated { &[2, 3] } else { &[2] });
    (c, noise(0.6, 0.7))
}

#[test]
fn jr_empty_intermediate_group_is_rescued() {
    let (c, noise) = rescued_group(false);
    let catalog = physical(&c, &noise, 0.195);
    // Solo A retains .5*.4=.2; its .3 spread subtree prunes.
    // Solo B retains .7*.3=.21; its .49 FN subtree prunes.
    // D retains .9*.4=.36 and .9*.6=.54.
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let shot = builder.build(&flags(&[0, 1, 2]), limits()).unwrap();
    // AB prunes .15 and .14; its only completed .21 path reaches p2,
    // so the locally empty group must merge with D before reporting an error.
    // A+B+D retains .5*.7=.35, then multiplies the later priors .7*.9.
    assert_joint_alternatives(&shot, &[0, 1, 2], &[0.2205], 1.0 / (0.8 * 0.79 * 0.1));
    // Only the final walk's .15*.7*.9=.0945 is added to catalog .3+.49.
    close(shot.pruned_mass_upper_bound, 0.3 + 0.49 + 0.0945);
}

#[test]
fn jr_unchanged_component_reuses_cover_search() {
    let (c, noise) = rescued_group(true);
    let catalog = physical(&c, &noise, 0.195);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    crate::loss_dem::shot::COVER_VISITS.with(|n| n.set(0));
    let shot = builder.build(&flags(&[0, 1, 2, 3]), limits()).unwrap();
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 1]
    );
    assert_eq!(
        shot.assignments[1][0].branches,
        vec![BranchId { root: 3, branch: 0 }]
    );
    close(shot.assignments[1][0].weight, 0.7 / 0.3);
    close(shot.pruned_mass_upper_bound, 0.8845);
    // Three original components, then the joined A+B+D component. The unchanged
    // q3 component's cover is reused, not searched a second time.
    crate::loss_dem::shot::COVER_VISITS.with(|n| assert_eq!(n.get(), 4));
}

#[test]
fn jr_catalog_interleaved_group_order_is_preserved() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1, 2, 3]);
    probe(&mut c, &[0, 1, 2, 3]);
    c.tick().cz(&[(0, 3)]);
    c.tick().cz(&[(1, 2)]);
    let catalog = physical(&c, &noise(0.0, 0.3), 0.0);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1, 2, 3]);
    let expected = vec![
        vec![vec![
            BranchId { root: 1, branch: 0 },
            BranchId { root: 2, branch: 0 },
        ]],
        vec![vec![
            BranchId { root: 0, branch: 0 },
            BranchId { root: 3, branch: 0 },
        ]],
    ];
    // The base traversal closes {1,2} before {0,3}; catalog order is not min-ID order.
    assert_eq!(builder.assignments(&f, limits()).unwrap(), expected);
    let shot = builder.build(&f, limits()).unwrap();
    assert_eq!(
        shot.assignments
            .iter()
            .map(|g| g.iter().map(|a| a.branches.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        expected
    );
    assert!(!shot.approximations.contains(&Approximation::PrunedDynamics));
    assert!(matches!(
        builder.assignments(&f, ShotLimits { max_joint_walks: 0, ..limits() }),
        Err(AssignmentError::JointWalkLimit { probes, .. }) if probes == flags(&[1, 2])
    ));
    assert!(matches!(
        builder.assignments(&f, ShotLimits { max_search_nodes: 0, ..limits() }),
        Err(AssignmentError::SearchNodeLimit { probes, .. }) if probes == flags(&[1, 2])
    ));
}

#[test]
fn jr_pruned_dynamics_mass_bounds_omitted_interaction() {
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    c.tick().idle(4, &[2]);
    probe(&mut c, &[0, 1, 2]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(1, 2)]);
    let catalog = physical(&c, &noise(0.5, 0.3), 0.065);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 2]
    );
    close(shot.assignments[0][0].weight, 0.028 / (0.6 * 0.93));
    close(shot.assignments[0][0].pi, 1.0);
    for alternative in &shot.assignments[1] {
        close(alternative.weight, 0.2 / 0.6);
        close(alternative.pi, 0.5);
    }
    // AB's .12 FN splits into .06/.06 and both prune, before later B prior .1:
    // joint bound .012, plus catalog B's .03. A merged walk would retain B-FN
    // at prior .4*.3*.1*.4=.0048 (30% posterior of total .016).
    close(shot.pruned_mass_upper_bound, 0.012 + 0.03);
    assert!(shot.pruned_mass_upper_bound >= 0.0048);
    assert!(shot.approximations.contains(&Approximation::PrunedDynamics));
}

#[test]
fn jr_outside_shot_flags_do_not_refine_groups() {
    let mut c = TickCircuit::new();
    c.tick().idle(4, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().idle(9, &[2]);
    c.tick().cx(&[(1, 2)]);
    probe(&mut c, &[2]);
    c.tick().cx(&[(2, 4)]);
    probe(&mut c, &[2]); // p3 is absent from the requested shot.
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.1)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(1.0)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
                .add_recovery_channel(LossSite::BeforeTwoQubit, 0.9, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.035);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![1, 1]
    );
    // AB's FN continuation .12*.9*.9=.0972 always flags p3; its recovered
    // children .012/.0108 prune. Its extra p2 cannot connect groups for this F.
    // D alone can recover at the last pair, .9*.9*.1=.081, leaving p3 clear.
    close(shot.assignments[0][0].weight, 0.028 / (0.6 * 0.93));
    close(shot.assignments[1][0].weight, 0.081 / 0.19);
    // Both pruned children fit the full shot: .012 has {p0,p1}, while
    // .4*.3*.9*.1=.0108 already has {p0,p1,p2}. The latter could have
    // connected AB to D. Multiply both by B's later prior .1, then add
    // the catalog's .03 B-FN subtree.
    close(shot.pruned_mass_upper_bound, 0.03 + 0.0012 + 0.00108);
}

#[test]
fn jr_joint_only_pruning_marks_dynamics() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(4, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().x(&[1]);
    let catalog = physical(&c, &noise(0.0, 0.3), 0.06);
    // Solo A=.1 and B's .4*.7=.28 / .4*.3=.12 both survive the cutoff.
    assert!(catalog.report.dropped_mass_by_flags.is_empty());
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // AB starts at .1: recovery .07 survives; FN .03 prunes. The later
    // B prior .4 gives retained prior .028 and omitted prior .012.
    assert_joint_alternatives(&shot, &[0, 1], &[0.028], 1.0 / (0.9 * 0.6));
    close(shot.pruned_mass_upper_bound, 0.012);
    assert!(shot.approximations.contains(&Approximation::PrunedDynamics));
}

#[test]
fn jr_joint_underflow_can_hide_cross_group_flags() {
    let (c, _) = rescued_group(false);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(1e-201)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.6)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.7, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let cutoff = 1.95e-201;
    let catalog = physical(&c, &noise, cutoff);
    assert!(catalog.underflows.is_empty());
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots[..2].iter().collect::<Vec<_>>(),
            cutoff,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // Scale the rescue fixture's priors and cutoff by 1e-200. AB still
    // retains only its cross-group path before later priors: .21e-200.
    // Multiplication by B's .7e-200 vanishes, after flags {p0,p1,p2}.
    assert_eq!(walk.paths.len(), 1);
    assert_eq!(walk.paths[0].weight, 0.0);
    assert_eq!(walk.underflows.len(), 1);
    assert_eq!(walk.underflows[0].flags, flags(&[0, 1, 2]));
    assert!(matches!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .assignments(&flags(&[0, 1, 2]), limits()),
        Err(AssignmentError::Replay { probes, message })
            if probes == flags(&[0, 1])
                && message.contains("no positive alternatives in joint replay")
                && message.contains("underflow")
    ));
}

#[test]
fn jr_catalog_underflow_hints_require_recorded_pruning() {
    for event in [false, true] {
        for cutoff in [0.0, 1e-201] {
            let mut c = TickCircuit::new();
            c.tick()
                .try_add_gate(Gate::idle(0.01, vec![2.into()]))
                .unwrap();
            let mut loss = QubitLoss::builder()
                .with_idle_rate(1e-200)
                .with_default_recovery(false);
            if event {
                c.tick().cx(&[(0, 1)]);
                probe(&mut c, &[0, 1]);
                loss = loss.add_events_channel(
                    LossSite::BeforeTwoQubit,
                    1e-200,
                    &BTreeMap::from([
                        ("LI".into(), 0.5),
                        ("IL".into(), 0.5),
                        ("LL".into(), 1e-200),
                    ]),
                );
            } else {
                c.tick().idle(1, &[0]);
                c.tick().x(&[0]);
                probe(&mut c, &[0]);
                loss = loss.add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0);
            }
            let catalog = physical(&c, &model(loss.build().unwrap()), cutoff);
            let f = if event { flags(&[0, 1]) } else { flags(&[0]) };
            let error = ShotDemBuilder::new(&catalog)
                .unwrap()
                .assignments(&f, limits())
                .unwrap_err();
            assert!(matches!(error, AssignmentError::Replay { .. }));
            let message = error.to_string();
            assert!(message.contains("no catalog explanation for a requested probe"));
            // The unflagged 1e-202 q2 root prunes only at the positive cutoff.
            assert_eq!(message.contains("lower min_branch_weight"), cutoff > 0.0);
        }
    }
}
