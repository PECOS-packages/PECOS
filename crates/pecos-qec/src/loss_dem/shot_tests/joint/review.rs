use super::*;
use crate::loss_dem::trajectory::Path;

#[test]
fn jr_equal_spans_nonadditive_constant() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2]);
    c.tick().x(&[0]);
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 2)]);
    c.tick().cx(&[(2, 1)]);
    let r = c.tick().mz(&[1]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Baseline r=1. Either loss alone, or both together, gives r=0:
    // c0=c1=c_joint=1, so c_joint XOR c0 XOR c1=1. All spans are zero.
    for root in &catalog.roots {
        assert_eq!(root.branches.len(), 1);
        assert_eq!(root.branches[0].normal_form.constant, bits(1));
        assert_eq!(root.branches[0].normal_form.span.rank(), 0);
    }
    let union = Path::union(catalog.paths.values());
    let inputs = &catalog.replay;
    let joint = inputs
        .context
        .normal_form(&inputs.program, &union, inputs.options)
        .unwrap();
    assert_eq!(joint.span.rank(), 0);
    assert_eq!(joint.constant, bits(1));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_eq!(shot.assignments[0][0].normal_form.constant, bits(1));
    assert_eq!(shot.assignments[0][0].normal_form.span.rank(), 0);
    assert_eq!(exact(&shot.assignments, 1), vec![0.0, 1.0]);
    assert_eq!(emitted(&shot, 1), vec![0.0, 1.0]);
    assert_eq!(shot.detector_bias, vec![1]);
    assert_eq!(
        selected_counts(&c, noise, &flags(&[0, 1]), 1),
        vec![0, 10_000]
    );
}

#[test]
fn jr_later_fired_seed_owns_its_event() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2]);
    c.tick().idle(1, &[2]);
    probe(&mut c, &[2]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0]);
    c.tick().cx(&[(0, 2)]);
    c.tick().x(&[1]);
    let r = c.tick().mz(&[1]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.3)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.75)
            .add_events_channel(
                LossSite::BeforeTwoQubit,
                0.3,
                &BTreeMap::from([("LI".into(), 1.0)]),
            )
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let f = flags(&[0, 1]);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&f, limits())
        .unwrap();
    // The later LI seed already chose the present I leg. It suppresses partner
    // spreading at CX01. q1 survives X1 and reads 1, as in the lossless circuit.
    assert_eq!(exact(&shot.assignments, 1), vec![1.0, 0.0]);
    conditional(&c, noise, &f, &shot);
}

#[test]
fn jr_reference_class_member_star_swap() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2]);
    c.tick().x(&[0]);
    c.tick().idle(1, &[0]);
    c.tick().cx(&[(0, 2)]);
    c.tick().idle(2, &[0]);
    c.tick().idle(1, &[1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(2, 1)]);
    c.tick().cx(&[(1, 2)]);
    let r = c.tick().mz(&[2]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.1)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Baseline CX02 copies 1, then CX21/CX12 erase it from q2. Either q0
    // loss alone still leaves q2=0, so both belong to the same zero-span class.
    // Late odds .2/.8=1/4 > early .1/.9=1/9: late is the representative.
    // q1 loss alone leaves q2=1. Late+q1 agrees (1); early+q1 gives 0.
    for root in &catalog.roots[..2] {
        assert_eq!(root.branches[0].normal_form.constant, bits(0));
        assert_eq!(root.branches[0].normal_form.span.rank(), 0);
    }
    let inputs = &catalog.replay;
    for (root, expected) in [(1, 1), (0, 0)] {
        let union = Path::union([
            &catalog.paths[&BranchId { root, branch: 0 }],
            &catalog.paths[&BranchId { root: 2, branch: 0 }],
        ]);
        let form = inputs
            .context
            .normal_form(&inputs.program, &union, inputs.options)
            .unwrap();
        assert_eq!(form.span.rank(), 0);
        assert_eq!(form.constant, bits(expected));
    }
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 2);
    for (a, (constant, pi)) in shot.assignments[0]
        .iter()
        .zip([(0, 4.0 / 13.0), (1, 9.0 / 13.0)])
    {
        assert_eq!(a.normal_form.constant, bits(constant));
        assert_eq!(a.normal_form.span.rank(), 0);
        close(a.pi, pi);
    }
    // DEM: (1/4)/(1/9+1/4)=9/13. Engine: late .9*.2 versus early .1,
    // giving .18/.28=9/14 after conditioning on q1's independent loss.
    close(exact(&shot.assignments, 1)[1], 9.0 / 13.0);
    close(emitted(&shot, 1)[1], 9.0 / 13.0);
    assert!(
        shot.approximations
            .contains(&Approximation::BlockedDrawOdds)
    );
    merging::four_sigma(&selected_counts(&c, noise, &flags(&[0, 1]), 1), 9.0 / 14.0);
}

#[test]
fn jr_reference_path_mass_with_merged_members() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1]);
    c.tick().idle(1, &[0, 1]);
    c.tick().idle(1, &[0, 1]);
    c.tick().x(&[0, 1]);
    for r in c.tick().mz(&[0, 1]) {
        c.detector(&[r]).unwrap();
    }
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 2);
    // Three roots, odds .2/.8=1/4 each. Two early roots flip the record;
    // the post-readout root does not. The merged reference has mass 2/3,
    // but its first/heaviest representative path has mass 1/3.
    for group in &shot.assignments {
        assert_eq!(group.len(), 3);
        for a in group {
            close(a.pi, 1.0 / 3.0);
        }
        assert_eq!(
            group
                .iter()
                .filter(|a| !a.normal_form.constant.is_empty())
                .count(),
            2
        );
    }
    assert!(
        shot.approximations
            .contains(&Approximation::CrossGroupEffects)
    );
    close(shot.cross_group_unverified_mass, 4.0 / 9.0); // (1-1/3)^2, not (1-2/3)^2.
}

#[test]
fn jr_hidden_roots_exclude_same_draw() {
    let mut c = TickCircuit::new();
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_default_recovery(false)
            .add_events_channel(
                LossSite::BeforeTwoQubit,
                0.2,
                &BTreeMap::from([("LI".into(), 0.5), ("LX".into(), 0.5)]),
            )
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 2);
    // Each label has weight .1, but both belong to the same .2 draw: neither
    // is a hidden extra root. The mutant counts .1/.8 twice, incorrectly .25.
    assert_eq!(shot.hidden_root_mass.to_bits(), 0.0_f64.to_bits());
    assert!(!shot.approximations.contains(&Approximation::HiddenRoots));
}

#[test]
fn jr_hidden_roots_exclude_blocked_draw() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 2);
    // Earlier loss blocks the later draw, excluding both from the hidden set
    // relative to the other cover. The mutant sums .2/.8 twice, incorrectly .5.
    assert_eq!(shot.hidden_root_mass.to_bits(), 0.0_f64.to_bits());
    assert!(!shot.approximations.contains(&Approximation::HiddenRoots));
}

#[test]
fn jr_nonfinite_assignment_total_is_actionable() {
    let mut c = TickCircuit::new();
    let qs: Vec<_> = (0..20).collect();
    c.tick().idle(1, &qs);
    probe(&mut c, &qs);
    for q in 0..19 {
        c.tick().cx(&[(q, q + 1)]);
    }
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1.0 - f64::EPSILON)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Every draw has 1-f_d=2^-52. Twenty selected draws multiply corrections
    // to 2^1040, beyond f64 range, even though the path prior is near one.
    assert!(
        matches!(ShotDemBuilder::new(&catalog).unwrap().build(&flags(&qs), limits()),
        Err(ShotBuildError::Assignment(AssignmentError::Replay { probes, message }))
        if probes == flags(&qs) && message.contains("weight total inf") && message.contains("correct the catalog branch weights"))
    );
}

#[test]
fn jr_trajectory_underflow_keeps_survivors() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    c.tick().x(&[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 1e-200, 0.0)
            .build()
            .unwrap(),
    );
    // FN mass 1e-400 vanishes, but the recovered leaf keeps weight 1e-200.
    let catalog = physical(&c, &noise, 0.0);
    assert!(
        catalog
            .report
            .underflowed_roots
            .contains(&catalog.roots[0].key)
    );
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 1);
    close(shot.assignments[0][0].pi, 1.0);
}

#[test]
fn jr_pruned_joint_mass_uses_shot_flags() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    probe(&mut c, &[2]);
    c.tick().x(&[2]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.5)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.1, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.02);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    // Joint pruned FN mass .2*.5*.1*.2=.002 already contains p2.
    // Solo pruned masses: root0 .005; root1 twice .005. All contain p2.
    // A shot without p2 excludes all of these lower-bound flag keys. Reusing
    // the cached walk for all three flags includes .015+.002=.017 instead.
    let without = builder.build(&flags(&[0, 1]), limits()).unwrap();
    assert_eq!(without.pruned_mass_upper_bound.to_bits(), 0.0_f64.to_bits());
    close(
        builder
            .build(&flags(&[0, 1, 2]), limits())
            .unwrap()
            .pruned_mass_upper_bound,
        0.017,
    );
}

#[test]
fn jr_catalog_debug_and_empty_mass_are_summaries() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    assert_eq!(catalog.roots[0].dropped_mass.to_bits(), 0.0_f64.to_bits());
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&BTreeSet::new(), limits())
        .unwrap();
    assert_eq!(shot.hidden_root_mass.to_bits(), 0.0_f64.to_bits());
    let summary = format!("{catalog:?}");
    assert!(summary.contains("paths: 1"), "{summary}");
    assert!(
        !summary.contains("LossMoment") && !summary.contains("inserts"),
        "{summary}"
    );
}

#[test]
fn jr_range_loss_in_catalog_tail_is_nonfatal() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
    for _ in 0..400 {
        c.tick().x(&[0]);
    }
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.01)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.1, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = LossCatalog::build(&c, &noise, 0.0, 12, 10000).unwrap();
    // Success leaves have weights .01*.9*.1^k. The final positive FN tail
    // is <=1e-323; losing that tail does not invalidate the 322 surviving leaves.
    assert_eq!(catalog.roots[0].branches.len(), 322);
    assert!(
        catalog
            .report
            .underflowed_roots
            .contains(&catalog.roots[0].key)
    );
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 322);
    close(shot.assignments[0].iter().map(|a| a.pi).sum(), 1.0);
    let mut decoder = BiasedDecoder::build(&shot, &DecoderSpec::AStarFull).unwrap();
    assert_eq!(decoder.decode_obs(&[]).unwrap(), shot.observable_bias);
}

#[test]
fn jr_range_loss_in_joint_cover_is_nonfatal() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.1)
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Each prep root alone spreads to the partner and explains both flags,
    // with equal odds .1/.9. The two idle roots' 1e-400 joint mass vanishes.
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 2);
    for (root, a) in shot.assignments[0].iter().enumerate() {
        assert_eq!(a.branches, vec![BranchId { root, branch: 0 }]);
        close(a.pi, 0.5);
    }
    let mut decoder = BiasedDecoder::build(&shot, &DecoderSpec::AStarFull).unwrap();
    assert_eq!(decoder.decode_obs(&[]).unwrap(), shot.observable_bias);
}

#[test]
fn jr_hidden_roots_use_each_alternative() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[1]);
    c.tick().cx(&[(1, 0)]);
    c.tick().x(&[1]);
    c.tick().idle(1, &[1]);
    c.tick().cx(&[(1, 0)]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 3);
    assert_eq!(
        shot.assignments[0]
            .iter()
            .map(|a| a.branches.clone())
            .collect::<Vec<_>>(),
        vec![
            vec![BranchId { root: 0, branch: 0 }],
            vec![BranchId { root: 0, branch: 1 }],
            vec![BranchId { root: 1, branch: 0 }]
        ]
    );
    // Root 0's FN leaf (.2*.5=.1) blocks root 1; its recovered leaf (.1)
    // allows root 1 (.2). The union of hidden branches is root 1 and root 0's
    // recovered leaf, each counted once: .2/.8 + .1/.8 = .375.
    close(shot.hidden_root_mass, 0.375);
    assert!(shot.approximations.contains(&Approximation::HiddenRoots));
}

#[test]
fn jr_pruned_mass_underflow_is_only_diagnostic() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let program = &catalog.replay.program;
    let walk = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            1e-199,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    // The first seed is pruned at 1e-200; multiplying its diagnostic by the
    // later seed gives 1e-400. No completed alternative was lost to range.
    assert!(walk.paths.is_empty());
    assert_eq!(
        walk.dropped.values().copied().collect::<Vec<_>>(),
        vec![0.0]
    );
    assert!(walk.underflows.is_empty());
}

#[test]
fn jr_event_seed_underflow_is_nonfatal() {
    for label in ["XX", "LI"] {
        let mut c = TickCircuit::new();
        c.tick().cx(&[(0, 1)]);
        probe(&mut c, &[0, 1]);
        let noise = model(
            QubitLoss::builder()
                .with_default_recovery(false)
                .add_events_channel(
                    LossSite::BeforeTwoQubit,
                    1e-200,
                    &BTreeMap::from([("IX".into(), 1.0), (label.into(), 1e-200)]),
                )
                .build()
                .unwrap(),
        );
        let catalog = physical(&c, &noise, 0.0);
        assert!(catalog.roots.is_empty());
        // XX has no loss root at all. LI has a positive seed prior 1e-400
        // lost to range; the report records it without failing the build.
        assert_eq!(
            catalog.report.underflowed_roots.len(),
            usize::from(label == "LI")
        );
    }
}

#[test]
fn jr_pruned_joint_mass_includes_cross_group_flags() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cz(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    c.tick().idle(1, &[2]);
    probe(&mut c, &[2]);
    c.tick().x(&[2]);
    let noise = GeneralNoiseModel::builder()
        .with_noiseless_gate(GateType::CZ)
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.2)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.5)
                .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
                .build()
                .unwrap(),
        )
        .build();
    let catalog = physical(&c, &noise, 0.06);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 2);
    // CZ couples roots 0 and 1 without spread. Both q2-spreading leaves of
    // root 1 prune after p2 at .2*.5*.5=.05 each. The retained branches cannot
    // couple the early group {p0,p1} to the later q2 root's group {p2}.
    // Both catalog and joint pruning can hide a connecting edge. Catalog
    // mass .05+.05=.1 and joint mass (.05+.05)*.2=.02 both fit the full
    // shot, even though the joint leaves' p2 is outside their original group.
    close(catalog.report.dropped_mass, 0.1);
    close(shot.pruned_mass_upper_bound, 0.12);
}
