mod coupling;
mod diagnostics;
mod merging;
mod range;
mod refinement;
mod review;

use super::*;
use crate::loss_dem::branch_replay::ReplayOptions;

fn physical(c: &TickCircuit, noise: &GeneralNoiseModel, cutoff: f64) -> LossCatalog {
    LossCatalog::build_with_options(
        c,
        noise,
        cutoff,
        12,
        10000,
        ReplayOptions {
            convention_coins: false,
            ..ReplayOptions::default()
        },
    )
    .unwrap()
}

fn assert_joint_alternatives(shot: &ShotDem, roots: &[usize], weights: &[f64], scale: f64) {
    assert_eq!(shot.assignments.len(), 1);
    let mut actual: Vec<_> = shot.assignments[0].iter().collect();
    actual.sort_by(|a, b| a.weight.total_cmp(&b.weight));
    let mut expected = weights.to_vec();
    expected.sort_by(f64::total_cmp);
    let total: f64 = expected.iter().sum();
    assert_eq!(actual.len(), expected.len());
    let branches: Vec<_> = roots
        .iter()
        .map(|&root| BranchId { root, branch: 0 })
        .collect();
    for (alternative, weight) in actual.into_iter().zip(expected) {
        assert_eq!(alternative.branches, branches);
        close(alternative.weight, weight * scale);
        close(alternative.pi, weight / total);
    }
}

// Assert only the requested flag condition, with >=10,000 selected engine
// shots. The Bonferroni interval covers every outcome cell. Effects are relative
// to the deterministic loss-free record, as in the existing engine oracle.
fn selected_counts(
    c: &TickCircuit,
    noise: GeneralNoiseModel,
    f: &BTreeSet<ProbeId>,
    width: usize,
) -> Vec<u64> {
    let mut baseline = TickRunner::new(c, GeneralNoiseModel::default(), 814_211).unwrap();
    let reference = baseline
        .shot()
        .unwrap()
        .detectors
        .iter()
        .enumerate()
        .fold(0, |value, (i, &bit)| value | usize::from(bit) << i);
    let mut runner = TickRunner::new(c, noise, 814_211).unwrap();
    let mut counts = vec![0u64; 1 << width];
    let mut selected = 0;
    let mut attempts = 0;
    while selected < 10_000 {
        attempts += 1;
        assert!(attempts < 2_000_000, "condition too rare: {f:?}");
        let sample = runner.shot().unwrap();
        let observed: BTreeSet<_> = sample
            .flags
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(ProbeId(i)))
            .collect();
        if &observed != f {
            continue;
        }
        let value = sample
            .detectors
            .iter()
            .enumerate()
            .fold(0, |value, (i, &bit)| value | usize::from(bit) << i);
        counts[value ^ reference] += 1;
        selected += 1;
    }
    eprintln!("joint oracle flags={f:?}: {selected}/{attempts} selected, counts={counts:?}");
    counts
}

fn conditional(c: &TickCircuit, noise: GeneralNoiseModel, f: &BTreeSet<ProbeId>, shot: &ShotDem) {
    let width = shot.detector_bias.len();
    let counts = selected_counts(c, noise, f, width);
    let truth = exact(&shot.assignments, width);
    for (&count, &p) in counts.iter().zip(&truth) {
        let interval = pecos_num::stats::jeffreys_interval(
            count,
            10_000,
            0.001 / f64::from(u32::try_from(counts.len()).unwrap()),
        )
        .unwrap();
        assert!(
            p >= interval.lo - 1e-12 && p <= interval.hi + 1e-12,
            "flags={f:?}, p={p}, count={count}/10000, {interval:?}"
        );
    }
    assert!(tv(&emitted(shot, width), &truth) <= bound(&shot.assignments) + 1e-12);
}

#[test]
fn jr_r3_shared_spread() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3]);
    probe(&mut c, &[0, 1, 2, 3]);
    c.tick().x(&[2]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(2, 3)]);
    let r = c.tick().mz(&[3]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.3)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.75)
            .build()
            .unwrap(),
    );
    let f = flags(&[0, 1]);
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&f, limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    // Both seed qubits are lost before CX01. Exactly one draw at CX12
    // decides whether q2 is reset; either subsequent CX23 outcome leaves r=0.
    for (p, expected) in exact(&shot.assignments, 1).into_iter().zip([0.25, 0.75]) {
        close(p, expected);
    }
    conditional(&c, noise.clone(), &f, &shot);
    let catalog = build(&c, &noise);
    assert!(
        ShotDemBuilder::new(&catalog)
            .unwrap()
            .build(&f, limits())
            .is_ok()
    );
}

#[test]
fn jr_r4_overlapping_cover() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.3)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = build(&c, &noise);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2, 3]), limits())
        .unwrap();
    // Solo flags {0,2,3} and {1,2,3} overlap; each has its private early probe.
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    close(shot.assignments[0][0].weight, 0.09 / 0.7 / 0.7);
    conditional(&c, noise, &flags(&[0, 1, 2, 3]), &shot);
}

fn effects(swaps: bool) -> (TickCircuit, GeneralNoiseModel) {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3]);
    c.tick().h(&[0]);
    c.tick().cx(&[(0, 1)]);
    if swaps {
        c.tick().idle(7, &[0]);
        c.tick().idle(3, &[1]);
    } else {
        c.tick().idle(7, &[0, 1]);
        probe(&mut c, &[0, 1]);
    }
    c.tick().cx(&[(0, 2)]);
    c.tick().cx(&[(1, 3)]);
    if swaps {
        c.tick().idle(3, &[0]);
        c.tick().idle(7, &[1]);
        probe(&mut c, &[0, 1]);
    }
    let r = c.tick().mz(&[2, 3]);
    c.detector(&r).unwrap();
    (
        c,
        model(
            QubitLoss::builder()
                .with_idle_rate(0.03)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .build()
                .unwrap(),
        ),
    )
}

#[test]
fn jr_r2_effect_merge() {
    merged_effects(false);
}
#[test]
fn jr_r5_effect_merge() {
    merged_effects(true);
}
fn merged_effects(swaps: bool) {
    let (c, noise) = effects(swaps);
    let catalog = physical(&c, &noise, 0.0);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1]);
    // The public search remains dynamics-factored; the built DEM coarsens it.
    assert_eq!(builder.assignments(&f, limits()).unwrap().len(), 2);
    let shot = builder.build(&f, limits()).unwrap();
    assert_eq!(shot.assignments.len(), 1);
    let group = &shot.assignments[0];
    let observed = selected_counts(&c, noise.clone(), &f, 1);
    if swaps {
        assert_eq!(group.len(), 4);
        // Root order A0, A1, B0, B1; row-major product keeps each own ID.
        for (a, roots) in group.iter().zip([[0, 1], [0, 3], [2, 1], [2, 3]]) {
            assert_eq!(a.branches, roots.map(|root| BranchId { root, branch: 0 }));
            assert_eq!(a.normal_form.constant, bits(0));
            assert_eq!(
                a.normal_form.span.rank(),
                usize::from(roots == [0, 3] || roots == [2, 1])
            );
        }
        let high = 0.21 / 0.79;
        let low = 0.09 / 0.91;
        let p_a = high / (high + low);
        let p_b = 1.0 - p_a;
        for (a, pi) in group
            .iter()
            .zip([p_a * p_b, p_a * p_a, p_b * p_b, p_b * p_a])
        {
            close(a.weight, pi);
            close(a.pi, pi);
        }
        // Mixed early/late pairs randomise D0; same-side pairs fix it to zero.
        let dem_p = (p_a * p_a + p_b * p_b) / 2.0;
        assert!((exact(&shot.assignments, 1)[1] - dem_p).abs() < 1e-9);
        close(emitted(&shot, 1)[1], dem_p);
        // The engine suppresses late draws following early losses; the catalog
        // keeps its selected-draw odds. This is the existing BlockedDrawOdds gap.
        merging::four_sigma(
            &observed,
            0.5 * (0.21 * 0.1911 + 0.0711 * 0.09) / (0.2811 * 0.2811),
        );
        assert!(
            shot.approximations
                .contains(&Approximation::BlockedDrawOdds)
        );
    } else {
        assert_eq!(group.len(), 1);
        assert_eq!(group[0].normal_form.constant, bits(0));
        assert_eq!(group[0].normal_form.span.rank(), 0);
        assert_eq!(exact(&shot.assignments, 1), vec![1.0, 0.0]);
        assert_eq!(emitted(&shot, 1), vec![1.0, 0.0]);
        assert_eq!(observed, vec![10_000, 0]);
    }
    let mut runner = TickRunner::new(&c, noise, 814_211).unwrap();
    let report = LossDecoder::run(
        &catalog,
        &mut runner,
        &DecoderSpec::BpOsd(pecos_decoders::spec::BpOsdConfig::default()),
        1000,
        limits(),
    )
    .unwrap();
    assert!(report.loss_aware.errored_shots.is_empty());
}

#[test]
fn jr_a5_hidden_roots() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2]);
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0]);
    c.tick().x(&[1]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[1]);
    let r = c.tick().mz(&[2]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.1)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_eq!(
        shot.assignments[0][0].branches,
        vec![BranchId { root: 0, branch: 0 }]
    );
    assert!(shot.approximations.contains(&Approximation::HiddenRoots));
    // q's solo branch raises only p1. It has weight=f_d=0.1 and is
    // unblocked by a before its draw: omitted relative odds = 0.1/0.9=1/9.
    close(shot.hidden_root_mass, 1.0 / 9.0);
}

#[test]
fn jr_a2_mixer_bias() {
    let groups = vec![
        vec![alt(2, 0.6, 0, &[1]), alt(2, 0.4, 0, &[])],
        vec![alt(2, 1.0, 3, &[2])],
    ];
    let shot = mix_shot_dem(&groups, &blank(2), 12).unwrap();
    let probabilities = emitted(&shot, 2);
    // H reduces to e1; G is uniform in e1 with mass .6, zero otherwise.
    // P(D0=1)=.6/2+.4=.7. A joint representative on the other coset gives .3.
    close(probabilities[1] + probabilities[3], 0.7);
}

#[test]
fn jr_cross_group_mass() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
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
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2, 3]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 2);
    for group in &shot.assignments {
        assert_eq!(group.len(), 2);
        let one = group.iter().find(|a| a.branches.len() == 1).unwrap();
        let two = group.iter().find(|a| a.branches.len() == 2).unwrap();
        // Persistent root: .2*.3/.8=.075. Recovered, then lost again:
        // .2*.7*.2/(.8*.8)=.04375. pi_ref=.075/.11875=12/19.
        close(one.weight, 0.075);
        close(two.weight, 0.04375);
        close(one.pi, 12.0 / 19.0);
    }
    assert!(
        shot.approximations
            .contains(&Approximation::CrossGroupEffects)
    );
    close(shot.cross_group_unverified_mass, 49.0 / 361.0);
    let reference: Vec<_> = shot
        .assignments
        .iter()
        .map(|g| g.iter().map(|a| a.pi).fold(0.0_f64, f64::max))
        .collect();
    close(
        shot.cross_group_unverified_mass,
        1.0 - reference[0] * reference[1]
            - (1.0 - reference[0]) * reference[1]
            - (1.0 - reference[1]) * reference[0],
    );
}

#[test]
fn jr_merge_identical_paths() {
    let catalog = ambiguous_groups(2);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2, 3]), limits())
        .unwrap();
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![2, 2]
    );
    assert!(
        shot.approximations
            .contains(&Approximation::CrossGroupEffects)
    );
    // Reference paths retain masses 12/19 even though each class has mass one.
    close(shot.cross_group_unverified_mass, 49.0 / 361.0);
}

#[test]
fn jr_joint_prep_losses_do_not_cancel_a_surviving_record_flip() {
    let mut circuit = TickCircuit::new();
    circuit.tick().pz(&[0, 1, 2]);
    probe(&mut circuit, &[0, 1, 2]);
    circuit.tick().x(&[0]);
    circuit.tick().cx(&[(0, 1)]);
    circuit.tick().cx(&[(1, 2)]);
    let record = circuit.tick().mz(&[2]);
    circuit.detector(&record).unwrap();
    let noise = GeneralNoiseModel::builder()
        .with_loss(
            QubitLoss::builder()
                .with_prep(0.3)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .with_lost_partner_pauli_model(&BTreeMap::from([("I".into(), 1.0)]))
                .build()
                .unwrap(),
        )
        .build();
    // Use the public catalog path with the default decoder convention. Only
    // q2 is measured and it survives, so no lost-readout coin is involved.
    let catalog = LossCatalog::build(&circuit, &noise, 0.0, 12, 1000).unwrap();
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&BTreeSet::from([ProbeId(0), ProbeId(1)]), limits())
        .unwrap();
    // Loss-free: X0; CX01; CX12 makes r0 = 1. With q0 and q1 lost,
    // both CX gates are dropped and surviving q2 stays |0>. Thus the record
    // differs from the loss-free reference with probability exactly one.
    // Independent single-root forms each have c = 1, S = {0}; XORing those
    // constants incorrectly cancels the physical effect of the joint losses.
    assert_eq!(emitted(&shot, 1), vec![0.0, 1.0]);
    assert_eq!(exact(&shot.assignments, 1), vec![0.0, 1.0]);
    conditional(&circuit, noise, &flags(&[0, 1]), &shot);
}

#[test]
fn jr_preempted_owner() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0]);
    c.tick().x(&[1]);
    c.tick().x(&[1]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.5)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // q1's root flags only if both recoveries fail: f1=.2*.3^2=.018.
    // In the two-root walk, either recovery succeeds with probability .91;
    // subsequent spread (.5) gives q1's final flag to q0's root, not q1's.
    // This omits .2*.2*.91*.5 / ((1-.2)*(1-.018)) relative mass.
    close(shot.preempted_mass, 0.0182 / (0.8 * 0.982));
    assert!(shot.approximations.contains(&Approximation::PreemptedLoss));
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 2);
}

#[test]
fn jr_two_recovery_sites_engine() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().x(&[1]);
    c.tick().cx(&[(0, 1)]);
    c.tick().x(&[1]);
    let r = c.tick().mz(&[1]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.3)
            .with_default_recovery(false)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // q1 is lost at both recovery sites: q0 re-spreads after the first.
    // Last-site success (.7) leaves a fair mixed reset; FN (.3) reads zero.
    close(exact(&shot.assignments, 1)[1], 0.35);
    conditional(&c, noise, &flags(&[0, 1]), &shot);
}

#[test]
fn jr_mutual_spread_engine() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3]);
    probe(&mut c, &[0, 1, 2, 3]);
    c.tick().x(&[2]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(2, 3)]);
    let r = c.tick().mz(&[3]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.3)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // CX01 sees both operands lost; subsequent default-probability spreads
    // reset q2 and q3. The lossless record is 1 and the lost record is 0.
    assert_eq!(exact(&shot.assignments, 1), vec![0.0, 1.0]);
    conditional(&c, noise, &flags(&[0, 1]), &shot);
}

#[test]
fn jr_already_lost_target_has_no_draw_or_insert() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    c.tick().cx(&[(0, 1)]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.75)
            .with_lost_partner_pauli_model(&BTreeMap::from([("X".into(), 0.3), ("I".into(), 0.7)]))
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let program = &catalog.replay.program;
    let crate::loss_dem::trajectory::WalkResult {
        paths,
        dropped,
        explored_paths: explored,
        ..
    } = program
        .walk(
            &program.roots.iter().collect::<Vec<_>>(),
            0.0,
            100,
            ReplayOptions::default(),
        )
        .unwrap();
    assert_eq!(explored, 1);
    assert!(dropped.is_empty());
    assert_eq!(paths.len(), 1);
    close(paths[0].weight, 0.04);
    // Only the two source resets, with no CX insertion, Pauli or spread draw.
    assert_eq!(paths[0].inserts.len(), 2);
    assert!(
        paths[0]
            .inserts
            .keys()
            .all(|&action| program.roots.iter().any(|seed| seed.action == action))
    );
    assert_eq!(paths[0].intervals.len(), 2);
}

#[test]
fn jr_blocked_il_xl_seeds() {
    for label in ["IL", "XL"] {
        let mut c = TickCircuit::new();
        c.tick().idle(1, &[0]);
        probe(&mut c, &[0]);
        c.tick().cx(&[(0, 1)]);
        probe(&mut c, &[1]);
        let noise = model(
            QubitLoss::builder()
                .with_idle_rate(0.2)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .add_events_channel(
                    LossSite::BeforeTwoQubit,
                    0.2,
                    &BTreeMap::from([(label.into(), 1.0)]),
                )
                .build()
                .unwrap(),
        );
        let catalog = physical(&c, &noise, 0.0);
        let program = &catalog.replay.program;
        let crate::loss_dem::trajectory::WalkResult { paths, dropped, .. } = program
            .walk(
                &program.roots.iter().collect::<Vec<_>>(),
                0.0,
                100,
                ReplayOptions::default(),
            )
            .unwrap();
        // q0 is the I/X leg, but its absence blocks the entire two-qubit draw.
        assert!(paths.is_empty(), "{label}");
        assert!(dropped.is_empty());
    }
}

#[test]
fn jr_cutoff_and_prior_order() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3]);
    probe(&mut c, &[0, 1, 2, 3]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(1, 2)]);
    c.tick().cx(&[(2, 3)]);
    let noise = model(
        QubitLoss::builder()
            .with_prep(0.3)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.75)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.1);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let shot = builder.build(&flags(&[0, 1]), limits()).unwrap();
    // Each solo root 0/1 prunes .075+.05625+.0421875=.1734375.
    // Joint CX01 has no draw. Later pruning is (.075+.05625)*.3=.039375,
    // with the later seed's prior multiplied only after the absolute cutoff.
    close(shot.pruned_mass_upper_bound, 2.0 * 0.173_437_5 + 0.039_375);
    close(
        builder
            .build(&flags(&[0, 1]), limits())
            .unwrap()
            .pruned_mass_upper_bound,
        shot.pruned_mass_upper_bound,
    );
}

#[test]
fn jr_joint_walk_limits_and_cache_order() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().x(&[0, 1]);
    c.tick().cx(&[(0, 1)]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let f = flags(&[0, 1]);
    for _ in 0..2 {
        assert!(matches!(
            builder.build(
                &f,
                ShotLimits {
                    max_joint_walks: 0,
                    ..limits()
                }
            ),
            Err(ShotBuildError::Assignment(
                AssignmentError::JointWalkLimit { max: 0, .. }
            ))
        ));
        assert!(
            builder
                .build(
                    &f,
                    ShotLimits {
                        max_joint_walks: 1,
                        ..limits()
                    }
                )
                .is_ok()
        );
    }
    // One recovery per solo root means two explored paths. Jointly, the two
    // independent recoveries have four outcomes and exceed the stored cap 2.
    let catalog = LossCatalog::build(&c, &noise, 0.0, 12, 2).unwrap();
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&f, limits())
        .unwrap_err();
    assert!(matches!(
        error,
        ShotBuildError::Assignment(AssignmentError::JointWalkBranchLimit { max: 2, .. })
    ));
    assert!(
        error
            .to_string()
            .contains("increase max_branches or min_branch_weight")
    );
}

#[test]
fn jr_lossless_background_marker() {
    let catalog = ambiguous_groups(1);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    assert!(
        builder
            .build(&flags(&[0]), limits())
            .unwrap()
            .approximations
            .contains(&Approximation::LosslessBackground)
    );
    assert!(
        !builder
            .build(&BTreeSet::new(), limits())
            .unwrap()
            .approximations
            .contains(&Approximation::LosslessBackground)
    );
    assert!(
        !catalog
            .loss_blind_dem(12)
            .unwrap()
            .approximations
            .contains(&Approximation::LosslessBackground)
    );
}

#[test]
fn jr_same_root_paths_are_exclusive() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    c.tick().cx(&[(0, 1)]);
    c.tick().x(&[0]);
    probe(&mut c, &[0, 1]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.5)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.5, 0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // The sole root has four equally weighted (.05) paths with flags {},
    // {p0}, {p1}, {p0,p1}. The two disjoint paths cannot be selected together.
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_eq!(shot.assignments[0][0].branches.len(), 1);
    close(shot.assignments[0][0].weight, 0.05 / 0.85);
}

#[test]
fn jr_single_root_paths_count_before_merge() {
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0]);
    probe(&mut c, &[0]);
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
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    // Both recovery resolutions keep the earlier flag and have zero-dimensional
    // forms and the same removal. They merge for mixing but still consume two
    // assignment slots, and no joint walk slots.
    let shot = builder
        .build(
            &flags(&[0]),
            ShotLimits {
                max_joint_walks: 0,
                max_assignments: 2,
                ..limits()
            },
        )
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 2);
    // The walk completes the FN path first, then the pending recovered path.
    // They share a root and affine form, but own distinct catalog branch IDs.
    let expected = vec![
        vec![BranchId { root: 0, branch: 0 }],
        vec![BranchId { root: 0, branch: 1 }],
    ];
    assert_eq!(
        shot.assignments[0]
            .iter()
            .map(|a| a.branches.clone())
            .collect::<Vec<_>>(),
        expected
    );
    assert_eq!(
        builder.assignments(&flags(&[0]), limits()).unwrap(),
        vec![expected]
    );
    for (index, alternative) in shot.assignments[0].iter().enumerate() {
        let id = alternative.branches[0];
        let branch = &catalog.roots[id.root].branches[id.branch];
        close(alternative.weight, branch.weight / 0.8);
        assert_eq!(
            alternative.normal_form.constant,
            branch.normal_form.constant
        );
        assert_eq!(alternative.normal_form.span, branch.normal_form.span);
        assert_eq!(alternative.removals, branch.false_alarm_removals);
        assert_eq!(
            branch.lost_over_time.last().unwrap().lost.contains(&0),
            index == 0
        );
    }
    close(shot.assignments[0][0].weight, 0.1 / 0.8);
    let error = builder
        .build(
            &flags(&[0]),
            ShotLimits {
                max_assignments: 1,
                ..limits()
            },
        )
        .unwrap_err();
    assert!(matches!(
        error,
        ShotBuildError::Assignment(AssignmentError::TooManyAssignments {
            max: 1, ref group_sizes, ..
        }) if group_sizes.is_empty()
    ));
    let message = error.to_string();
    assert!(message.contains("at least max + 1"));
    assert!(message.contains("increase ShotLimits::max_assignments"));
    assert!(!message.contains("effect-merged"));
}

#[test]
fn jr_merge_preserves_probability_domain() {
    let mut c = TickCircuit::new();
    for _ in 0..20 {
        c.tick().idle(1, &[0]);
    }
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.1)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Twenty equal odds .1/.9 give twenty posteriors 1/20 and one merged
    // class of probability one. Summing rounded quotients yields 1+one ulp;
    // normalize the summed class weights, as for the pre-merge paths.
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0].len(), 20);
    assert_eq!(emitted(&shot, 0), vec![1.0]);
}
