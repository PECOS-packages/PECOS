use super::*;
use crate::loss_dem::shot::{MERGE_ROUNDS, UNION_MISSES};

pub(super) fn four_sigma(counts: &[u64], p: f64) {
    assert_eq!(counts.iter().sum::<u64>(), 10_000);
    let observed = f64::from(u32::try_from(counts[1]).unwrap()) / 10_000.0;
    assert!(
        (observed - p).abs() < 4.0 * (p * (1.0 - p) / 10_000.0).sqrt(),
        "{observed} versus {p}"
    );
}

fn combined_noise() -> GeneralNoiseModel {
    model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.0)
            .build()
            .unwrap(),
    )
}

fn idle(c: &mut TickCircuit, duration: f64, q: usize) {
    c.tick()
        .try_add_gate(Gate::idle(duration, vec![q.into()]))
        .unwrap();
}

fn pair(c: &mut TickCircuit, q: usize, swaps: bool) {
    c.tick().pz(&[q, q + 1, q + 2, q + 3]);
    c.tick().h(&[q]);
    c.tick().cx(&[(q, q + 1)]);
    if swaps {
        // At rate .2, durations 1.05 and .45 reproduce .21 and .09.
        idle(c, 1.05, q);
        idle(c, 0.45, q + 1);
    } else {
        c.tick().idle(1, &[q, q + 1]);
        probe(c, &[q, q + 1]);
    }
    c.tick().cx(&[(q, q + 2)]);
    c.tick().cx(&[(q + 1, q + 3)]);
    if swaps {
        idle(c, 0.45, q);
        idle(c, 1.05, q + 1);
        probe(c, &[q, q + 1]);
    }
    let r = c.tick().mz(&[q + 2, q + 3]);
    c.detector(&r).unwrap();
}

fn triple(c: &mut TickCircuit, q: usize) {
    c.tick().pz(&(q..q + 6).collect::<Vec<_>>());
    c.tick().h(&[q, q + 1]);
    c.tick().cx(&[(q, q + 2)]);
    c.tick().cx(&[(q + 1, q + 2)]);
    c.tick().idle(1, &[q, q + 1, q + 2]);
    probe(c, &[q, q + 1, q + 2]);
    c.tick().cx(&[(q, q + 3)]);
    c.tick().cx(&[(q + 1, q + 4)]);
    c.tick().cx(&[(q + 2, q + 5)]);
    let r = c.tick().mz(&[q + 3, q + 4, q + 5]);
    c.detector(&r).unwrap();
}

fn ambiguous(c: &mut TickCircuit, start: usize, n: usize) {
    let qs: Vec<_> = (start..start + n).collect();
    c.tick().idle(1, &qs);
    probe(c, &qs);
    c.tick().x(&qs);
    c.tick().idle(1, &qs);
    probe(c, &qs);
    for r in c.tick().mz(&qs) {
        c.detector(&[r]).unwrap();
    }
}

fn all_flags(catalog: &LossCatalog) -> BTreeSet<ProbeId> {
    (0..catalog.outputs.probes.len()).map(ProbeId).collect()
}

fn assert_ambiguous(groups: &[Vec<ShotAlternative>]) {
    assert_eq!(groups.len(), 12);
    for group in groups {
        assert_eq!(group.len(), 2);
        // Persistent FN odds .2*.3/.8=.075; recover then lose again:
        // .2*.7*.2/(.8*.8)=.04375. Their sum is .11875.
        close(
            group.iter().find(|a| a.branches.len() == 1).unwrap().pi,
            0.075 / 0.11875,
        );
        close(
            group.iter().find(|a| a.branches.len() == 2).unwrap().pi,
            0.04375 / 0.11875,
        );
    }
}

#[test]
fn jr_local_pair_merges() {
    for swaps in [false, true] {
        let mut c = TickCircuit::new();
        pair(&mut c, 0, swaps);
        ambiguous(&mut c, 4, 12);
        let catalog = build(&c, &combined_noise());
        let shot = ShotDemBuilder::new(&catalog)
            .unwrap()
            .build(&all_flags(&catalog), limits())
            .unwrap();
        assert_eq!(shot.assignments.len(), 13);
        assert_eq!(shot.assignments[0].len(), if swaps { 4 } else { 1 });
        assert_ambiguous(&shot.assignments[1..]);
    }
}

#[test]
fn jr_three_body_merge() {
    let mut c = TickCircuit::new();
    triple(&mut c, 0);
    let noise = combined_noise();
    let catalog = build(&c, &noise);
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    // Lossless parity a XOR b XOR (a XOR b)=0. With any one or two missing
    // copies a nonzero linear form in a,b remains; all three missing fix it to 0.
    for subset in [[0, 1], [0, 2], [1, 2]] {
        let shot = builder.build(&flags(&subset), limits()).unwrap();
        assert_eq!(shot.assignments.len(), 2);
        assert_eq!(exact(&shot.assignments, 1), vec![0.5, 0.5]);
    }
    let shot = builder.build(&flags(&[0, 1, 2]), limits()).unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_eq!(shot.assignments[0][0].normal_form.constant, bits(0));
    assert_eq!(shot.assignments[0][0].normal_form.span.rank(), 0);
    assert_eq!(exact(&shot.assignments, 1), vec![1.0, 0.0]);
    assert_eq!(emitted(&shot, 1), vec![1.0, 0.0]);
    assert_eq!(
        selected_counts(&c, noise, &flags(&[0, 1, 2]), 1),
        vec![10_000, 0]
    );
}

#[test]
fn jr_local_three_body_merge() {
    let mut c = TickCircuit::new();
    triple(&mut c, 0);
    ambiguous(&mut c, 6, 12);
    let catalog = build(&c, &combined_noise());
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&all_flags(&catalog), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 13);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_ambiguous(&shot.assignments[1..]);
}

#[test]
fn jr_effect_merge_rechecks() {
    let mut c = TickCircuit::new();
    triple(&mut c, 0);
    pair(&mut c, 6, false);
    let catalog = build(&c, &combined_noise());
    MERGE_ROUNDS.with(|n| n.set(0));
    UNION_MISSES.with(|n| n.set(0));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&all_flags(&catalog), limits())
        .unwrap();
    // Ascending deletion retains the later failing pair first, then the triple.
    // Both all-lost copy parities are zero. Stopping after one pass leaves D0 random.
    assert_eq!(exact(&shot.assignments, 2), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(emitted(&shot, 2), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(shot.assignments.len(), 2);
    MERGE_ROUNDS.with(|n| assert_eq!(n.get(), 2));
}

#[test]
fn jr_two_three_body_merges() {
    let mut c = TickCircuit::new();
    triple(&mut c, 0);
    triple(&mut c, 6);
    let catalog = build(&c, &combined_noise());
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&all_flags(&catalog), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 2);
    assert_eq!(exact(&shot.assignments, 2), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(emitted(&shot, 2), vec![1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn jr_effect_product_cap_before_replay() {
    let (c, noise) = effects(true);
    let catalog = physical(&c, &noise, 0.0);
    MERGE_ROUNDS.with(|n| n.set(0));
    UNION_MISSES.with(|n| n.set(0));
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(
            &flags(&[0, 1]),
            ShotLimits {
                max_assignments: 3,
                ..limits()
            },
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("effect-merged product"));
    assert!(message.contains("member group sizes [2, 2]"));
    assert!(message.contains("product size 4;"));
    assert!(message.contains("ShotLimits::max_assignments = 3"));
    assert!(matches!(
        error,
        ShotBuildError::Assignment(AssignmentError::TooManyAssignments {
            probes, max: 3, ..
        }) if probes == flags(&[0, 1])
    ));
    UNION_MISSES.with(|n| assert_eq!(n.get(), 3));
    // One failing star reaches one merge attempt; its 2x2 product exceeds cap 3.
    MERGE_ROUNDS.with(|n| assert_eq!(n.get(), 1));
}

#[test]
fn jr_effect_product_cap_names_subset() {
    let mut c = TickCircuit::new();
    pair(&mut c, 0, true);
    ambiguous(&mut c, 4, 1);
    let catalog = build(&c, &combined_noise());
    assert_eq!(catalog.outputs.probes.len(), 4);
    let error = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(
            &all_flags(&catalog),
            ShotLimits {
                max_assignments: 3,
                ..limits()
            },
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("effect-merged product"));
    assert!(message.contains("member group sizes [2, 2]"));
    assert!(message.contains("product size 4;"));
    assert!(message.contains("ShotLimits::max_assignments = 3"));
    assert!(matches!(
        error,
        ShotBuildError::Assignment(AssignmentError::TooManyAssignments {
            probes, max: 3, ..
        }) if probes == flags(&[0, 1])
    ));
}

#[test]
fn jr_effect_product_tiny_prior() {
    let (c, _) = effects(false);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1e-200)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // Each raw solo weight is about 7e-200, but each posterior is one.
    // Scaling before the product retains the deterministic decoder input.
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments[0][0].weight, 1.0);
    assert_eq!(emitted(&shot, 1), vec![1.0, 0.0]);
}

#[test]
fn jr_cross_group_member_gap() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1]);
    c.tick().idle(1, &[0, 1]);
    c.tick().idle(1, &[0, 1]);
    c.tick().x(&[0, 1]);
    for r in c.tick().mz(&[0, 1]) {
        c.detector(&[r]).unwrap();
    }
    c.tick().idle(1, &[0]);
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
    assert_eq!(
        shot.assignments.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![3, 2]
    );
    // All odds .2/.8=1/4. G has two pre-readout flips and one post-readout
    // no-flip, pi=1/3 each; H's two flips share one class, pi=1/2 each.
    assert!(
        shot.approximations
            .contains(&Approximation::CrossGroupEffects)
    );
    close(
        shot.cross_group_unverified_mass,
        (1.0 - 1.0 / 3.0) * (1.0 - 1.0 / 2.0),
    );
}

#[test]
fn jr_a1_changes_emitted_distribution() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0]);
    c.tick().idle(4, &[0]);
    c.tick().idle(4, &[0]);
    c.tick().x(&[0]);
    let r = c.tick().mz(&[0]);
    c.detector(&r).unwrap();
    c.tick().idle(5, &[0]);
    probe(&mut c, &[0]);
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.05)
            .with_default_recovery(false)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0]), limits())
        .unwrap();
    // Odds .2/.8,.2/.8,.25/.75 normalize to .3,.3,.4. Early losses flip
    // D0 and merge to the reference class .6. Without A1, two independent .3
    // flips around the late reference would emit .3 XOR .3=.42 instead of .6.
    for (a, pi) in shot.assignments[0].iter().zip([0.3, 0.3, 0.4]) {
        close(a.pi, pi);
    }
    close(exact(&shot.assignments, 1)[1], 0.6);
    close(emitted(&shot, 1)[1], 0.6);
}

#[test]
fn jr_effect_product_unions_removals() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3]);
    c.tick().h(&[0]);
    c.tick().cx(&[(0, 1)]);
    c.tick().idle(1, &[0, 1]);
    probe(&mut c, &[0, 1]);
    c.tick().cx(&[(0, 2)]);
    c.tick().cx(&[(1, 3)]);
    c.tick().x(&[0]);
    c.tick().x(&[1]);
    let r = c.tick().mz(&[2, 3]);
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(0.2)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .add_recovery_channel(LossSite::BeforeSingleQubit, 0.3, 0.2)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 4);
    // Each X has its own recovery/false-alarm tag. Both operands are lost on
    // entry, in all four recovery products, so both tags must be removed.
    for a in &shot.assignments[0] {
        let expected: BTreeSet<_> = a
            .branches
            .iter()
            .flat_map(|id| &catalog.roots[id.root].branches[id.branch].false_alarm_removals)
            .copied()
            .collect();
        assert_eq!(expected.len(), 2);
        assert_eq!(a.removals, expected);
    }
}

#[test]
fn jr_effect_product_large_prior() {
    let n = 20;
    let mut c = TickCircuit::new();
    c.tick().pz(&(0..2 * n).collect::<Vec<_>>());
    c.tick().h(&(0..n - 1).collect::<Vec<_>>());
    for q in 0..n - 1 {
        c.tick().cx(&[(q, n - 1)]);
    }
    c.tick().idle(1, &(0..n).collect::<Vec<_>>());
    probe(&mut c, &(0..n).collect::<Vec<_>>());
    for q in 0..n {
        c.tick().cx(&[(q, q + n)]);
    }
    let r = c.tick().mz(&(n..2 * n).collect::<Vec<_>>());
    c.detector(&r).unwrap();
    let noise = model(
        QubitLoss::builder()
            .with_idle_rate(1.0 - f64::EPSILON)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    );
    let catalog = physical(&c, &noise, 0.0);
    // All twenty missing copies fix the even parity to zero. Raw odds would
    // be about (2^52)^20, but the only alternative has posterior one. The
    // Cartesian product has size one, so it is below the assignment cap.
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&all_flags(&catalog), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    assert_eq!(shot.assignments[0][0].weight, 1.0);
    assert_eq!(emitted(&shot, 1), vec![1.0, 0.0]);
}

fn no_spread_noise(rate: f64) -> GeneralNoiseModel {
    model(
        QubitLoss::builder()
            .with_idle_rate(rate)
            .with_default_recovery(false)
            .with_lost_partner_loss_probability(0.0)
            .build()
            .unwrap(),
    )
}

#[test]
fn jr_nonadjacent_merge_reuses_union() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3, 4]);
    c.tick().h(&[0]);
    c.tick().cx(&[(0, 2)]);
    c.tick().idle(1, &[0, 1, 2]);
    probe(&mut c, &[0, 1, 2]);
    c.tick().cx(&[(0, 3)]);
    c.tick().cx(&[(2, 4)]);
    let r = c.tick().mz(&[3, 4]);
    c.detector(&r).unwrap();
    let catalog = physical(&c, &no_spread_noise(0.2), 0.0);
    UNION_MISSES.with(|n| n.set(0));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    assert_eq!(shot.assignments.len(), 2);
    assert_eq!(
        shot.assignments[0][0].branches,
        vec![
            BranchId { root: 0, branch: 0 },
            BranchId { root: 2, branch: 0 }
        ]
    );
    assert_eq!(
        shot.assignments[1][0].branches,
        vec![BranchId { root: 1, branch: 0 }]
    );
    // Replay ABC (fails), BC (passes), AC (fails). Merging AC reuses AC;
    // the next full star AC,B must reuse ABC rather than replay order A,C,B.
    UNION_MISSES.with(|n| assert_eq!(n.get(), 3));
    assert_eq!(emitted(&shot, 1), vec![1.0, 0.0]);
}

#[test]
fn jr_nested_effect_merge() {
    let mut c = TickCircuit::new();
    c.tick().pz(&[0, 1, 2, 3, 4, 5]);
    c.tick().h(&[0]);
    c.tick().cx(&[(0, 1)]);
    c.tick().cx(&[(0, 2)]);
    c.tick().idle(1, &[0, 1, 2]);
    probe(&mut c, &[0, 1, 2]);
    c.tick().cx(&[(0, 3)]);
    c.tick().cx(&[(1, 4)]);
    c.tick().cx(&[(2, 5)]);
    let r = c.tick().mz(&[3, 4, 5]);
    c.detector(&[r[0], r[1]]).unwrap();
    c.detector(&[r[1], r[2]]).unwrap();
    let noise = no_spread_noise(0.2);
    let catalog = physical(&c, &noise, 0.0);
    // The three sources carry one bit a. Missing copies contribute a*D0,
    // a*(D0+D1), a*D1. Pair {1,2} therefore has span <D0>, not rank two;
    // with loss 0 too, a*D0 cancels and the joint form is zero.
    for (root, vector) in catalog.roots.iter().zip([1, 3, 2]) {
        assert_eq!(root.branches[0].normal_form.span.basis(), &[bits(vector)]);
    }
    MERGE_ROUNDS.with(|n| n.set(0));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    MERGE_ROUNDS.with(|n| assert_eq!(n.get(), 2));
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 1);
    let a = &shot.assignments[0][0];
    assert_eq!(
        a.branches,
        (0..3)
            .map(|root| BranchId { root, branch: 0 })
            .collect::<Vec<_>>()
    );
    assert_eq!(a.normal_form.constant, bits(0));
    assert_eq!(a.normal_form.span.rank(), 0);
    assert_eq!(exact(&shot.assignments, 2), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(emitted(&shot, 2), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        selected_counts(&c, noise, &flags(&[0, 1, 2]), 2),
        vec![10_000, 0, 0, 0]
    );
}

#[test]
fn jr_merged_product_swap_requires_recheck() {
    let mut c = TickCircuit::new();
    c.tick().pz(&(0..7).collect::<Vec<_>>());
    c.tick().h(&[3, 4]); // independent bits a and b
    c.tick().cx(&[(4, 0)]);
    c.tick().cx(&[(3, 1)]);
    c.tick().cx(&[(3, 2)]);
    c.tick().idle(1, &[0, 1]);
    idle(&mut c, 1.5, 2); // early loss .3
    c.tick().cx(&[(0, 5)]);
    c.tick().cx(&[(1, 6)]);
    c.tick().cx(&[(2, 5)]); // a
    c.tick().cx(&[(3, 2)]);
    c.tick().cx(&[(4, 2)]); // q2 now carries b
    c.tick().cx(&[(2, 5)]); // b
    c.tick().idle(1, &[2]); // late loss .2
    c.tick().cx(&[(2, 5)]); // b again
    probe(&mut c, &[0, 1, 2]);
    // Cancel the lossless a+b and a parities using healthy source copies.
    c.tick().cx(&[(3, 5)]);
    c.tick().cx(&[(4, 5)]);
    c.tick().cx(&[(3, 6)]);
    for r in c.tick().mz(&[5, 6]) {
        c.detector(&[r]).unwrap();
    }
    let catalog = physical(&c, &no_spread_noise(0.2), 0.0);
    // Solo effects: q0=b*D0, q1=a*D1, early q2=a*D0, late q2=b*D0.
    // {1,2} fails and merges first. Its reference is a*(D0+D1), which is
    // additive with b*D0. Its late product is a*D1+b*D0; adding q0 cancels
    // b and reduces rank two to one. Only this product swap fails the recheck.
    // q2 odds .3/.7 and .2/.8 give p_early=12/19. The final reference is
    // uniform on both bits; the late path is uniform only on D1.
    MERGE_ROUNDS.with(|n| n.set(0));
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1, 2]), limits())
        .unwrap();
    MERGE_ROUNDS.with(|n| assert_eq!(n.get(), 2));
    assert_eq!(shot.assignments.len(), 1);
    assert_eq!(shot.assignments[0].len(), 2);
    for (a, (roots, rank, pi)) in shot.assignments[0]
        .iter()
        .zip([([0, 1, 2], 2, 12.0 / 19.0), ([0, 1, 3], 1, 7.0 / 19.0)])
    {
        assert_eq!(a.branches, roots.map(|root| BranchId { root, branch: 0 }));
        assert_eq!(a.normal_form.span.rank(), rank);
        close(a.pi, pi);
        close(a.weight, pi);
    }
    let expected = [13.0 / 38.0, 3.0 / 19.0, 13.0 / 38.0, 3.0 / 19.0];
    for (actual, expected) in exact(&shot.assignments, 2).into_iter().zip(expected) {
        close(actual, expected);
    }
    for (actual, expected) in emitted(&shot, 2).into_iter().zip(expected) {
        close(actual, expected);
    }
}

#[test]
fn jr_effect_product_subnormal_prior() {
    let (c, _) = effects(true);
    let catalog = physical(&c, &no_spread_noise(1e-162), 0.0);
    let shot = ShotDemBuilder::new(&catalog)
        .unwrap()
        .build(&flags(&[0, 1]), limits())
        .unwrap();
    // Durations 7 and 3 give pA=.7, pB=.3. Raw products are subnormal and
    // distort the class masses; posterior products retain (.7^2+.3^2)/2=.29.
    close(emitted(&shot, 1)[1], 0.29);
    for (a, pi) in shot.assignments[0].iter().zip([0.21, 0.49, 0.09, 0.21]) {
        close(a.weight, pi);
    }
}

#[test]
fn jr_effect_product_cap_message() {
    let message = |group_sizes| {
        AssignmentError::TooManyAssignments {
            probes: flags(&[0, 1]),
            max: 1000,
            group_sizes,
        }
        .to_string()
    };
    let small = message(vec![40, 30]);
    assert!(small.contains("effect-merged product"));
    assert!(small.contains("member group sizes [40, 30], product size 1200;"));
    assert!(small.contains("ShotLimits::max_assignments = 1000"));
    // 10^42 does not fit in usize; the sizes still let the caller compute it.
    let huge = message(vec![1_000_000; 7]);
    assert!(huge.contains("member group sizes [1000000, 1000000"));
    assert!(huge.contains(&format!("product size more than {};", usize::MAX)));
}
