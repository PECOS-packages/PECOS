use super::*;

#[test]
fn jr_blocked_group_precedes_blocker() {
    let groups = [
        Dynamics {
            roots: BTreeSet::from([0]),
            ..Dynamics::default()
        },
        Dynamics {
            roots: BTreeSet::from([1]),
            blocked: BTreeSet::from([0]),
            ..Dynamics::default()
        },
    ];
    // The traversal compares the later blocker (self) with the earlier victim.
    assert_eq!(
        connected_components(&BTreeSet::from([0, 1]), |a, b| groups[a]
            .coupled(&groups[b])),
        vec![BTreeSet::from([0, 1])]
    );
}

fn coupled_catalog() -> crate::loss_dem::LossCatalog {
    use pecos_core::{Gate, gate_type::GateType};
    use pecos_engines::noise::{GeneralNoiseModel, general::QubitLoss};
    use pecos_quantum::TickCircuit;
    let mut c = TickCircuit::new();
    c.tick().idle(1, &[0, 1]);
    c.tick()
        .try_add_gate(Gate::simple(GateType::DetectLost, vec![0.into(), 1.into()]))
        .unwrap();
    c.tick().cz(&[(0, 1)]);
    let noise = GeneralNoiseModel::builder()
        .with_loss(
            QubitLoss::builder()
                .with_idle_rate(0.2)
                .with_default_recovery(false)
                .with_lost_partner_loss_probability(0.0)
                .build()
                .unwrap(),
        )
        .build();
    crate::loss_dem::LossCatalog::build(&c, &noise, 0.0, 12, 100).unwrap()
}

#[test]
fn jr_single_group_skips_dynamics() {
    let catalog = coupled_catalog();
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let selected = builder
        .selected(
            &BTreeSet::from([ProbeId(0), ProbeId(1)]),
            ShotLimits {
                max_assignments: 100,
                max_joint_walks: 100,
                max_search_nodes: 1000,
                max_correlated_rank: 12,
            },
        )
        .unwrap();
    assert_eq!(selected.groups.len(), 1);
    let cache = builder.joint_cache.borrow();
    assert_eq!(cache.len(), 1);
    assert!(cache.values().all(|walk| walk.lost_actions.get().is_none()));
}

#[test]
fn jr_lost_actions_need_seed_slots() {
    let catalog = coupled_catalog();
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    let id = BranchId { root: 0, branch: 0 };
    builder.index_lost_actions(id);
    let cache = builder.lost_actions.borrow();
    let indexed = &cache[&id];
    let seed = catalog.roots[0].action_index;
    assert!(!indexed.contains(&seed));
    let path = &catalog.paths[&id];
    let mut group = Dynamics {
        roots: BTreeSet::from([0]),
        ..Dynamics::default()
    };
    group.retain(&builder, path, indexed, &[id], &BTreeSet::from([0, 1]));
    assert!(group.actions.contains(&seed));
    assert!(
        path.inserts
            .keys()
            .all(|action| group.actions.contains(action))
    );
}
