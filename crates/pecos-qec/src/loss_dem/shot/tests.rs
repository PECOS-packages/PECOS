use super::*;

#[test]
fn jr_same_action_is_not_before() {
    use pecos_core::{Gate, gate_type::GateType};
    use pecos_engines::noise::{
        GeneralNoiseModel,
        general::{LossSite, QubitLoss},
    };
    use pecos_quantum::TickCircuit;
    let mut circuit = TickCircuit::new();
    circuit.tick().cx(&[(0, 1)]);
    circuit
        .tick()
        .try_add_gate(Gate::simple(GateType::DetectLost, vec![0.into(), 1.into()]))
        .unwrap();
    let noise = GeneralNoiseModel::builder()
        .with_loss(
            QubitLoss::builder()
                .with_default_recovery(false)
                .add_events_channel(
                    LossSite::BeforeTwoQubit,
                    0.2,
                    &BTreeMap::from([("LI".into(), 0.5), ("IL".into(), 0.5)]),
                )
                .build()
                .unwrap(),
        )
        .build();
    let catalog = LossCatalog::build(&circuit, &noise, 0.0, 12, 100).unwrap();
    let builder = ShotDemBuilder::new(&catalog).unwrap();
    // These mutually exclusive labels occupy the same real source slot. Its
    // loss transition is not strictly before either root's draw. Shared draw
    // exclusion is separate from physical blocking.
    assert_eq!(catalog.roots[0].action_index, catalog.roots[1].action_index);
    assert!(!builder.blocks(BranchId { root: 0, branch: 0 }, 1));
    assert!(!builder.blocks(BranchId { root: 1, branch: 0 }, 0));
}

#[test]
fn jr_zero_pruned_mass_key_is_relevant() {
    // Diagnostic products can round to zero while recording a pruned path.
    let vanished_mass = f64::MIN_POSITIVE * f64::MIN_POSITIVE;
    assert_eq!(vanished_mass, 0.0);
    let dropped = BTreeMap::from([(BTreeSet::from([ProbeId(0), ProbeId(1)]), vanished_mass)]);
    assert!(has_pruned_paths(
        &dropped,
        &BTreeSet::from([ProbeId(0), ProbeId(1)])
    ));
    assert!(!has_pruned_paths(&dropped, &BTreeSet::from([ProbeId(0)])));
}
