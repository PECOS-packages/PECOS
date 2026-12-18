// Single-seed oracle: original arithmetic, with positive-only pruning diagnostics.
use super::*;

impl Program {
    pub fn walk_reference(
        &self,
        seed: &RootSeed,
        cutoff: f64,
        cap: usize,
        options: ReplayOptions,
    ) -> Result<(Vec<Path>, DroppedMass, usize), LossDemError> {
        let mut path = Path {
            weight: seed.prior,
            flags: BTreeSet::new(),
            history: Vec::new(),
            records: BTreeSet::new(),
            dropped: BTreeSet::new(),
            removals: BTreeSet::new(),
            inserts: BTreeMap::new(),
            lost: BTreeSet::new(),
            intervals: Vec::new(),
            flag_owners: BTreeMap::new(),
        };
        for (&q, letter) in seed.qubits.iter().zip(seed.key.label.chars()) {
            if letter == 'L' {
                path.lost.insert(q);
                path.insert(seed.action, [Gate::pz(&[q])]);
                if options.keep_dropped {
                    path.insert(seed.action, mixed_reset(q));
                }
            } else {
                path.insert(
                    seed.action,
                    pauli_gate(
                        match letter {
                            'X' => 1,
                            'Y' => 3,
                            'Z' => 2,
                            _ => 0,
                        },
                        q,
                    ),
                );
            }
        }
        path.history.push(LossMoment {
            action_index: seed.action,
            location: seed.key.location,
            phase: seed.key.phase,
            lost: path.lost.clone(),
        });
        let mut pending = vec![(seed.action + 1, path)];
        let mut completed = Vec::new();
        let mut dropped = BTreeMap::new();
        let mut explored_paths = 0;
        while let Some((mut next, mut path)) = pending.pop() {
            explored_paths += 1;
            check_branch_cap(seed, explored_paths, cap)?;
            if path.weight < cutoff {
                *dropped.entry(path.flags).or_default() += path.weight;
                continue;
            }
            while let Some((index, kind)) = self.next_action(next, &path.lost) {
                next = index + 1;
                let action = &self.actions[index];
                match kind {
                    ActionKind::Reload { qubit } => {
                        if path.lost.contains(qubit) {
                            path.change(index, action, *qubit, false);
                        }
                    }
                    ActionKind::Recovery {
                        tag,
                        false_negative,
                        qubit,
                    } => {
                        if !path.lost.contains(qubit) {
                            continue;
                        }
                        path.removals.insert(*tag);
                        let mut recovered = path.clone();
                        recovered.weight *= 1.0 - false_negative;
                        recovered.change(index, action, *qubit, false);
                        recovered.insert(index, mixed_reset(*qubit));
                        path.weight *= false_negative;
                        if recovered.weight > 0.0 {
                            if recovered.weight < cutoff {
                                *dropped.entry(recovered.flags).or_default() += recovered.weight;
                            } else {
                                pending.push((next, recovered));
                            }
                        }
                        if path.weight <= 0.0 {
                            break;
                        }
                    }
                    ActionKind::Gate {
                        gate,
                        record,
                        probe,
                        noisy,
                    } => {
                        let qs: Vec<_> =
                            gate.qubits.iter().map(pecos_core::QubitId::index).collect();
                        if !qs.iter().any(|q| path.lost.contains(q)) {
                            continue;
                        }
                        if let Some(probe) = probe {
                            path.flags.insert(*probe);
                        }
                        if let Some(record) = record {
                            path.records.insert(*record);
                            if options.convention_coins {
                                path.insert(index, mixed_reset(qs[0]));
                            }
                        }
                        if gate.gate_type.consumes_measurement_record()
                            || gate.gate_type.is_recordless_z_measurement()
                            || gate.gate_type.is_detection()
                        {
                            continue;
                        }
                        path.dropped.insert(action.location);
                        let own_event = seed.key.kind == RootKind::Events
                            && matches!(seed.key.phase, RootPhase::BeforeHook(_))
                            && seed.key.location.tick == action.location.tick
                            && seed.key.location.batch == action.location.batch
                            && seed.key.location.operand == action.location.operand;
                        if gate.gate_type.is_two_qubit() && *noisy && !own_event {
                            for q in qs {
                                if path.lost.contains(&q) {
                                    continue;
                                }
                                let mut spread = path.clone();
                                spread.weight *= self.partner_probability;
                                spread.change(index, action, q, true);
                                spread.insert(index, [Gate::pz(&[q])]);
                                path.weight *= 1.0 - self.partner_probability;
                                if spread.weight > 0.0 {
                                    if spread.weight < cutoff {
                                        *dropped.entry(spread.flags).or_default() += spread.weight;
                                    } else {
                                        pending.push((next, spread));
                                    }
                                }
                                if path.weight > 0.0
                                    && let Some(model) = &self.partner_pauli
                                {
                                    // No second present leg is possible in a dropped pair.
                                    // Resume every outcome after this gate, using the same
                                    // absolute-weight cutoff and explored-path cap as spread/FN.
                                    for child in path.partner_pauli_reference(index, q, model) {
                                        if child.weight > 0.0 {
                                            if child.weight < cutoff {
                                                *dropped.entry(child.flags).or_default() +=
                                                    child.weight;
                                            } else {
                                                pending.push((next, child));
                                            }
                                        }
                                    }
                                    path.weight = 0.0;
                                }
                                if path.weight <= 0.0 {
                                    break;
                                }
                            }
                        }
                    }
                }
                if path.weight <= 0.0 {
                    break;
                }
                if path.weight < cutoff {
                    break;
                }
            }
            if path.weight > 0.0 {
                if path.weight < cutoff {
                    *dropped.entry(path.flags).or_default() += path.weight;
                } else {
                    completed.push(path);
                }
            }
        }
        Ok((completed, dropped, explored_paths))
    }
}

impl Path {
    fn partner_pauli_reference(
        &self,
        action: usize,
        qubit: usize,
        model: &BTreeMap<String, f64>,
    ) -> Vec<Self> {
        // The single-qubit Pauli group modulo phase is F2^2: X=1, Z=2, Y=3.
        let support: Vec<_> = model.iter().filter(|(_, p)| **p > 0.0).collect();
        let uniform_probability = match support.len() {
            1 => 1.0_f64,
            2 => 0.5,
            4 => 0.25,
            _ => 0.0,
        };
        // Exact bits are intentional: near-uniform models branch exactly.
        let uniform = uniform_probability > 0.0
            && support
                .iter()
                .all(|(_, p)| p.to_bits() == uniform_probability.to_bits());
        let word = |s: &str| match s {
            "X" => 1,
            "Z" => 2,
            "Y" => 3,
            _ => 0,
        };
        if uniform {
            let mut path = self.clone();
            let constant = word(support[0].0);
            path.insert(action, pauli_gate(constant, qubit));
            if support.len() == 2 {
                path.insert(action, coin(constant ^ word(support[1].0), qubit));
            } else if support.len() == 4 {
                path.insert(action, coin(1, qubit));
                path.insert(action, coin(2, qubit));
            }
            vec![path]
        } else {
            // Mutually exclusive outcomes, including identity. Each child inherits
            // the trajectory metadata; a Pauli changes neither loss nor flags.
            support
                .into_iter()
                .map(|(label, probability)| {
                    let mut child = self.clone();
                    child.weight *= probability;
                    child.insert(action, pauli_gate(word(label), qubit));
                    child
                })
                .collect()
        }
    }
}
