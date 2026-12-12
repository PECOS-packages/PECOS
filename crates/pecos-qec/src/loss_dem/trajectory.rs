//! Compile the engine's loss schedule once; walk only trajectory state thereafter.
use super::branch_replay::{ReplayOptions, coin, mixed_reset, pauli_gate};
use super::branches::{FalseAlarmTag, LossMoment, RootKey, RootKind, RootPhase};
use super::{Location, LossDemError, OutputTable, ProbeId, Side, invalid};
use pecos_core::{Gate, gate_type::GateType};
use pecos_engines::noise::general::{GeneralNoiseDescription, HookDescription, LossChannelKind};
use pecos_quantum::TickCircuit;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod reference;

type DroppedMass = BTreeMap<BTreeSet<ProbeId>, f64>;

#[cfg(test)]
thread_local! {
    pub(super) static ACTION_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
pub(super) struct WalkResult {
    pub paths: Vec<Path>,
    pub dropped: DroppedMass,
    pub explored_paths: usize,
    pub underflows: Vec<RangeLoss>,
}

// A vanished path can supply missing catalog coverage or hide a dynamics
// connector. Its accumulated flags must fit the shot. Cover search requires
// its cone to reach a missing probe; joint refinement only requires any shot
// probe, because connectors are observed before the flag-ownership filter.
// Joint cones omit pending seeds, so they need not contain all eventual flags.
// A fired root with an empty cone cannot add subsequent shot flags. If still
// lost, it can block a pending seed, which only removes flags. Evidence for each
// pending seed is in its solo catalog walk, not a joint walk of the pending set.
// Revisit this exclusion if an empty-cone root can add flags through dynamics
// outside the indexed recovery/reload and pair actions.
#[derive(Debug, Clone)]
pub(super) struct RangeLoss {
    pub flags: BTreeSet<ProbeId>,
    next: usize,
    lost: BTreeSet<usize>,
}

impl RangeLoss {
    pub fn relevant(&self, probes: &BTreeSet<ProbeId>) -> bool {
        self.flags.is_subset(probes)
    }

    pub fn can_explain(
        &self,
        program: &Program,
        flags: &BTreeSet<ProbeId>,
        missing: &BTreeSet<ProbeId>,
    ) -> bool {
        self.relevant(flags)
            && (!self.flags.is_disjoint(missing)
                || !self.possible_probes(program).is_disjoint(missing))
    }

    // Overestimate descendants of the current lost set: retain loss through
    // recovery/reload and allow every future noisy pair with positive spread,
    // even an own-event pair. This bounds all flags for a single-root catalog
    // walk. For joint walks it omits seeds that have not fired, so it need not
    // contain every eventual flag. A connector may touch any shot probe even
    // if it is preempted or misses its original group's probes. Requiring the
    // whole group would also reject flags supplied by pending seeds.
    // An empty cone excludes a fired prefix that cannot add flags, not the
    // pending seeds' solo catalog evidence; the revisit condition is above.
    pub fn possible_probes(&self, program: &Program) -> BTreeSet<ProbeId> {
        let mut probes = self.flags.clone();
        let mut lost = self.lost.clone();
        let mut next = self.next;
        while let Some((index, kind)) = program.next_action(next, &lost) {
            next = index + 1;
            if let ActionKind::Gate {
                gate, probe, noisy, ..
            } = kind
            {
                if let Some(probe) = probe {
                    probes.insert(*probe);
                }
                if *noisy && gate.gate_type.is_two_qubit() && program.partner_probability > 0.0 {
                    lost.extend(gate.qubits.iter().map(pecos_core::QubitId::index));
                }
            }
        }
        probes
    }
}

// Keep the original products, including their rounding and zero results. Losing
// positive path weight is diagnostic; only group normalization can decide
// whether the remaining alternatives are usable.
fn weight_product(weight: f64, factor: f64, underflowed: &mut bool) -> f64 {
    let product = weight * factor;
    *underflowed |= weight > 0.0 && factor > 0.0 && product == 0.0;
    product
}

pub(super) struct RootSeed {
    pub key: RootKey,
    pub prior: f64,
    pub action: usize,
    pub qubits: Vec<usize>,
}

impl RootSeed {
    pub fn range_loss(&self) -> RangeLoss {
        RangeLoss {
            flags: BTreeSet::new(),
            next: self.action + 1,
            lost: self
                .qubits
                .iter()
                .zip(self.key.label.chars())
                .filter_map(|(&q, letter)| (letter == 'L').then_some(q))
                .collect(),
        }
    }
}

pub(super) enum ActionKind {
    Recovery {
        tag: FalseAlarmTag,
        false_negative: f64,
        qubit: usize,
    },
    Reload {
        qubit: usize,
    },
    Gate {
        gate: Box<Gate>,
        record: Option<usize>,
        probe: Option<ProbeId>,
        noisy: bool,
    },
}

pub(super) struct Action {
    pub location: Location,
    pub phase: RootPhase,
    // Source slots carry insertion coordinates but are never traversed.
    pub kind: Option<ActionKind>,
}

pub(super) struct TickPlan {
    pub before: Vec<usize>,
    pub gates: Vec<usize>,
    pub after: Vec<usize>,
}

pub(super) struct Program {
    pub actions: Vec<Action>,
    pub ticks: Vec<TickPlan>,
    pub roots: Vec<RootSeed>,
    pub underflowed_seeds: Vec<RootSeed>,
    actions_by_qubit: BTreeMap<usize, Vec<usize>>,
    partner_probability: f64,
    partner_pauli: Option<BTreeMap<String, f64>>,
}

/// Ownership follows each loss interval, including intervals ended by recovery.
#[derive(Debug, Clone)]
pub(super) struct LossInterval {
    pub qubit: usize,
    pub root: RootKey,
    pub start: usize,
    pub end: Option<usize>,
}

#[derive(Debug, Clone)]
pub(super) struct Path {
    pub weight: f64,
    pub flags: BTreeSet<ProbeId>,
    pub history: Vec<LossMoment>,
    pub records: BTreeSet<usize>,
    pub dropped: BTreeSet<Location>,
    pub removals: BTreeSet<FalseAlarmTag>,
    pub inserts: BTreeMap<usize, Vec<Gate>>,
    lost: BTreeSet<usize>,
    pub intervals: Vec<LossInterval>,
    pub flag_owners: BTreeMap<ProbeId, RootKey>,
}

impl Path {
    pub fn empty(weight: f64) -> Self {
        Self {
            weight,
            flags: BTreeSet::new(),
            history: Vec::new(),
            records: BTreeSet::new(),
            dropped: BTreeSet::new(),
            removals: BTreeSet::new(),
            inserts: BTreeMap::new(),
            lost: BTreeSet::new(),
            intervals: Vec::new(),
            flag_owners: BTreeMap::new(),
        }
    }

    pub fn range_loss(&self, next: usize) -> RangeLoss {
        RangeLoss {
            flags: self.flags.clone(),
            lost: self.lost.clone(),
            next,
        }
    }

    fn scale_weight(&mut self, factor: f64, next: usize, underflows: &mut Vec<RangeLoss>) {
        let mut underflowed = false;
        self.weight = weight_product(self.weight, factor, &mut underflowed);
        if underflowed {
            underflows.push(self.range_loss(next));
        }
    }

    fn owner(&self, qubit: usize) -> &RootKey {
        &self
            .intervals
            .iter()
            .rev()
            .find(|interval| interval.qubit == qubit && interval.end.is_none())
            .expect("every currently lost qubit has an owning root interval")
            .root
    }

    fn inject(&mut self, seed: &RootSeed, options: ReplayOptions) {
        for (&q, letter) in seed.qubits.iter().zip(seed.key.label.chars()) {
            if letter == 'L' {
                self.lost.insert(q);
                self.intervals.push(LossInterval {
                    qubit: q,
                    root: seed.key.clone(),
                    start: seed.action,
                    end: None,
                });
                self.insert(seed.action, [Gate::pz(&[q])]);
                if options.keep_dropped {
                    self.insert(seed.action, mixed_reset(q));
                }
            } else {
                self.insert(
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
        self.history.push(LossMoment {
            action_index: seed.action,
            location: seed.key.location,
            phase: seed.key.phase,
            lost: self.lost.clone(),
        });
    }

    // Shot selection refines flag, seed-blocking and lost-action coupling to a
    // fixed point over surviving paths. Lost actions plus seed slots cover all
    // their insertions, so disjoint insertion actions follow. Pruned paths may
    // still interact across groups: PrunedDynamics bounds that omitted mass.
    // Replay consumes these fields, not individual final lost sets or histories.
    pub fn union<'a>(paths: impl IntoIterator<Item = &'a Self>) -> Self {
        let mut union = Self::empty(1.0);
        for path in paths {
            union.flags.extend(&path.flags);
            union.records.extend(&path.records);
            union.dropped.extend(&path.dropped);
            union.removals.extend(&path.removals);
            for (&action, gates) in &path.inserts {
                debug_assert!(
                    !union.inserts.contains_key(&action),
                    "independent paths have disjoint insertion actions; duplicate action {action}"
                );
                union.insert(action, gates.iter().cloned());
            }
        }
        union
    }

    fn change(&mut self, action_index: usize, action: &Action, qubit: usize, lost: bool) {
        if lost {
            self.lost.insert(qubit);
        } else {
            self.lost.remove(&qubit);
            if let Some(interval) = self
                .intervals
                .iter_mut()
                .rev()
                .find(|interval| interval.qubit == qubit && interval.end.is_none())
            {
                debug_assert!(interval.start <= action_index);
                interval.end = Some(action_index);
            }
        }
        self.history.push(LossMoment {
            action_index,
            location: action.location,
            phase: action.phase,
            lost: self.lost.clone(),
        });
    }

    fn insert(&mut self, action: usize, gates: impl IntoIterator<Item = Gate>) {
        self.inserts.entry(action).or_default().extend(gates);
    }

    fn partner_pauli(
        &self,
        action: usize,
        qubit: usize,
        model: &BTreeMap<String, f64>,
        underflows: &mut Vec<RangeLoss>,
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
                    child.scale_weight(*probability, action + 1, underflows);
                    child.insert(action, pauli_gate(word(label), qubit));
                    child
                })
                .collect()
        }
    }
}

impl Program {
    pub fn new(
        circuit: &TickCircuit,
        description: &GeneralNoiseDescription,
        outputs: &OutputTable,
    ) -> Result<Self, LossDemError> {
        let mut program = Self {
            actions: Vec::new(),
            ticks: Vec::new(),
            roots: Vec::new(),
            underflowed_seeds: Vec::new(),
            actions_by_qubit: BTreeMap::new(),
            partner_probability: description
                .loss
                .as_ref()
                .map_or(0.0, |l| l.lost_partner_probability),
            partner_pauli: description
                .loss
                .as_ref()
                .and_then(|l| l.lost_partner_pauli.clone()),
        };
        let records: BTreeMap<_, _> = outputs
            .record_locations
            .iter()
            .copied()
            .enumerate()
            .map(|(r, l)| (l, r))
            .collect();
        let probes: BTreeMap<_, _> = outputs.probes.iter().map(|p| (p.location, p.id)).collect();
        for (tick, gates) in circuit.iter_ticks() {
            program.ticks.push(TickPlan {
                before: Vec::new(),
                gates: Vec::new(),
                after: Vec::new(),
            });
            for (batch, stored) in gates.iter_gate_batches().enumerate() {
                let gate = stored.as_gate();
                if gate.gate_type.is_meta() {
                    continue;
                }
                let noisy = !description.is_noiseless_operation(gate);
                let arity = super::channels::site_arity(gate.gate_type);
                let base = Location {
                    tick,
                    batch,
                    operand: 0,
                    side: Side::Before,
                };
                if noisy && let Some(arity) = arity {
                    let order = if arity == 1 {
                        &description.p1_hook_order_before_gate
                    } else {
                        &description.p2_hook_order_before_gate
                    };
                    program.hooks(description, order, base, gate, arity)?;
                }
                if gate.gate_type == GateType::PZ
                    && description.loss.as_ref().is_some_and(|l| l.reload_on_prep)
                {
                    program.reload(base, gate);
                }
                let instance_arity = gate.gate_type.quantum_arity().max(1);
                for (instance, qs) in gate.qubits.chunks(instance_arity).enumerate() {
                    let operand = instance * instance_arity;
                    let location = Location { operand, ..base };
                    let mut single = gate.clone();
                    single.qubits = qs.to_vec().into();
                    if !gate.meas_ids.is_empty() {
                        single.meas_ids =
                            gate.meas_ids[operand..operand + qs.len()].to_vec().into();
                    }
                    program.push(Action {
                        location,
                        phase: RootPhase::Operation,
                        kind: Some(ActionKind::Gate {
                            gate: Box::new(single),
                            record: records.get(&location).copied(),
                            probe: probes.get(&location).copied(),
                            noisy,
                        }),
                    });
                }
                let after = Location {
                    side: Side::After,
                    ..base
                };
                if let Some(loss) = &description.loss {
                    if noisy
                        && (gate.gate_type.consumes_measurement_record()
                            || gate.gate_type.is_recordless_z_measurement())
                    {
                        program.scalar(
                            after,
                            gate,
                            RootKind::Measurement,
                            RootPhase::MeasurementLoss,
                            (loss.measurement, 1.0),
                        );
                    }
                    if gate.gate_type == GateType::MPZ && loss.reload_on_prep {
                        program.reload(after, gate);
                    }
                    if noisy && matches!(gate.gate_type, GateType::PZ | GateType::MPZ) {
                        program.scalar(
                            after,
                            gate,
                            RootKind::Preparation,
                            RootPhase::PreparationLoss,
                            (loss.prep, 1.0),
                        );
                    }
                    if noisy && gate.gate_type == GateType::Idle {
                        program.scalar(
                            after,
                            gate,
                            RootKind::Idle,
                            RootPhase::Operation,
                            (loss.idle_rate, gate.idle_duration()),
                        );
                    }
                }
                if noisy && let Some(arity) = arity {
                    let order = if arity == 1 {
                        &description.p1_hook_order_after_gate
                    } else {
                        &description.p2_hook_order_after_gate
                    };
                    program.hooks(description, order, after, gate, arity)?;
                    if arity == 2
                        && description.idle_after_2q > f64::EPSILON
                        && let Some(loss) = &description.loss
                    {
                        program.scalar(
                            after,
                            gate,
                            RootKind::AfterTwoQubitIdle,
                            RootPhase::AfterTwoQubitIdle,
                            (loss.idle_rate, description.idle_after_2q),
                        );
                    }
                }
            }
        }
        Ok(program)
    }

    fn push(&mut self, action: Action) -> usize {
        let index = self.actions.len();
        let tick = &mut self.ticks[action.location.tick];
        match &action.kind {
            Some(ActionKind::Gate { record, .. }) => {
                tick.gates.push(index);
                if record.is_some() {
                    tick.before.push(index);
                } else {
                    tick.after.push(index);
                }
            }
            _ if action.location.side == Side::Before => tick.before.push(index),
            _ => tick.after.push(index),
        }
        match &action.kind {
            Some(ActionKind::Gate { gate, .. }) => {
                for q in &gate.qubits {
                    self.actions_by_qubit
                        .entry(q.index())
                        .or_default()
                        .push(index);
                }
            }
            Some(ActionKind::Recovery { qubit, .. } | ActionKind::Reload { qubit }) => {
                self.actions_by_qubit.entry(*qubit).or_default().push(index);
            }
            None => {}
        }
        self.actions.push(action);
        index
    }

    fn reload(&mut self, base: Location, gate: &Gate) {
        for (operand, q) in gate.qubits.iter().enumerate() {
            self.push(Action {
                location: Location { operand, ..base },
                phase: RootPhase::Reload,
                kind: Some(ActionKind::Reload { qubit: q.index() }),
            });
        }
    }

    fn scalar(
        &mut self,
        base: Location,
        gate: &Gate,
        kind: RootKind,
        phase: RootPhase,
        factors: (f64, f64),
    ) {
        let mut underflowed = false;
        let prior = weight_product(factors.0, factors.1, &mut underflowed).clamp(0.0, 1.0);
        for (operand, q) in gate.qubits.iter().enumerate() {
            let location = Location { operand, ..base };
            let action = self.push(Action {
                location,
                phase,
                kind: None,
            });
            let seed = RootSeed {
                key: RootKey {
                    kind,
                    channel: None,
                    label: "L".into(),
                    location,
                    phase,
                },
                prior,
                action,
                qubits: vec![q.index()],
            };
            if prior > 0.0 {
                self.roots.push(seed);
            } else if underflowed {
                self.underflowed_seeds.push(seed);
            }
        }
    }

    fn hooks(
        &mut self,
        description: &GeneralNoiseDescription,
        order: &[HookDescription],
        base: Location,
        gate: &Gate,
        arity: usize,
    ) -> Result<(), LossDemError> {
        let Some(loss) = &description.loss else {
            return Ok(());
        };
        for (position, entry) in order.iter().enumerate() {
            let HookDescription::Loss(channel) = *entry else {
                return Err(invalid(format!(
                    "hook {entry:?} is not a loss hook; remove non-loss hooks"
                )));
            };
            let phase = match base.side {
                Side::Before => RootPhase::BeforeHook(position),
                Side::After => RootPhase::AfterHook(position),
            };
            match &loss.channels[channel].kind {
                LossChannelKind::Events {
                    probability,
                    events,
                } => {
                    for (instance, qs) in gate.qubits.chunks(arity).enumerate() {
                        let location = Location {
                            operand: instance * arity,
                            ..base
                        };
                        let action = self.push(Action {
                            location,
                            phase,
                            kind: None,
                        });
                        for (label, weight) in events {
                            if !label.contains('L') {
                                continue;
                            }
                            let prior = probability * weight;
                            let key = RootKey {
                                kind: RootKind::Events,
                                channel: Some(channel),
                                label: label.clone(),
                                location,
                                phase,
                            };
                            if prior > 0.0 {
                                self.roots.push(RootSeed {
                                    key,
                                    prior,
                                    action,
                                    qubits: qs.iter().map(pecos_core::QubitId::index).collect(),
                                });
                            } else if *probability > 0.0 && *weight > 0.0 {
                                self.underflowed_seeds.push(RootSeed {
                                    key,
                                    prior,
                                    action,
                                    qubits: qs.iter().map(pecos_core::QubitId::index).collect(),
                                });
                            }
                        }
                    }
                }
                LossChannelKind::Recovery { false_negative, .. } => {
                    for (operand, q) in gate.qubits.iter().enumerate() {
                        let location = Location { operand, ..base };
                        let tag = FalseAlarmTag { channel, location };
                        self.push(Action {
                            location,
                            phase,
                            kind: Some(ActionKind::Recovery {
                                tag,
                                false_negative: *false_negative,
                                qubit: q.index(),
                            }),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    // The minimum indexed action across the current lost set preserves engine
    // order. Spread/recovery changes that set before the next lookup. Sources are
    // excluded: a trajectory does not draw another independent root.
    pub(super) fn next_action(
        &self,
        cursor: usize,
        lost: &BTreeSet<usize>,
    ) -> Option<(usize, &ActionKind)> {
        let index = lost
            .iter()
            .filter_map(|q| {
                let indices = self.actions_by_qubit.get(q)?;
                indices
                    .get(indices.partition_point(|&index| index < cursor))
                    .copied()
            })
            .min()?;
        let kind = self.actions[index]
            .kind
            .as_ref()
            .expect("only gates, recovery and reload are indexed");
        Some((index, kind))
    }

    pub fn lost_actions(&self, history: &[LossMoment]) -> BTreeSet<usize> {
        let mut result = BTreeSet::new();
        for (i, moment) in history.iter().enumerate() {
            let end = history
                .get(i + 1)
                .map_or(self.actions.len(), |next| next.action_index + 1);
            for qubit in &moment.lost {
                if let Some(indices) = self.actions_by_qubit.get(qubit) {
                    let first = indices.partition_point(|&index| index <= moment.action_index);
                    result.extend(
                        indices[first..]
                            .iter()
                            .copied()
                            .take_while(|&index| index < end),
                    );
                }
            }
        }
        result
    }

    pub fn walk(
        &self,
        seeds: &[&RootSeed],
        cutoff: f64,
        cap: usize,
        options: ReplayOptions,
    ) -> Result<WalkResult, LossDemError> {
        let mut seeds = seeds.to_vec();
        seeds.sort_by_key(|seed| seed.action);
        let seed = seeds
            .first()
            .expect("a joint walk has at least one root seed");
        let mut path = Path::empty(seed.prior);
        path.inject(seed, options);
        let mut pending = vec![(seed.action + 1, 1, path)];
        let mut completed = Vec::new();
        let mut dropped = BTreeMap::new();
        let mut explored_paths = 0;
        let mut underflows = Vec::new();
        while let Some((mut next, mut fired, mut path)) = pending.pop() {
            explored_paths += 1;
            check_branch_cap(seed, explored_paths, cap)?;
            if path.weight < cutoff {
                *dropped.entry(path.flags).or_default() += path.weight;
                continue;
            }
            loop {
                let indexed = self.next_action(next, &path.lost);
                if let Some(seed) = seeds.get(fired)
                    && indexed.is_none_or(|(index, _)| seed.action < index)
                {
                    if seed.qubits.iter().any(|q| path.lost.contains(q)) {
                        path.weight = 0.0;
                        break;
                    }
                    path.inject(seed, options);
                    next = seed.action + 1;
                    fired += 1;
                    continue;
                }
                let Some((index, kind)) = indexed else { break };

                #[cfg(test)]
                ACTION_VISITS.with(|count| count.set(count.get() + 1));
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
                        recovered.change(index, action, *qubit, false);
                        recovered.insert(index, mixed_reset(*qubit));
                        recovered.scale_weight(1.0 - false_negative, next, &mut underflows);
                        path.scale_weight(*false_negative, next, &mut underflows);
                        if recovered.weight > 0.0 {
                            if recovered.weight < cutoff {
                                *dropped.entry(recovered.flags).or_default() += recovered.weight;
                            } else {
                                pending.push((next, fired, recovered));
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
                            let owner = path.owner(qs[0]).clone();
                            path.flag_owners.insert(*probe, owner);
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
                        let own_event = seeds[..fired].iter().any(|seed| {
                            seed.key.kind == RootKind::Events
                                && matches!(seed.key.phase, RootPhase::BeforeHook(_))
                                && seed.key.location.tick == action.location.tick
                                && seed.key.location.batch == action.location.batch
                                && seed.key.location.operand == action.location.operand
                        });
                        if gate.gate_type.is_two_qubit() && *noisy && !own_event {
                            for &q in &qs {
                                if path.lost.contains(&q) {
                                    continue;
                                }
                                let mut spread = path.clone();
                                let source = qs
                                    .iter()
                                    .find(|q| path.lost.contains(q))
                                    .expect("a dropped pair has a lost source operand");
                                let owner = path.owner(*source).clone();
                                spread.change(index, action, q, true);
                                spread.intervals.push(LossInterval {
                                    qubit: q,
                                    root: owner,
                                    start: index,
                                    end: None,
                                });
                                spread.insert(index, [Gate::pz(&[q])]);
                                spread.scale_weight(
                                    self.partner_probability,
                                    next,
                                    &mut underflows,
                                );
                                path.scale_weight(
                                    1.0 - self.partner_probability,
                                    next,
                                    &mut underflows,
                                );
                                if spread.weight > 0.0 {
                                    if spread.weight < cutoff {
                                        *dropped.entry(spread.flags).or_default() += spread.weight;
                                    } else {
                                        pending.push((next, fired, spread));
                                    }
                                }
                                if path.weight > 0.0
                                    && let Some(model) = &self.partner_pauli
                                {
                                    // No second present leg is possible in a dropped pair.
                                    // Resume every outcome after this gate, using the same
                                    // absolute-weight cutoff and explored-path cap as spread/FN.
                                    for child in
                                        path.partner_pauli(index, q, model, &mut underflows)
                                    {
                                        if child.weight > 0.0 {
                                            if child.weight < cutoff {
                                                *dropped.entry(child.flags).or_default() +=
                                                    child.weight;
                                            } else {
                                                pending.push((next, fired, child));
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
        let mut prior_underflowed = false;
        let later_prior = seeds.iter().skip(1).fold(1.0, |prior, seed| {
            weight_product(prior, seed.prior, &mut prior_underflowed)
        });
        for path in &mut completed {
            if prior_underflowed {
                underflows.push(path.range_loss(self.actions.len()));
            }
            path.scale_weight(later_prior, self.actions.len(), &mut underflows);
        }
        // Diagnostic mass is not a surviving alternative. Its product may
        // round to zero without making the walk or the shot unusable.
        for mass in dropped.values_mut() {
            *mass *= later_prior;
        }
        Ok(WalkResult {
            paths: completed,
            dropped,
            explored_paths,
            underflows,
        })
    }
}

// Count every explored segment, including walks whose descendants all prune.
fn check_branch_cap(seed: &RootSeed, count: usize, cap: usize) -> Result<(), LossDemError> {
    if count > cap {
        return Err(invalid(format!(
            "root {:?} exceeds max_branches = {cap}: count {count} explored paths; increase max_branches or min_branch_weight",
            seed.key
        )));
    }
    Ok(())
}
