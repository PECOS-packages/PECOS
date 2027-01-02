// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The circuit contract is run_from_reset. Ordered command intervals
//! relate the final signed history to each command and public read.
//! Gate validation and rotation recognition supply symbolic results.
use super::*;
include!(env!("PECOS_DENSE_DISPATCH"));
include!("dense_control.rs");

verus! {

pub(super) struct Command {
    pub(super) valid: bool,
    pub(super) gate_type: GateType,
    pub(super) qubits: Vec<QubitId>,
    pub(super) angles: Vec<Angle>,
}

// Numerical recognition is separate. A symbolic component can be any
// named gate, a tensor of Paulis (half turn), or a rejected component.
#[derive(Clone, Copy)]
enum Component {
    Named(GateType),
    TensorPauli(GateType),
    Unsupported,
}

#[derive(Clone, Copy)]
pub(super) struct Angle {
    forward: Component,
    inverse: Component,
}

spec fn paired_gate(kind: GateType) -> bool {
    match kind {
        GateType::CX | GateType::CY | GateType::CZ | GateType::SWAP |
        GateType::SXX | GateType::SXXdg | GateType::SYY | GateType::SYYdg |
        GateType::SZZ | GateType::SZZdg | GateType::RXX | GateType::RYY |
        GateType::RZZ | GateType::RXYXY2Q | GateType::RXXRYYRZZ | GateType::U2q => true,
        _ => false,
    }
}

spec fn arity(kind: GateType) -> int {
    match kind {
        GateType::RX | GateType::RY | GateType::RZ |
        GateType::RXX | GateType::RYY | GateType::RZZ => 1,
        GateType::RXY1Q | GateType::RXYXY2Q => 2,
        GateType::U | GateType::RXXRYYRZZ => 3,
        GateType::U2q => 15,
        _ => 0,
    }
}

spec fn well_formed(c: Command) -> bool {
    &&& arity(c.gate_type) > 0 ==> c.angles.len() == arity(c.gate_type)
    &&& paired_gate(c.gate_type) ==> pair_input(c.qubits@)
}

// Commands that always succeed on validated in-range inputs. Rotation
// admission depends on the numerical simplifier and is separate.
pub(super) open spec fn fixed(kind: GateType) -> bool {
    match kind {
        GateType::I | GateType::Idle | GateType::X | GateType::Y | GateType::Z | GateType::H |
        GateType::SX | GateType::SXdg | GateType::SY | GateType::SYdg | GateType::SZ | GateType::SZdg |
        GateType::F | GateType::Fdg | GateType::CX | GateType::CY | GateType::CZ | GateType::SWAP |
        GateType::SXX | GateType::SXXdg | GateType::SYY | GateType::SYYdg | GateType::SZZ | GateType::SZZdg |
        GateType::PX | GateType::PZ | GateType::QAlloc | GateType::MX | GateType::MZ |
        GateType::MPZ | GateType::MeasureFree => true,
        _ => false,
    }
}

pub(super) closed spec fn supported(c: Seq<Command>) -> bool {
    forall|i: int| 0 <= i < c.len() ==> (#[trigger] c[i]).valid && fixed(c[i].gate_type)
}

pub(super) closed spec fn count(c: Command) -> int {
    match c.gate_type {
        GateType::MX | GateType::MZ | GateType::MPZ | GateType::MeasureFree => c.qubits.len() as int,
        _ => 0,
    }
}

// For fixed unitaries the command tag determines every primitive and
// operand. Check this in addition to the validity of each transition.
pub(super) open spec fn expansion(tag: GateType, q: Seq<QubitId>, p: Seq<Pair>, t: Seq<Effect>) -> Option<Seq<Effect>> {
    match tag {
        GateType::I | GateType::Idle => Some(plan::identity(t, q)),
        GateType::X => Some(plan::x(t, q)),
        GateType::Y => Some(plan::y(t, q)),
        GateType::Z => Some(plan::z(t, q)),
        GateType::H => Some(plan::h(t, q)),
        GateType::SX => Some(plan::sx(t, q)),
        GateType::SXdg => Some(plan::sxdg(t, q)),
        GateType::SY => Some(plan::sy(t, q)),
        GateType::SYdg => Some(plan::sydg(t, q)),
        GateType::SZ => Some(plan::sz(t, q)),
        GateType::SZdg => Some(plan::szdg(t, q)),
        GateType::F => Some(plan::f(t, q)),
        GateType::Fdg => Some(plan::fdg(t, q)),
        GateType::CX => Some(plan::cx(t, p)),
        GateType::CY => Some(plan::cy(t, p)),
        GateType::CZ => Some(plan::cz(t, p)),
        GateType::SWAP => Some(plan::swap(t, p)),
        GateType::SXX => Some(plan::sxx(t, p)),
        GateType::SXXdg => Some(plan::sxxdg(t, p)),
        GateType::SYY => Some(plan::syy(t, p)),
        GateType::SYYdg => Some(plan::syydg(t, p)),
        GateType::SZZ => Some(plan::szz(t, p)),
        GateType::SZZdg => Some(plan::szzdg(t, p)),
        _ => None,
    }
}

pub(super) open spec fn scheduled(tag: GateType, q: Seq<QubitId>, p: Seq<Pair>, t: Seq<Effect>, u: Seq<Effect>) -> bool {
    match expansion(tag, q, p, t) {
        Some(w) => u == w,
        None => true,
    }
}

proof fn recover_prefix(a: Machine, b: Machine)
    requires preserves(a, b),
    ensures b.history@.take(a.history@.len() as int) == a.history@,
{
    assert(b.history@.take(a.history@.len() as int) =~= a.history@);
}

spec fn recorded(c: Command, h: Seq<Frame>, start: int, m: Seq<MeasurementResult>, pos: int) -> bool {
    let offset = if c.gate_type is MX { start + 1 } else { start };
    &&& scheduled(c.gate_type, c.qubits@, plan::pairs(c.qubits@), actions(h.take(start)), actions(h))
    &&& 0 <= pos && pos + count(c) == m.len()
    &&& match c.gate_type {
        GateType::PZ | GateType::QAlloc => plan::prepared(actions(h.take(start)), c.qubits@, actions(h), false),
        GateType::PX => plan::prepared(actions(h.take(start)), c.qubits@, actions(h), true),
        GateType::MZ | GateType::MeasureFree =>
            actions(h) == plan::mz(actions(h.take(start)), c.qubits@, m.skip(pos)),
        GateType::MX => actions(h) == plan::mx(actions(h.take(start)), c.qubits@, m.skip(pos)),
        GateType::MPZ => actions(h) == plan::mpz(actions(h.take(start)), c.qubits@, m.skip(pos)),
        _ => true,
    }
    &&& 0 <= start <= h.len()
    &&& count(c) > 0 ==> offset + count(c) <= h.len()
    &&& forall|j: int| 0 <= j < count(c) ==> h[offset + j].effect ==
        Effect::Read(c.qubits@[j].0 as int, #[trigger] m[pos + j])
}

pub(super) fn extend(m: &mut Vec<MeasurementResult>, values: Vec<MeasurementResult>)
    ensures final(m)@ == old(m)@ + values@, final(m)@.skip(old(m).len() as int) == values@,
{
    for j in 0..values.len()
        invariant
            j <= values.len(),
            m@ == old(m)@ + values@.take(j as int),
    {
        m.push(values[j]);
        assert(m@ =~= old(m)@ + values@.take(j + 1));
    }
    assert(values@.take(values.len() as int) =~= values@);
    assert(m@.skip(old(m).len() as int) =~= values@);
}

// Model the result of recognizing a component, including unsupported
// angles. As in the public composite rotations, recognize all components
// before the first update. Check the named sets against both Rust matches.
spec fn one(c: Component) -> bool {
    matches!(c, Component::Named(GateType::I | GateType::X | GateType::Y | GateType::Z |
        GateType::H | GateType::SX | GateType::SXdg | GateType::SY |
        GateType::SYdg | GateType::SZ | GateType::SZdg))
}

spec fn pair_step(c: Component) -> bool {
    matches!(c, Component::Named(GateType::I | GateType::CX | GateType::CZ |
        GateType::SXX | GateType::SXXdg | GateType::SYY | GateType::SYYdg |
        GateType::SZZ | GateType::SZZdg))
    || matches!(c, Component::TensorPauli(GateType::X | GateType::Y | GateType::Z))
}

fn recognized(c: Component, pair: bool) -> (ok: bool)
    ensures ok == if pair { pair_step(c) } else { one(c) },
{
    if pair {
        matches!(c, Component::Named(GateType::I | GateType::CX | GateType::CZ |
            GateType::SXX | GateType::SXXdg | GateType::SYY | GateType::SYYdg |
            GateType::SZZ | GateType::SZZdg))
        || matches!(c, Component::TensorPauli(GateType::X | GateType::Y | GateType::Z))
    } else {
        matches!(c, Component::Named(GateType::I | GateType::X | GateType::Y | GateType::Z |
            GateType::H | GateType::SX | GateType::SXdg | GateType::SY |
            GateType::SYdg | GateType::SZ | GateType::SZdg))
    }
}

spec fn local(a: [Angle; 3]) -> bool {
    one(a[0].forward) && one(a[1].forward) && one(a[2].forward)
}

spec fn coupled(a: [Angle; 3]) -> bool {
    pair_step(a[0].forward) && pair_step(a[1].forward) && pair_step(a[2].forward)
}

fn triple(a: [Angle; 3], pair: bool) -> (ok: bool)
    ensures ok == if pair { coupled(a) } else { local(a) },
{
    recognized(a[0].forward, pair) && recognized(a[1].forward, pair) && recognized(a[2].forward, pair)
}

// The composite adapters mirror CliffordRotation after simplification.
// A two-qubit half-turn dispatches the Pauli separately to both sites.
impl Machine {
    fn single(&mut self, step: Component, qubits: &[QubitId]) -> (r: Result<(), ()>)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
            r.is_ok() == one(step),
    {
        match step {
            Component::Named(tag) => dispatch_single_qubit_clifford(self, tag, qubits),
            _ => Err(()),
        }
    }

    fn two(&mut self, step: Component, pairs: &[Pair]) -> (r: Result<(), ()>)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
            r.is_ok() == pair_step(step),
    {
        if !recognized(step, true) { return Err(()); }
        match step {
            Component::Named(tag) => dispatch_two_qubit_clifford(self, tag, pairs),
            Component::TensorPauli(tag) => {
                for j in 0..pairs.len()
                    invariant
                        one(Component::Named(tag)),
                        j <= pairs.len(), preserves(*old(self), *self), pairs_ok(pairs@, self.num_qubits as int),
                {
                    let (q0, q1) = pairs[j];
                    dispatch_single_qubit_clifford(self, tag, &[q0])?;
                    dispatch_single_qubit_clifford(self, tag, &[q1])?;
                }
                Ok(())
            },
            Component::Unsupported => Err(()),
        }
    }

    fn try_u(&mut self, theta: Angle, phi: Angle, lambda: Angle, qubits: &[QubitId]) -> (r: Result<(), ()>)
        requires old(self).ready(), sites_ok(qubits@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
            r.is_ok() == local([theta, phi, lambda]),
    {
        if !triple([theta, phi, lambda], false) { return Err(()); }
        self.single(lambda.forward, qubits)?;
        self.single(theta.forward, qubits)?;
        self.single(phi.forward, qubits)
    }

    fn try_rxxryyrzz(&mut self, x: Angle, y: Angle, z: Angle, pairs: &[Pair]) -> (r: Result<(), ()>)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
            r.is_ok() == coupled([x, y, z]),
    {
        if !triple([x, y, z], true) { return Err(()); }
        self.two(x.forward, pairs)?;
        self.two(y.forward, pairs)?;
        self.two(z.forward, pairs)
    }

    fn try_u2q(&mut self, before: [[Angle; 3]; 2], interaction: [Angle; 3],
        after: [[Angle; 3]; 2], pairs: &[Pair]) -> (r: Result<(), ()>)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
    {
        if !triple(after[0], false) || !triple(after[1], false) || !triple(interaction, true) ||
            !triple(before[0], false) || !triple(before[1], false) {
            return Err(());
        }
        for j in 0..pairs.len()
            invariant
                local(after[0]), local(after[1]), coupled(interaction), local(before[0]), local(before[1]),
                j <= pairs.len(), preserves(*old(self), *self), pairs_ok(pairs@, self.num_qubits as int),
        {
            let (a, b) = pairs[j];
            self.try_u(after[0][0], after[0][1], after[0][2], &[a])?;
            self.try_u(after[1][0], after[1][1], after[1][2], &[b])?;
            self.try_rxxryyrzz(interaction[0], interaction[1], interaction[2], &[(a,b)])?;
            self.try_u(before[0][0], before[0][1], before[0][2], &[a])?;
            self.try_u(before[1][0], before[1][1], before[1][2], &[b])?;
        }
        Ok(())
    }

    fn try_rxyxy2q(&mut self, theta: Angle, phi: Angle, pairs: &[Pair]) -> (r: Result<(), ()>)
        requires old(self).ready(), pairs_ok(pairs@, old(self).num_qubits as int),
        ensures
            preserves(*old(self), *final(self)), r.is_err() ==> *old(self) == *final(self),
    {
        if let Component::Named(GateType::I) = theta.forward { return Ok(()); }
        if !recognized(phi.inverse, false) || !recognized(theta.forward, true) || !recognized(phi.forward, false) {
            return Err(());
        }
        for j in 0..pairs.len()
            invariant
                one(phi.inverse), pair_step(theta.forward), one(phi.forward),
                j <= pairs.len(), preserves(*old(self), *self), pairs_ok(pairs@, self.num_qubits as int),
        {
            let (q0, q1) = pairs[j];
            self.single(phi.inverse, &[q0, q1])?;
            self.two(theta.forward, &[(q0, q1)])?;
            self.single(phi.forward, &[q0, q1])?;
        }
        Ok(())
    }
}

// Validation and the underlying tick iterator are outside the driver.
// Model both validation outcomes, using only the shape facts on success.
impl Command {
    fn validate(&self) -> (r: Result<(), ()>)
        ensures r.is_ok() == self.valid,
    {
        if self.valid { Ok(()) } else { Err(()) }
    }
}

impl Machine {
    pub(super) fn qubit_capacity(&self) -> (capacity: Option<usize>)
        ensures capacity == Some(self.num_qubits),
    {
        Some(self.num_qubits)
    }
}

fn check_gate_capacity(gate: &Command, capacity: usize) -> (res: Result<(), ()>)
    ensures res.is_ok() == sites_ok(gate.qubits@, capacity as int),
{
    for i in 0..gate.qubits.len()
        invariant
            i <= gate.qubits.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] gate.qubits@[j].0 < capacity,
    {
        if gate.qubits[i].0 >= capacity { return Err(()); }
    }
    Ok(())
}

pub(super) closed spec fn fits(c: Seq<Command>, n: int) -> bool {
    forall|i: int| 0 <= i < c.len() ==> #[trigger] sites_ok(c[i].qubits@, n)
}

fn preflight(c: &[Command], capacity: usize) -> (res: Result<(), ()>)
    ensures res.is_ok() == fits(c@, capacity as int),
{
    for i in 0..c.len()
        invariant
            i <= c.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] sites_ok(c@[j].qubits@, capacity as int),
    {
        check_gate_capacity(&c[i], capacity)?;
    }
    Ok(())
}

// Each command owns a (possibly empty) interval of primitive transitions
// and a contiguous slice of the public results. Internal preparation
// reads may appear in the former without contributing to the latter.
pub(super) type Cut = (int, int);

pub(super) closed spec fn window(c: Command, h: Seq<Frame>, m: Seq<MeasurementResult>, lo: Cut, hi: Cut) -> bool {
    &&& c.valid
    &&& 0 <= lo.0 <= hi.0 <= h.len()
    &&& 0 <= lo.1 <= hi.1 <= m.len()
    &&& hi.1 == lo.1 + count(c)
    &&& recorded(c, h.take(hi.0), lo.0, m.take(hi.1), lo.1)
}

pub(super) closed spec fn tag(c: Command) -> GateType { c.gate_type }
pub(super) closed spec fn operands(c: Command) -> Seq<QubitId> { c.qubits@ }

pub(super) proof fn named(c: Seq<Command>, j: int)
    requires supported(c), 0 <= j < c.len(),
    ensures fixed(tag(c[j])),
{}

pub(super) proof fn decode(c: Command, h: Seq<Frame>, m: Seq<MeasurementResult>, lo: Cut, hi: Cut)
    requires window(c, h, m, lo, hi),
    ensures
        0 <= lo.0 <= hi.0 <= h.len(), 0 <= lo.1 <= hi.1 <= m.len(),
        ({
            let g = tag(c);
            let q = operands(c);
            let t = actions(h.take(lo.0));
            let u = actions(h.take(hi.0));
            let r = m.subrange(lo.1, hi.1);
            &&& scheduled(g, q, plan::pairs(q), t, u)
            &&& match g {
                GateType::PZ | GateType::QAlloc | GateType::PX =>
                    r.len() == 0 && plan::prepared(t, q, u, g is PX),
                GateType::MZ | GateType::MeasureFree => r.len() == q.len() && u == plan::mz(t, q, r),
                GateType::MX => r.len() == q.len() && u == plan::mx(t, q, r),
                GateType::MPZ => r.len() == q.len() && u == plan::mpz(t, q, r),
                _ => r.len() == 0,
            }
        }),
{
    assert(h.take(hi.0).take(lo.0) =~= h.take(lo.0));
    assert(m.take(hi.1).skip(lo.1) =~= m.subrange(lo.1, hi.1));
}

// Expose only the tag, operands and schedule to the matrix proof.
pub(super) closed spec fn describes(c: Command, tag: GateType, q: Seq<QubitId>) -> bool {
    &&& c.gate_type == tag || (tag == GateType::I && c.gate_type == GateType::Idle)
    &&& c.qubits@ == q
}

pub(super) proof fn interval(c: Command, h: Seq<Frame>, m: Seq<MeasurementResult>,
    lo: Cut, hi: Cut, tag: GateType, q: Seq<QubitId>)
    requires window(c, h, m, lo, hi), describes(c, tag, q),
    ensures
        0 <= lo.0 <= hi.0 <= h.len(),
        scheduled(tag, q, plan::pairs(q), actions(h.take(lo.0)), actions(h.take(hi.0))),
{
    assert(h.take(hi.0).take(lo.0) =~= h.take(lo.0));
}

// Bind the reported outcomes to the Z-read frames. MX starts after
// its first H and MPZ performs its X corrections after this interval.
pub(super) proof fn measurement_interval(c: Command, h: Seq<Frame>, m: Seq<MeasurementResult>,
    lo: Cut, hi: Cut, tag: GateType, q: Seq<QubitId>)
    requires
        window(c, h, m, lo, hi), describes(c, tag, q),
        matches!(tag, GateType::MZ | GateType::MeasureFree | GateType::MX | GateType::MPZ),
    ensures
        0 <= lo.1 <= hi.1 <= m.len(), hi.1 == lo.1 + q.len(),
        reports(h, if tag is MX { lo.0+1 } else { lo.0 }, q, m.subrange(lo.1, hi.1)),
        matches!(tag, GateType::MZ | GateType::MeasureFree) ==> hi.0 == lo.0 + q.len(),
        tag is MX ==> hi.0 == lo.0 + q.len() + 2 && hi.0 <= h.len()
            && actions(h.take(hi.0)) == plan::mx(actions(h.take(lo.0)), q, m.subrange(lo.1, hi.1)),
{
    let start = if tag is MX { lo.0+1 } else { lo.0 };
    let r = m.take(hi.1);
    let t = h.take(hi.0);
    let pre = actions(t.take(lo.0));
    assert(recorded(c, t, lo.0, r, lo.1));
    assert(pre.len() == lo.0);
    assert(actions(t).len() == hi.0);
    if tag is MX {
        assert(t.take(lo.0) =~= h.take(lo.0));
        assert(r.skip(lo.1) =~= m.subrange(lo.1, hi.1));
        assert(actions(t) == plan::mx(pre, q, r.skip(lo.1)));
        assert(hi.0 == lo.0 + q.len() + 2);
    } else if tag is MPZ {
        assert(lo.0 + q.len() <= hi.0);
    } else {
        assert(actions(t) == plan::mz(pre, q, r.skip(lo.1)));
        assert(hi.0 == lo.0 + q.len());
    }
    assert(start + q.len() <= h.len());
    assert forall|j: int| 0 <= j < q.len() implies #[trigger] h[start+j].effect ==
        Effect::Read(q[j].0 as int, m.subrange(lo.1, hi.1)[j]) by {
        assert(t[start+j].effect == Effect::Read(q[j].0 as int, r[lo.1+j]));
        assert(t[start+j] == h[start+j]);
        assert(r[lo.1+j] == m.subrange(lo.1, hi.1)[j]);
    }
}

pub(super) open spec fn ordered(c: Seq<Command>, h: Seq<Frame>, m: Seq<MeasurementResult>,
    cuts: Seq<Cut>, k: int, start: int) -> bool {
    &&& 0 <= k <= c.len()
    &&& cuts.len() == k + 1
    &&& cuts[0] == (start, 0int)
    &&& cuts[k] == (h.len() as int, m.len() as int)
    &&& forall|j: int| 0 <= j < k ==> #[trigger] window(c[j], h, m, cuts[j], cuts[j+1])
}

proof fn keep_cut<T>(s: Seq<T>, t: Seq<T>, end: int)
    requires s.is_prefix_of(t), 0 <= end <= s.len(),
    ensures s.take(end) == t.take(end),
{
    assert(s.take(end) =~= t.take(end));
}

proof fn next_command(c: Seq<Command>, h: Seq<Frame>, m: Seq<MeasurementResult>,
    cuts: Seq<Cut>, k: int, start: int, t: Seq<Frame>, r: Seq<MeasurementResult>)
    requires
        ordered(c, h, m, cuts, k, start), k < c.len(), c[k].valid,
        h.is_prefix_of(t), m.is_prefix_of(r), r.len() == m.len() + count(c[k]),
        recorded(c[k], t, h.len() as int, r, m.len() as int),
    ensures ordered(c, t, r, cuts.push((t.len() as int, r.len() as int)), k+1, start),
{
    let b = cuts.push((t.len() as int, r.len() as int));
    assert forall|j: int| 0 <= j <= k implies #[trigger] window(c[j], t, r, b[j], b[j+1]) by {
        if j < k {
            assert(window(c[j], h, m, cuts[j], cuts[j+1]));
            keep_cut(h, t, cuts[j+1].0);
            keep_cut(m, r, cuts[j+1].1);
        } else {
            assert(t.take(t.len() as int) =~= t);
            assert(r.take(r.len() as int) =~= r);
        }
    }
}

pub(super) closed spec fn validated(c: Seq<Command>) -> bool {
    forall|i: int| 0 <= i < c.len() && #[trigger] c[i].valid ==> well_formed(c[i])
}

pub(super) open spec fn completed(c: Seq<Command>, a: Machine, b: Machine, m: Seq<MeasurementResult>) -> bool {
    exists|cuts: Seq<Cut>| #[trigger] ordered(c, b.history@, m, cuts, c.len() as int, a.history@.len() as int)
}

// On a late error the executor discards the measurement vector. The
// simulator is exactly at the end of the preceding successful prefix.
pub(super) closed spec fn stopped(c: Seq<Command>, a: Machine, b: Machine) -> bool {
    exists|k: int, cuts: Seq<Cut>, m: Seq<MeasurementResult>| {
        &&& 0 <= k < c.len()
        &&& !(c[k].valid && fixed(c[k].gate_type))
        &&& #[trigger] ordered(c, b.history@, m, cuts, k, a.history@.len() as int)
    }
}

fn execute_batches(sim: &mut Machine, c: &[Command], m: &mut Vec<MeasurementResult>) -> (res: Result<(), ()>)
    requires
        old(sim).ready(), validated(c@), fits(c@, old(sim).num_qubits as int), old(m).len() == 0,
    ensures
        preserves(*old(sim), *final(sim)),
        supported(c@) ==> res.is_ok(),
        res.is_err() ==> stopped(c@, *old(sim), *final(sim)),
        res.is_ok() ==> completed(c@, *old(sim), *final(sim), final(m)@),
{
    let ghost start = old(sim).history@.len() as int;
    let ghost mut cuts = seq![(start, 0int)];
    for i in 0..c.len()
        invariant
            i <= c.len(), validated(c@), fits(c@, sim.num_qubits as int),
            start == old(sim).history@.len(),
            preserves(*old(sim), *sim), ordered(c@, sim.history@, m@, cuts, i as int, start),
    {
        let ghost h = sim.history@;
        let ghost values = m@;
        if execute_gate_batch(sim, &c[i], m).is_err() {
            assert(ordered(c@, sim.history@, m@, cuts, i as int, start));
            assert(!(c@[i as int].valid && fixed(c@[i as int].gate_type)));
            assert(stopped(c@, *old(sim), *sim));
            return Err(());
        }
        proof {
            next_command(c@, h, values, cuts, i as int, start, sim.history@, m@);
            cuts = cuts.push((sim.history@.len() as int, m.len() as int));
        }
    }
    assert(ordered(c@, sim.history@, m@, cuts, c.len() as int, start));
    Ok(())
}

// From arbitrary dirty storage, even an error leaves a valid signed
// tableau, reached from the zero state by a legal chain of kernels.
fn run_from_reset(sim: &mut Machine, c: &[Command]) -> (res: Result<Vec<MeasurementResult>, ()>)
    requires old(sim).buffers(), validated(c@),
    ensures
        final(sim).ready(), final(sim).num_qubits == old(sim).num_qubits,
        ({
            let first = final(sim).history@[0];
            initial::initial(first.a, first.r, first.d)
        }),
        !fits(c@, old(sim).num_qubits as int) ==> res.is_err() && final(sim).history@.len() == 1,
        fits(c@, old(sim).num_qubits as int) && supported(c@) ==> res.is_ok(),
        res.is_ok() ==> exists|cuts: Seq<Cut>| #[trigger] ordered(c@, final(sim).history@,
            res.unwrap()@, cuts, c.len() as int, 1),
{
    sim.reset();
    let r = run(sim, c);
    proof {
        if r.is_ok() {
            let witness = choose|b: Seq<Cut>| ordered(c@, sim.history@, r.unwrap()@, b, c.len() as int, 1);
            assert(ordered(c@, sim.history@, r.unwrap()@, witness, c.len() as int, 1));
        }
    }
    r
}
} // verus!
