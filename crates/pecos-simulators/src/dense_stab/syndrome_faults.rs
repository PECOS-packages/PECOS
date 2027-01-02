// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Binary propagation through the serial controlled-Pauli extractor.
#[cfg(not(verus_keep_ghost))]
use super::MeasurementResult;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(not(verus_keep_ghost))]
use pecos_core::{Pauli, PauliString, QubitId};

/// One check's realized Pauli faults and classical reporting error.
///
/// `paulis[k]` acts after exactly k elementary gates. Slot zero precedes
/// the opening H. Visit the check's nonidentity factors in descending
/// wire order, counting CX or CZ once and controlled Y as S†, CX, S on
/// the target (CX is controlled by the ancilla). Count the closing H too.
/// Use identities for gaps. Omitted trailing slots are fault free.
/// Faults may include the ancilla, idle wires and correlated data errors.
/// Their global phase has no effect.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug, Default, PartialEq, Eq))]
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub struct SyndromeFaults {
    /// Pauli insertions in gate order, starting with the input slot.
    pub paulis: Vec<PauliString>,
    /// Flip only the reported bit. Reset uses the actual measurement.
    pub readout_flip: bool,
}

#[cfg(not(verus_keep_ghost))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Site {
    pub(super) x: bool,
    pub(super) z: bool,
}

/// State-independent effect of faults on the ideal syndrome history.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug, PartialEq, Eq))]
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub struct SyndromeEffect {
    /// XOR these bits with the ideal signed results, by round and check.
    pub flips: Vec<Vec<bool>>,
    pub(super) residual: Vec<Site>,
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
#[derive(Clone, Copy)]
pub(super) enum PulseOp {
    Open,
    Sdg(QubitId),
    Cx(QubitId),
    S(QubitId),
    Cz(QubitId),
    Close,
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures out@ == circuit(check.paulis@)
))]
fn schedule(check: &PauliString) -> Vec<PulseOp> {
    let t = check.paulis();
    let mut w = Vec::new();
    w.push(PulseOp::Open);
    let mut k = t.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant k <= t.len(), w@ == prefix(t@, k as int),
        decreases k
    ))]
    while k > 0 {
        k -= 1;
        let (p, q) = t[k];
        match p {
            Pauli::X => w.push(PulseOp::Cx(q)),
            Pauli::Y => {
                w.push(PulseOp::Sdg(q));
                w.push(PulseOp::Cx(q));
                w.push(PulseOp::S(q));
            }
            Pauli::Z => w.push(PulseOp::Cz(q)),
            Pauli::I => {}
        }
    }
    w.push(PulseOp::Close);
    w
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires a.0 < old(p).len(), legal(unit(op, a), old(p)@.len() as int),
    ensures final(p)@ == act(unit(op, a), old(p)@)
))]
fn cross(p: &mut [Site], a: QubitId, op: PulseOp) {
    let i = a.0;
    let s = p[i];
    match op {
        PulseOp::Open | PulseOp::Close => {
            p[i] = Site { x: s.z, z: s.x };
        }
        PulseOp::Sdg(q) | PulseOp::S(q) => {
            let t = p[q.0];
            p[q.0] = Site {
                x: t.x,
                z: t.z ^ t.x,
            };
        }
        PulseOp::Cx(q) => {
            let t = p[q.0];
            p[i] = Site {
                x: s.x,
                z: s.z ^ t.z,
            };
            p[q.0] = Site {
                x: t.x ^ s.x,
                z: t.z,
            };
        }
        PulseOp::Cz(q) => {
            let t = p[q.0];
            p[i] = Site {
                x: s.x,
                z: s.z ^ t.x,
            };
            p[q.0] = Site {
                x: t.x,
                z: t.z ^ s.x,
            };
        }
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        reveal_with_fuel(hadamard::odd, 2);
        assert(p@ =~= act(unit(op, a), old(p)@));
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires valid(slot(*b, k as int), old(p)@.len() as int),
    ensures final(p)@.len() == old(p)@.len(),
        final(p)@ == inject(old(p)@, slot(*b, k as int), slot(*b, k as int).len() as int)
))]
fn add_fault(p: &mut [Site], b: &SyndromeFaults, k: usize) {
    if k < b.paulis.len() {
        let t = b.paulis[k].paulis();
        let mut j = 0;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant j <= t.len(), valid(t@, old(p)@.len() as int),
                p@.len() == old(p)@.len(), p@ == inject(old(p)@, t@, j as int),
            decreases t.len() - j
        ))]
        while j < t.len() {
            let (axis, q) = t[j];
            let s = p[q.0];
            p[q.0] = Site {
                x: s.x ^ matches!(axis, Pauli::X | Pauli::Y),
                z: s.z ^ matches!(axis, Pauli::Y | Pauli::Z),
            };
            j += 1;
        }
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires safe(w@, a, old(p)@.len() as int), well_formed(*b, w@, old(p)@.len() as int),
    ensures final(p)@.len() == old(p)@.len(),
        ({
            let h = propagate(old(p)@, w@, a, *b, w@.len() as int);
            final(p)@ == discard(h, a) && out == (h[a.0 as int].x != b.readout_flip)
        })
))]
fn scan(p: &mut [Site], a: QubitId, w: &[PulseOp], b: &SyndromeFaults) -> bool {
    add_fault(p, b, 0);
    let mut k = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant k <= w.len(), safe(w@, a, old(p)@.len() as int),
            well_formed(*b, w@, old(p)@.len() as int),
            p@.len() == old(p)@.len(), p@ == propagate(old(p)@, w@, a, *b, k as int),
        decreases w.len() - k
    ))]
    while k < w.len() {
        cross(p, a, w[k]);
        k += 1;
        add_fault(p, b, k);
    }
    let flip = p[a.0].x ^ b.readout_flip;
    p[a.0] = Site { x: false, z: false };
    flip
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires a.0 < old(p).len(), accepted(c@, old(p)@.len() as int),
        data(c@, a.0 as int), valid_row(c@, b@, old(p)@.len() as int),
        plans_for(plans@, c@),
    ensures final(p)@.len() == old(p)@.len(), out.len() == c.len(),
        (final(p)@, out@) == row(old(p)@, a, c@, b@, c@.len() as int)
))]
fn scan_row(
    p: &mut [Site],
    a: QubitId,
    c: &[PauliString],
    plans: &[Vec<PulseOp>],
    b: &[SyndromeFaults],
) -> Vec<bool> {
    let mut out = Vec::with_capacity(c.len());
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            j <= c.len(), j == out.len(), a.0 < old(p).len(), p.len() == old(p).len(),
            accepted(c@, old(p)@.len() as int), data(c@, a.0 as int),
            valid_row(c@, b@, old(p)@.len() as int), plans_for(plans@, c@),
            (p@, out@) == row(old(p)@, a, c@, b@, j as int),
        decreases c.len() - j
    ))]
    while j < c.len() {
        #[cfg(verus_keep_ghost)]
        proof! { safe_check(c@[j as int].paulis@, a, p@.len() as int); }
        out.push(scan(p, a, &plans[j], &b[j]));
        j += 1;
    }
    out
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures plans_for(out@, c@)
))]
pub(super) fn schedules(c: &[PauliString]) -> Vec<Vec<PulseOp>> {
    let mut plans = Vec::with_capacity(c.len());
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= c.len(), plans.len() == j,
            forall|i:int| 0 <= i < j ==> (#[trigger] plans@[i])@ == circuit(c@[i].paulis@),
        decreases c.len() - j
    ))]
    while j < c.len() {
        plans.push(schedule(&c[j]));
        j += 1;
    }
    plans
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires ready_noise(c@, z@, n as int, a), plans_for(plans@, c@), p.len() == 0,
    ensures out.residual.len() == n, out.flips.len() == z.len(),
        (out.residual@, bits(out.flips@)) == track(n as int, a, c@, z@, z@.len() as int),
        forall|i:int| 0 <= i < z.len() ==> (#[trigger] out.flips@[i]).len() == c.len()
))]
pub(super) fn compile_valid(
    n: usize,
    a: QubitId,
    c: &[PauliString],
    plans: &[Vec<PulseOp>],
    z: &[Vec<SyndromeFaults>],
    mut p: Vec<Site>,
) -> SyndromeEffect {
    p.resize(n, Site { x: false, z: false });
    let mut flips = Vec::with_capacity(z.len());
    let mut i = 0;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(p@ =~= target(n as int, n as int));
        assert(bits(flips@) =~= Seq::<Bits>::empty());
    }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= z.len(), flips.len() == i, p.len() == n,
            ready_noise(c@, z@, n as int, a), plans_for(plans@, c@),
            (p@, bits(flips@)) == track(n as int, a, c@, z@, i as int),
            forall|j:int| 0 <= j < i ==> (#[trigger] flips@[j]).len() == c.len(),
        decreases z.len() - i
    ))]
    while i < z.len() {
        #[cfg(verus_keep_ghost)]
        let prev = snapshot_flips(&flips);
        flips.push(scan_row(&mut p, a, c, plans, &z[i]));
        #[cfg(verus_keep_ghost)]
        proof! { assert(bits(flips@) =~= bits(prev@).push(flips@.last()@)); }
        i += 1;
    }
    SyndromeEffect { flips, residual: p }
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures (out is X || out is Y) == s.x, (out is Z || out is Y) == s.z
))]
pub(super) fn axis(s: Site) -> Pauli {
    match (s.x, s.z) {
        (false, false) => Pauli::I,
        (true, false) => Pauli::X,
        (false, true) => Pauli::Z,
        (true, true) => Pauli::Y,
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires old(r).len() == s.len(),
    ensures final(r)@ == histories::toggle_row(old(r)@, s@)
))]
fn flip_row(r: &mut [MeasurementResult], s: &[bool]) {
    let mut j = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant j <= s.len(), r.len() == s.len() == old(r).len(),
            forall|k:int| 0 <= k < r.len() ==> #[trigger] r@[k] ==
                relabel(old(r)@[k], k < j && s@[k]),
        decreases s.len() - j
    ))]
    while j < s.len() {
        let bit = &r[j];
        r[j] = MeasurementResult {
            outcome: bit.outcome ^ s[j],
            is_deterministic: bit.is_deterministic,
        };
        j += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { assert(r@ =~= histories::toggle_row(old(r)@, s@)); }
}

#[cfg_attr(verus_keep_ghost, verus_spec(
    requires old(r).len() == s.len(),
        forall|j:int| 0 <= j < s.len() ==> (#[trigger] old(r)@[j]).len() == s@[j].len(),
    ensures reports_of(final(r)@) == histories::toggle_rows(reports_of(old(r)@), bits(s@))
))]
pub(super) fn flip_log(r: &mut [Vec<MeasurementResult>], s: &[Vec<bool>]) {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= s.len(), r.len() == s.len() == old(r).len(),
            forall|j:int| 0 <= j < s.len() ==> (#[trigger] old(r)@[j]).len() == s@[j].len(),
            forall|j:int| 0 <= j < s.len() ==> (#[trigger] r@[j])@ ==
                if j < i { histories::toggle_row(old(r)@[j]@, s@[j]@) } else { old(r)@[j]@ },
        decreases s.len() - i
    ))]
    while i < s.len() {
        flip_row(&mut r[i], &s[i]);
        i += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { assert(reports_of(r@) =~= histories::toggle_rows(reports_of(old(r)@), bits(s@))); }
}
