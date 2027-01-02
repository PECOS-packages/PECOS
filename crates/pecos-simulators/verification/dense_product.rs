// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! A nondestructive Pauli product read via a single framed Z measurement.
use super::*;
use super::super::super::super::{flip as basis_flip, rows as basis_rows};

#[path = "dense_product_plan.rs"]
mod gather;
#[path = "dense_product_run.rs"]
mod api;
use gather::{Terms, valid, observable, ready_plan, walk};
#[path = "dense_product_projector.rs"]
mod projector;
use projector::{projected, law};

verus! {

#[derive(Clone, Copy)]
enum Pauli { I, X, Y, Z }

spec fn primitive(u: Pulse, back: bool) -> Gate {
    match u {
        Pulse::H(q) => Gate::H(seq![q]),
        Pulse::Phase(q) => Gate::S(q.0 as int, !back),
        Pulse::Parity(c, t) => Gate::Cx(c.0 as int, t.0 as int),
    }
}

spec fn permitted(u: Pulse, n: int) -> bool {
    legal(primitive(u, false), n) && match u { Pulse::H(q) => q.0 < n, _ => true }
}

spec fn moved(u: Pulse, p: Signed) -> Signed {
    mono::moved(primitive(u, false), p)
}

} // verus!

include!(env!("PECOS_PRODUCT"));

verus! {

spec fn relabel(r: MeasurementResult, bit: bool) -> MeasurementResult {
    MeasurementResult { outcome: r.outcome != bit, ..r }
}

spec fn label(a: State, m: Mask) -> Label {
    decode::decode(tableau(a), m)
}

spec fn instrument(a: State, b: State, m: Mask, h: Mask, p: Signed, r: MeasurementResult) -> bool {
    &&& label(a, m) == label(b, h)
    &&& law(a, b, p, relabel(r, pair(label(a, m), p.0, a.n)))
    &&& law(corrected(a, m), corrected(b, h), p, r)
}

spec fn good(a: Frame) -> bool { valid_dual(a.a, a.r, a.d) }

spec fn acted(a: Frame, x: Frame, g: Gate) -> bool {
    good(a) && legal(g, a.a.n) && result(g, a.a, x.a, x.r, x.d)
}

// A one-element CX batch is a single primitive in X-before-Z order.
proof fn singleton(a: Frame, x: Frame, c: QubitId, t: QubitId)
    requires good(a), x.a.n == a.a.n, legal(Gate::Cx(c.0 as int, t.0 as int), a.a.n),
        batch::paired_run(a.a, x.a, x.r, x.d, seq![(c, t)], 1),
    ensures acted(a, x, Gate::Cx(c.0 as int, t.0 as int)),
{
    reveal_with_fuel(batch::actions, 2);
    let g = Gate::Cx(c.0 as int, t.0 as int);
    assert forall|i: int, u: bool| 0 <= i < a.a.n implies #[trigger] row(tableau(x.a), i, u)
        == act(g, row(tableau(a.a), i, u)) by {
        assert(row(tableau(x.a), i, u) == batch::actions(row(tableau(a.a), i, u), seq![(c, t)], 1));
    }
}

// The coordinate bits stay fixed, while the decoded physical Pauli
// follows the Clifford. This applies to both directions of the fold.
proof fn move_mask(a: Frame, x: Frame, m: Mask, g: Gate)
    requires acted(a, x, g), fits(m, a.a.n),
    ensures label(x.a, m) == act(g, label(a.a, m)), label(a.a, m).len() == a.a.n,
{
    let n = a.a.n;
    let t = tableau(a.a);
    let v = tableau(x.a);
    let p = label(a.a, m);
    decode::reconstruct(t, m);
    decode::reconstruct(v, m);
    assert forall|i: int, d: bool| 0 <= i < n implies #[trigger] pair(act(g, p), row(v, i, d), n)
        == selected(if d {m.1} else {m.0}, i) by {
        assert(row(v, i, d) == act(g, row(t, i, d)));
        symplectic(g, p, row(t, i, d), n);
        assert(pair(p, row(t, i, d), n) == selected(if d {m.1} else {m.0}, i));
    }
    assert(decode::encodes(v, m, act(g, p)));
}

proof fn center(a: Frame, b: Frame, m: Mask, h: Mask, q: int, r: MeasurementResult)
    requires good(a), good(b), fits(m, a.a.n), framed_read(a.a, b.a, m, h, q, r), 0 <= q < a.a.n,
    ensures instrument(a.a, b.a, m, h, z_at(a.a.n, q, false), r),
{
    let n = a.a.n;
    let p = label(a.a, m);
    decode::reconstruct(tableau(a.a), m);
    crate::mz_selection::pair_z(n, q, p, n);
    symmetric(p, target(n, q), n);
    coherent(a.a, a.r, a.d, m);
    projector::center(a.a, b.a, q, relabel(r, p[q].x));
    projector::center(corrected(a.a, m), corrected(b.a, h), q, r);
}

proof fn around(a: Frame, x: Frame, y: Frame, b: Frame, m: Mask, h: Mask, p: Signed, u: Pulse, r: MeasurementResult)
    requires
        acted(a, x, primitive(u, false)), acted(y, b, primitive(u, true)),
        fits(m, a.a.n), fits(h, a.a.n), p.0.len() == a.a.n == y.a.n,
        instrument(x.a, y.a, m, h, moved(u, p), r),
    ensures instrument(a.a, b.a, m, h, p, r),
{
    let g = primitive(u, false);
    let z = primitive(u, true);
    let n = a.a.n;
    let f = label(a.a, m);
    move_mask(a, x, m, g);
    move_mask(y, b, h, z);
    undo(g, f);
    assert(act(z, act(g, f)) =~= act(g, act(g, f)));
    symplectic(g, f, p.0, n);
    let l = Frame { effect: Effect::Unitary(g), ..x };
    let w = Frame { effect: Effect::Unitary(z), ..b };
    projector::wrap(a.a, l, y.a, w, u, p, relabel(r, pair(f, p.0, n)));
    commute(a, l, m);
    commute(y, w, h);
    projector::wrap(corrected(a.a, m), Frame {a: corrected(x.a, m), ..l},
        corrected(y.a, h), Frame {a: corrected(b.a, h), ..w}, u, p, r);
}

proof fn identity_read(a: Frame, m: Mask)
    requires good(a), fits(m, a.a.n),
    ensures instrument(a.a, a.a, m, m, z_at(a.a.n, a.a.n, false),
        MeasurementResult { outcome: false, is_deterministic: true }),
{
    let n = a.a.n;
    decode::reconstruct(tableau(a.a), m);
    crate::mz_selection::pair_z(n, n, label(a.a, m), n);
    symmetric(label(a.a, m), target(n, n), n);
    coherent(a.a, a.r, a.d, m);
    projector::trivial(a.a);
    projector::trivial(corrected(a.a, m));
}

spec fn signed_product(t: Terms, n: int, d: bool) -> Signed {
    let p = observable(t, n);
    (p.0, (p.1.0 != d, p.1.1))
}

proof fn sign(a: State, b: State, m: Mask, h: Mask, t: Terms, d: bool, r: MeasurementResult)
    requires instrument(a, b, m, h, observable(t, a.n), r),
    ensures instrument(a, b, m, h, signed_product(t, a.n, d), relabel(r, d)),
{
    let p = observable(t, a.n);
    projector::negate(a, b, p, relabel(r, pair(label(a, m), p.0, a.n)), d);
    projector::negate(corrected(a, m), corrected(b, h), p, r, d);
}

// The forward pass stores only a ghost trace. On the way back, each
// inverse gate wraps the inner measurement by one more conjugation.
spec fn trace(w: Seq<Pulse>, s: Seq<Frame>, k: int, n: int) -> bool {
    &&& s.len() == k+1
    &&& forall|i: int| 0 <= i < k ==> acted(#[trigger] s[i], s[i+1], primitive(w[i], false)) && s[i].a.n == n
}

proof fn extend_trace(w: Seq<Pulse>, s: Seq<Frame>, x: Frame, k: int, n: int)
    requires 0 <= k < w.len(), trace(w, s, k, n), s[k].a.n == n, acted(s[k], x, primitive(w[k], false)),
    ensures trace(w, s.push(x), k+1, n),
{
    assert forall|i: int| 0 <= i <= k implies
        acted(#[trigger] s.push(x)[i], s.push(x)[i+1], primitive(w[i], false)) && s.push(x)[i].a.n == n by {
        if i < k { assert(s[i] == s.push(x)[i]); }
    }
}

proof fn uncompute(w: Seq<Pulse>, s: Seq<Frame>, y: Frame, b: Frame, m: Mask, h: Mask, k: int, p: Signed, r: MeasurementResult)
    requires
        0 <= k < w.len(), trace(w, s, w.len() as int, y.a.n),
        acted(y, b, primitive(w[k], true)), fits(m, y.a.n), fits(h, y.a.n), p.0.len() == y.a.n,
        instrument(s[k+1].a, y.a, m, h, walk(w, p, k+1), r),
    ensures instrument(s[k].a, b.a, m, h, walk(w, p, k), r),
{
    gather::size(w, p, k);
    assert(acted(s[k], s[k+1], primitive(w[k], false)));
    around(s[k], s[k+1], y, b, m, h, walk(w, p, k), w[k], r);
}
} // verus!
