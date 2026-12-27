// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Compare amplitudes with physical Pauli insertions at every cut.
//! Keep the crossing phase in the proof, even though only the binary
//! label is needed by the executable compiler.
use super::*;

verus! {

pub(super) open spec fn linked(f: Ket, h: Ket, e: Signed) -> bool {
    forall|x: Bits| x.len() == e.0.len() ==> #[trigger] h(basis_flip(e, x)) == turn(factor(e, x), f(x))
}

pub(super) open spec fn related(f: Ket, h: Ket, p: Label) -> bool {
    exists|d: Phase| #[trigger] linked(f, h, (p, d))
}

pub(super) proof fn initial(f: Ket, n: int)
    requires n >= 0,
    ensures related(f, f, target(n, n)),
{
    let e = z_at(n, n, false);
    assert forall|x: Bits| x.len() == n implies #[trigger] f(basis_flip(e, x)) == turn(factor(e, x), f(x)) by {
        ket::diagonal(n, n, false, x, n);
    }
    assert(linked(f, f, e));
}

spec fn front(p: Label, x: Bits) -> Bits {
    Seq::new(x.len(), |i:int| x[i] != p[i].x)
}

proof fn total(f: Ket, h: Ket, e: Signed, x: Bits)
    requires linked(f, h, e), x.len() <= e.0.len(),
    ensures sum(f, e.0.len() as int, x) == sum(h, e.0.len() as int, front(e.0, x)),
    decreases e.0.len()-x.len(),
{
    let y = front(e.0, x);
    if x.len() == e.0.len() {
        assert(y =~= basis_flip(e, x));
        mass::invariant(factor(e, x), f(x));
    } else {
        let b = e.0[x.len() as int].x;
        assert(front(e.0, x.push(false)) =~= y.push(b));
        assert(front(e.0, x.push(true)) =~= y.push(!b));
        total(f, h, e, x.push(false));
        total(f, h, e, x.push(true));
        if b {}
    }
}

pub(super) proof fn weight_eq(f: Ket, h: Ket, p: Label)
    requires related(f, h, p),
    ensures norm(f, p.len() as int) == norm(h, p.len() as int),
{
    let d = choose|d: Phase| #[trigger] linked(f, h, (p, d));
    total(f, h, (p, d), seq![]);
    assert(front(p, seq![]) =~= Seq::<bool>::empty());
}

pub(super) open spec fn pulse(f: Ket, u: PulseOp, a: QubitId) -> Ket {
    match u {
        PulseOp::Open => on(f, a.0 as int, Op::H(false)),
        PulseOp::Close => on(f, a.0 as int, Op::H(true)),
        _ => apply(f, unit(u, a)),
    }
}

proof fn monomial(f: Ket, h: Ket, p: Label, g: Gate)
    requires related(f, h, p), !(g is H), legal(g, p.len() as int),
    ensures related(apply(f, g), apply(h, g), act(g, p)),
{
    let d = choose|d: Phase| #[trigger] linked(f, h, (p, d));
    let e = (p, d);
    let t = mono::moved(g, e);
    let v = apply(h, g);
    assert forall|y: Bits| y.len() == p.len() implies
        #[trigger] v(basis_flip(t, y)) == turn(factor(t, y), apply(f, g)(y)) by {
        mono::inverse_at(g, y);
        let x = perm(g, y);
        mono::column(g, e, x);
        mono::inverse_at(g, basis_flip(e, x));
        assert(h(basis_flip(e, x)) == turn(factor(e, x), f(x)));
        ket::turns(coeff(g, basis_flip(e, x)), factor(e, x), f(x));
        ket::turns(factor(t, y), coeff(g, x), f(x));
    }
    assert(linked(apply(f, g), v, t));
}

proof fn rotate(f: Ket, h: Ket, p: Label, a: QubitId, dg: bool)
    requires related(f, h, p), a.0 < p.len(),
    ensures related(on(f, a.0 as int, Op::H(dg)), on(h, a.0 as int, Op::H(dg)), act(Gate::H(seq![a]), p)),
{
    let d = choose|d: Phase| #[trigger] linked(f, h, (p, d));
    let e = (p, d);
    let u = Op::H(dg);
    let v = on(h, a.0 as int, u);
    let t = basis_rows::moved(e, a, u);
    assert forall|x: Bits| x.len() == p.len() implies
        #[trigger] v(basis_flip(t, x)) == turn(factor(t, x), on(f, a.0 as int, u)(x)) by {
        local::twice(x, a.0 as int);
        basis_rows::intertwine(f, h, e, a, u, x);
    }
    assert(linked(on(f, a.0 as int, u), v, t));
}

proof fn across(f: Ket, h: Ket, p: Label, a: QubitId, u: PulseOp)
    requires related(f, h, p), a.0 < p.len(), legal(unit(u, a), p.len() as int),
    ensures related(pulse(f, u, a), pulse(h, u, a), act(unit(u, a), p)),
{
    if u is Open || u is Close { rotate(f, h, p, a, u is Close); }
    else { monomial(f, h, p, unit(u, a)); }
}

pub(super) open spec fn fault(r: (Pauli, QubitId)) -> Gate {
    Gate::Pauli(r.1.0 as int, r.0 is X || r.0 is Y, r.0 is Z || r.0 is Y)
}

// A data correction acts on both sides. Conjugation changes only
// the unobserved global phase, so the effective label stays put.
pub(super) proof fn correction(f: Ket, h: Ket, p: Label, t: Terms, k: int)
    requires related(f, h, p), valid(t, p.len() as int), 0 <= k <= t.len(),
    ensures related(prepare(f, t, k), prepare(h, t, k), p),
    decreases k,
{
    if k > 0 {
        correction(f, h, p, t, k-1);
        let g = fault(t[k-1]);
        monomial(prepare(f, t, k-1), prepare(h, t, k-1), p, g);
        assert(act(g, p) =~= p);
    }
}

proof fn parity_insert(d: Phase, u: Phase, p: Label, r: (Pauli, QubitId), x: Bits, k: int)
    requires r.1.0 < p.len() == x.len(), 0 <= k <= x.len(),
    ensures parity((insert(p, r), u), x, k) ==
        (parity((p, d), x, k) !=
            (r.1.0 < k && x[r.1.0 as int] && (r.0 is Y || r.0 is Z))),
    decreases k,
{
    if k > 0 { parity_insert(d, u, p, r, x, k-1); }
}

pub(super) proof fn one_fault(f: Ket, h: Ket, p: Label, r: (Pauli, QubitId))
    requires related(f, h, p), r.1.0 < p.len(),
    ensures related(f, apply(h, fault(r)), insert(p, r)),
{
    let q = r.1.0 as int;
    let d = choose|d: Phase| #[trigger] linked(f, h, (p, d));
    let e = (p, d);
    let z = (r.0 is Y || r.0 is Z) && p[q].x;
    let t = (insert(p, r), compose((z, r.0 is Y), d));
    let g = fault(r);
    let v = apply(h, g);
    assert forall|x: Bits| x.len() == p.len() implies
        #[trigger] v(basis_flip(t, x)) == turn(factor(t, x), f(x)) by {
        let y = basis_flip(e, x);
        assert(y[q] == (x[q] != p[q].x));
        assert(perm(g, basis_flip(t, x)) =~= y);
        parity_insert(d, t.1, p, r, x, x.len() as int);
        assert(compose(coeff(g, y), factor(e, x)) == factor(t, x));
        assert(h(y) == turn(factor(e, x), f(x)));
        ket::turns(coeff(g, y), factor(e, x), f(x));
    }
    assert(linked(f, v, t));
}

proof fn insertions(f: Ket, h: Ket, p: Label, t: Terms, k: int)
    requires related(f, h, p), valid(t, p.len() as int), 0 <= k <= t.len(),
    ensures related(f, prepare(h, t, k), inject(p, t, k)), inject(p, t, k).len() == p.len(),
    decreases k,
{
    if k > 0 {
        insertions(f, h, p, t, k-1);
        one_fault(f, prepare(h, t, k-1), inject(p, t, k-1), t[k-1]);
    }
}

// Independent state-vector interpreters. The second applies each
// physical fault in place, with no reference to the compiled label.
pub(super) open spec fn clean(f: Ket, w: Circuit, a: QubitId) -> Ket
    decreases w.len(),
{
    if w.len() == 0 { f } else { pulse(clean(f, w.drop_last(), a), w.last(), a) }
}

pub(super) open spec fn physical(h: Ket, w: Circuit, a: QubitId, b: SyndromeFaults) -> Ket
    decreases w.len(),
{
    let g = if w.len() == 0 { h } else { pulse(physical(h, w.drop_last(), a, b), w.last(), a) };
    let t = slot(b, w.len() as int);
    prepare(g, t, t.len() as int)
}

proof fn execute(f: Ket, h: Ket, p: Label, w: Circuit, a: QubitId, b: SyndromeFaults, k: int)
    requires related(f, h, p), safe(w, a, p.len() as int), well_formed(b, w, p.len() as int),
        0 <= k <= w.len(),
    ensures ({
        let e = propagate(p, w, a, b, k);
        &&& e.len() == p.len()
        &&& related(clean(f, w.take(k), a), physical(h, w.take(k), a, b), e)
    }),
    decreases k,
{
    let t = slot(b, k);
    if k == 0 {
        insertions(f, h, p, t, t.len() as int);
    } else {
        execute(f, h, p, w, a, b, k-1);
        let e = propagate(p, w, a, b, k-1);
        let u = w[k-1];
        let g = clean(f, w.take(k-1), a);
        let y = physical(h, w.take(k-1), a, b);
        assert(w.take(k).drop_last() =~= w.take(k-1));
        across(g, y, e, a, u);
        insertions(pulse(g, u, a), pulse(y, u, a), act(unit(u, a), e), t, t.len() as int);
    }
}

pub(super) proof fn circuit_faults(f: Ket, h: Ket, p: Label, w: Circuit, a: QubitId, b: SyndromeFaults)
    requires related(f, h, p), safe(w, a, p.len() as int), well_formed(b, w, p.len() as int),
    ensures ({
        let e = propagate(p, w, a, b, w.len() as int);
        &&& e.len() == p.len()
        &&& related(clean(f, w, a), physical(h, w, a, b), e)
    }),
{
    execute(f, h, p, w, a, b, w.len() as int);
    assert(w.take(w.len() as int) =~= w);
}
} // verus!
