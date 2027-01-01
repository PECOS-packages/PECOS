// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Independent chronological semantics. Start from a basis ket and
//! apply the sparse rows of the primitive gates, in execution order,
//! without using the disjoint layout or any tableau operations.
use super::*;
use amp::{entry, Index};

verus! {

pub(super) struct Wave {
    pub(super) at: spec_fn(Bits) -> Gaussian,
    pub(super) k: int,
}

// A primitive has at most two nonzero terms per output amplitude.
// Only H has a second term, and it contributes one sqrt(2) denominator.
spec fn source(g: Gate, r: Bits, second: bool) -> Bits {
    match g {
        Gate::H(q) => r.update(q[0].0 as int, second),
        Gate::Pauli(j, x, _) => r.update(j, r[j] != x),
        Gate::Cx(j, k) => r.update(k, r[k] != r[j]),
        _ => r,
    }
}

spec fn weight_of(g: Gate, r: Bits, second: bool) -> Gaussian {
    if second && !(g is H) { (0, 0) } else {
        match g {
            Gate::H(q) => if second && r[q[0].0 as int] { (-1, 0) } else { (1, 0) },
            Gate::Pauli(j, true, true) => if r[j] { (0, 1) } else { (0, -1) },
            Gate::Pauli(j, false, true) => if r[j] { (-1, 0) } else { (1, 0) },
            Gate::S(j, dg) if r[j] => if dg { (0, -1) } else { (0, 1) },
            Gate::Cz(j, k) if r[j] && r[k] => (-1, 0),
            _ => (1, 0),
        }
    }
}

spec fn apply(g: Gate, a: Wave) -> Wave {
    Wave { k: a.k + if g is H { 1int } else { 0int },
        at: |r: Bits| plus(
            times(weight_of(g, r, false), (a.at)(source(g, r, false))),
            times(weight_of(g, r, true), (a.at)(source(g, r, true)))),
    }
}

spec fn hs(q: Seq<QubitId>, a: Wave) -> Wave
    decreases q.len(),
{
    if q.len() == 0 { a } else { apply(Gate::H(seq![q.last()]), hs(q.drop_last(), a)) }
}

spec fn cxs(p: Seq<Pair>, a: Wave) -> Wave
    decreases p.len(),
{
    if p.len() == 0 { a } else { apply(batch::gate(p, p.len()-1), cxs(p.drop_last(), a)) }
}

spec fn advance(e: Effect, a: Wave) -> Wave {
    match e {
        Effect::Unitary(Gate::H(q)) => hs(q, a),
        Effect::Cx(p) => cxs(p, a),
        Effect::Unitary(g) => apply(g, a),
        // The unitary trace proof excludes both Start and Read.
        _ => Wave { k: 0, at: |_r: Bits| (0int, 0int) },
    }
}

pub(super) closed spec fn ket(t: Word, x: Bits) -> Wave
    decreases t.len(),
{
    if t.len() == 0 {
        Wave { k: 0, at: |r: Bits| if r == x { (1int, 0int) } else { (0int, 0int) } }
    } else { advance(t.last(), ket(t.drop_last(), x)) }
}

spec fn bits(i: Index) -> Bits { seq![i.0, i.1] }
spec fn key(r: Bits) -> Index { (r[0], r[1]) }

spec fn singleton(g: Gate) -> Effect {
    match g {
        Gate::Cx(a, b) => Effect::Cx(seq![(QubitId(a as usize), QubitId(b as usize))]),
        _ => Effect::Unitary(g),
    }
}

spec fn row_action(g: Gate, i: Index, v: Vector) -> Gaussian {
    let r = bits(i);
    plus(times(weight_of(g, r, false), amp::get(v, key(source(g, r, false)))),
        times(weight_of(g, r, true), amp::get(v, key(source(g, r, true)))))
}

spec fn atomic(g: Gate, n: int) -> bool {
    legal(g, n) && match g { Gate::H(q) => q.len() == 1, _ => true }
}

spec fn sum(a: Vector, b: Vector) -> Vector {
    (plus(a.0, b.0), plus(a.1, b.1), plus(a.2, b.2), plus(a.3, b.3))
}

proof fn distribute(a: Gaussian, b: Gaussian, c: Gaussian)
    ensures times(plus(a, b), c) == plus(times(a, c), times(b, c)),
{
    arithmetic(a.0, b.0, c.0); arithmetic(a.1, b.1, c.0);
    arithmetic(a.0, b.0, c.1); arithmetic(a.1, b.1, c.1);
}

proof fn linear(a: Vector, b: Vector, v: Vector)
    ensures dot(sum(a, b), v) == plus(dot(a, v), dot(b, v)),
{
    hide(times);
    distribute(a.0, b.0, v.0); distribute(a.1, b.1, v.1);
    distribute(a.2, b.2, v.2); distribute(a.3, b.3, v.3);
}

proof fn row_action_correct(g: Gate, i: Index, v: Vector)
    requires atomic(g, 2), primitive(singleton(g)).is_some(),
    ensures
        row_action(g, i, v) == dot(amp::vector(primitive(singleton(g)).unwrap().m, i), v),
        primitive(singleton(g)).unwrap().k == if g is H { 1int } else { 0int },
{
    hide(dot); hide(times);
    let r = bits(i);
    assert(r[0] == i.0 && r[1] == i.1);
    let a = source(g, r, false);
    let b = source(g, r, true);
    assert(a.len() == 2 && b.len() == 2);
    assert(key(a) == (a[0], a[1]));
    assert(key(b) == (b[0], b[1]));
    match g {
        Gate::Cx(a, b) => {
            if a == 0 {
                assert(key(source(g, r, false)) == (i.0, i.1 != i.0));
                assert(singleton(g) == Effect::Cx(seq![(QubitId(0), QubitId(1))]));
            } else {
                assert(key(source(g, r, false)) == (i.0 != i.1, i.1));
                assert(seq![(QubitId(0), QubitId(1))][0] != seq![(QubitId(1), QubitId(0))][0]);
                assert(singleton(g) == Effect::Cx(seq![(QubitId(1), QubitId(0))]));
            }
        },
        Gate::H(q) => {
            assert(0 <= q[0].0 < 2);
            assert(key(a) == if q[0].0 == 0 { (false, i.1) } else { (i.0, false) });
            assert(key(b) == if q[0].0 == 0 { (true, i.1) } else { (i.0, true) });
        },
        Gate::Pauli(j, x, z) => {
            assert(key(a) == if j == 0 { (i.0 != x, i.1) } else { (i.0, i.1 != x) });
        },
        _ => {},
    }
    let v0 = amp::spike(key(a), weight_of(g, r, false));
    let v1 = amp::spike(key(b), weight_of(g, r, true));
    assert(amp::vector(primitive(singleton(g)).unwrap().m, i) == sum(v0, v1));
    amp::pick(v, key(a), weight_of(g, r, false));
    amp::pick(v, key(b), weight_of(g, r, true));
    linear(v0, v1, v);
}

// When the selected operand has been removed its wires carry I.
// Restore their input bits before looking up the residual amplitude.
pub(super) open spec fn clear(w: Wires, x: Bits, r: Bits) -> Bits {
    Seq::new(x.len(), |j: int| if hit(w, j) { x[j] } else { r[j] })
}

spec fn at(w: Wires, x: Bits, a: Wave, b: Wave, m: Scaled, r: Bits) -> bool {
    (a.at)(r) == times((b.at)(clear(w, x, r)), entry(m.m, index(w, r), index(w, x)))
}

// The whole column factors into the residual column and one local
// matrix column, with a common exponent for all row indices.
spec fn linked(w: Wires, x: Bits, a: Wave, b: Wave, m: Scaled) -> bool {
    &&& a.k == b.k + m.k
    &&& forall|r: Bits| r.len() == x.len() ==> #[trigger] at(w, x, a, b, m, r)
}

spec fn external(w: Wires, g: Gate) -> bool {
    match g {
        Gate::H(q) => !hit(w, q[0].0 as int),
        Gate::Pauli(j,..) | Gate::S(j, _) => !hit(w, j),
        Gate::Cx(j, k) | Gate::Cz(j, k) => !hit(w, j) && !hit(w, k),
    }
}

spec fn local(w: Wires, g: Gate, l: Gate) -> bool {
    match g {
        Gate::H(q) => hit(w, q[0].0 as int) && l == Gate::H(seq![split::rename(w, q[0])]),
        Gate::S(j, d) => hit(w, j) && l == Gate::S(pos(w, j), d),
        Gate::Pauli(j, a, b) => hit(w, j) && l == Gate::Pauli(pos(w, j), a, b),
        Gate::Cx(j, k) => hit(w, j) && hit(w, k) && l == Gate::Cx(pos(w, j), pos(w, k)),
        Gate::Cz(j, k) => hit(w, j) && hit(w, k) && l == Gate::Cz(pos(w, j), pos(w, k)),
    }
}

proof fn collect(a: Gaussian, b: Gaussian, c: Gaussian, d: Gaussian, f: Gaussian)
    ensures
        plus(times(a, times(c, f)), times(b, times(d, f))) == times(plus(times(a, c), times(b, d)), f),
        plus(times(a, times(f, c)), times(b, times(f, d))) == times(f, plus(times(a, c), times(b, d))),
{
    hide(times);
    associate(a, c, f);
    associate(b, d, f);
    distribute(times(a, c), times(b, d), f);
    commute(f, c); commute(f, d);
    commute(f, plus(times(a, c), times(b, d)));
}

proof fn out_term(w: Wires, x: Bits, g: Gate, r: Bits, second: bool)
    requires live(w, x.len() as int), r.len() == x.len(), atomic(g, r.len() as int), external(w, g),
    ensures
        source(g, r, second).len() == r.len(),
        index(w, source(g, r, second)) == index(w, r),
        clear(w, x, source(g, r, second)) == source(g, clear(w, x, r), second),
        weight_of(g, r, second) == weight_of(g, clear(w, x, r), second),
{
    match g {
        Gate::H(q) => { assert(q[0].0 < r.len()); },
        _ => {},
    }
    assert(clear(w, x, source(g, r, second)) =~= source(g, clear(w, x, r), second));
}

proof fn outside_step(w: Wires, x: Bits, a: Wave, b: Wave, m: Scaled, g: Gate)
    requires live(w, x.len() as int), linked(w, x, a, b, m), atomic(g, x.len() as int), external(w, g),
    ensures linked(w, x, apply(g, a), apply(g, b), m),
{
    hide(times); hide(plus); hide(source); hide(weight_of); hide(entry);
    assert forall|r: Bits| r.len() == x.len() implies
        #[trigger] at(w, x, apply(g, a), apply(g, b), m, r) by {
        out_term(w, x, g, r, false);
        out_term(w, x, g, r, true);
        assert(at(w, x, a, b, m, source(g, r, false)));
        assert(at(w, x, a, b, m, source(g, r, true)));
        collect(weight_of(g, r, false), weight_of(g, r, true),
            (b.at)(source(g, clear(w, x, r), false)), (b.at)(source(g, clear(w, x, r), true)),
            entry(m.m, index(w, r), index(w, x)));
    }
}

proof fn in_term(w: Wires, x: Bits, g: Gate, l: Gate, r: Bits, second: bool)
    requires live(w, x.len() as int), r.len() == x.len(), atomic(g, r.len() as int), local(w, g, l),
    ensures
        source(g, r, second).len() == r.len(), atomic(l, 2),
        index(w, source(g, r, second)) == key(source(l, bits(index(w, r)), second)),
        clear(w, x, source(g, r, second)) == clear(w, x, r),
        weight_of(g, r, second) == weight_of(l, bits(index(w, r)), second),
{
    match g {
        Gate::H(q) => {
            assert(q[0].0 < r.len());
            assert(split::rename(w, q[0]).0 == pos(w, q[0].0 as int));
        },
        _ => {},
    }
    assert(clear(w, x, source(g, r, second)) =~= clear(w, x, r));
}

proof fn inside_step(w: Wires, x: Bits, a: Wave, b: Wave, m: Scaled, g: Gate, l: Gate)
    requires
        live(w, x.len() as int), linked(w, x, a, b, m), atomic(g, x.len() as int), local(w, g, l),
        primitive(singleton(l)).is_some(),
    ensures linked(w, x, apply(g, a), b, mul(primitive(singleton(l)).unwrap(), m)),
{
    hide(times); hide(plus); hide(source); hide(weight_of); hide(entry);
    hide(primitive); hide(dot); hide(singleton); hide(amp::vector); hide(transpose);
    let u = primitive(singleton(l)).unwrap();
    let j = index(w, x);
    let v = amp::vector(transpose(m.m), j);
    in_term(w, x, g, l, x, false);
    row_action_correct(l, j, v);
    assert forall|r: Bits| r.len() == x.len() implies
        #[trigger] at(w, x, apply(g, a), b, mul(u, m), r) by {
        let i = index(w, r);
        in_term(w, x, g, l, r, false);
        in_term(w, x, g, l, r, true);
        assert(at(w, x, a, b, m, source(g, r, false)));
        assert(at(w, x, a, b, m, source(g, r, true)));
        let s = index(w, source(g, r, false));
        let t = index(w, source(g, r, true));
        amp::multiply(u, m, i, j);
        amp::column(m.m, s, j);
        amp::column(m.m, t, j);
        row_action_correct(l, i, v);
        collect(weight_of(g, r, false), weight_of(g, r, true),
            entry(m.m, s, j), entry(m.m, t, j), (b.at)(clear(w, x, r)));
    }
}

proof fn layers(w: Wires, x: Bits, a: Wave, b: Wave, m: Scaled, q: Seq<QubitId>, p: Seq<Pair>)
    requires
        live(w, x.len() as int), linked(w, x, a, b, m),
        split::away(w, x.len() as int, q), split::apart(w, x.len() as int, p),
    ensures linked(w, x, hs(q, a), hs(q, b), m), linked(w, x, cxs(p, a), cxs(p, b), m),
    decreases q.len()+p.len(),
{
    hide(linked);
    if q.len() > 0 {
        let r = q.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies
            split::outside(w, x.len() as int, #[trigger] r[i].0 as int) by { assert(r[i] == q[i]); }
        layers(w, x, a, b, m, r, seq![]);
        let s = seq![q.last()];
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i].0 < x.len() by {
            assert(i == 0);
        }
        outside_step(w, x, hs(r, a), hs(r, b), m, Gate::H(s));
    }
    if p.len() > 0 {
        let r = p.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies {
            let v = #[trigger] r[i];
            split::outside(w, x.len() as int, v.0.0 as int) &&
                split::outside(w, x.len() as int, v.1.0 as int) && v.0 != v.1
        } by { assert(r[i] == p[i]); }
        layers(w, x, a, b, m, seq![], r);
        outside_step(w, x, cxs(r, a), cxs(r, b), m, batch::gate(p, p.len()-1));
    }
}

spec fn eval(t: Word) -> Option<Scaled> { evaluate(t, t.len() as int) }

proof fn eval_prefix(t: Word, k: int)
    requires 0 <= k <= t.len(),
    ensures eval(t.take(k)) == evaluate(t, k),
    decreases k,
{
    hide(mul); hide(primitive);
    if k > 0 {
        eval_prefix(t, k-1);
        eval_prefix(t.take(k), k-1);
        assert(t.take(k).take(k-1) =~= t.take(k-1));
        assert(t.take(k)[k-1] == t[k-1]);
    }
}

proof fn eval_push(t: Word, e: Effect)
    requires eval(t.push(e)).is_some(),
    ensures eval(t).is_some(), primitive(e).is_some(),
        eval(t.push(e)).unwrap() == mul(primitive(e).unwrap(), eval(t).unwrap()),
{
    hide(mul); hide(primitive);
    eval_prefix(t.push(e), t.len() as int);
    assert(t.push(e).take(t.len() as int) =~= t);
}

proof fn before(w: Wires, n: int, d: Parts, e: Effect)
    requires split::add(w, n, d, e).ok, eval(split::add(w, n, d, e).local).is_some(),
    ensures eval(d.local).is_some(),
{
    hide(eval);
    let s = split::add(w, n, d, e).local;
    if s != d.local {
        assert(s.len() > 0);
        assert(s == d.local.push(s.last()));
        eval_push(d.local, s.last());
    }
}

proof fn extend(t: Word, x: Bits, e: Effect)
    ensures ket(t.push(e), x) == advance(e, ket(t, x)),
{
    hide(advance);
    assert(t.push(e).drop_last() =~= t);
}

proof fn next(w: Wires, x: Bits, d: Parts, e: Effect, a: Wave)
    requires
        live(w, x.len() as int), split::add(w, x.len() as int, d, e).ok,
        eval(d.local).is_some(), eval(split::add(w, x.len() as int, d, e).local).is_some(),
        linked(w, x, a, ket(d.rest, x), eval(d.local).unwrap()),
    ensures
        linked(w, x, advance(e, a), ket(split::add(w, x.len() as int, d, e).rest, x),
            eval(split::add(w, x.len() as int, d, e).local).unwrap()),
{
    hide(linked); hide(ket); hide(eval); hide(mul); hide(primitive); hide(apply);
    let b = ket(d.rest, x);
    let m = eval(d.local).unwrap();
    match e {
        Effect::Unitary(Gate::H(q)) => {
            let r = q.drop_last();
            let s = seq![q.last()];
            let l = Gate::H(seq![split::rename(w, q.last())]);
            layers(w, x, a, b, m, r, seq![]);
            extend(d.rest, x, Effect::Unitary(Gate::H(r)));
            eval_push(d.local, singleton(l));
            assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i].0 < x.len() by {
                assert(i == 0);
            }
            inside_step(w, x, hs(r, a), hs(r, b), m, Gate::H(s), l);
        },
        Effect::Cx(p) => {
            let r = p.drop_last();
            let (i, j) = p.last();
            let l = Gate::Cx(pos(w, i.0 as int), pos(w, j.0 as int));
            layers(w, x, a, b, m, seq![], r);
            extend(d.rest, x, Effect::Cx(r));
            eval_push(d.local, singleton(l));
            inside_step(w, x, cxs(r, a), cxs(r, b), m, batch::gate(p, p.len()-1), l);
        },
        Effect::Unitary(g) => {
            if external(w, g) {
                outside_step(w, x, a, b, m, g);
                extend(d.rest, x, e);
            } else {
                let l = match g {
                    Gate::Pauli(j, y, z) => Gate::Pauli(pos(w, j), y, z),
                    Gate::S(j, f) => Gate::S(pos(w, j), f),
                    Gate::Cz(j, k) => Gate::Cz(pos(w, j), pos(w, k)),
                    _ => { assert(false); g },
                };
                eval_push(d.local, singleton(l));
                inside_step(w, x, a, b, m, g, l);
            }
        },
        _ => { assert(false); },
    }
}

proof fn base(w: Wires, x: Bits)
    requires live(w, x.len() as int),
    ensures linked(w, x, ket(seq![], x), ket(seq![], x), id()),
{
    let a = ket(seq![], x);
    assert forall|r: Bits| r.len() == x.len() implies #[trigger] at(w, x, a, a, id(), r) by {
        let i = index(w, r);
        let j = index(w, x);
        let y = clear(w, x, r);
        if i == j && y == x {
            assert forall|k: int| 0 <= k < x.len() implies #[trigger] r[k] == x[k] by {
                if !hit(w, k) { assert(y[k] == r[k]); }
            }
            assert(r =~= x);
        }
        if r == x { assert(y =~= x); }
        assert(entry(id().m, i, j) == if i == j { (1int, 0int) } else { (0int, 0int) });
    }
}

proof fn split_column(w: Wires, x: Bits, t: Word)
    requires
        live(w, x.len() as int), divide(w, x.len() as int, t).ok,
        eval(divide(w, x.len() as int, t).local).is_some(),
    ensures
        linked(w, x, ket(t, x), ket(divide(w, x.len() as int, t).rest, x),
            eval(divide(w, x.len() as int, t).local).unwrap()),
    decreases t.len(),
{
    hide(linked); hide(advance);
    if t.len() == 0 {
        assert(t =~= seq![]);
        base(w, x);
    } else {
        let s = t.drop_last();
        let n = x.len() as int;
        let d = divide(w, n, s);
        before(w, n, d, t.last());
        split_column(w, x, s);
        next(w, x, d, t.last(), ket(s, x));
    }
}

pub(super) proof fn split_entry(n: int, w: Wires, x: Bits, r: Bits, t: Word, b: Word, m: Scaled)
    requires
        live(w, n), n == x.len() == r.len(), divide(w, n, t).ok, divide(w, n, t).rest == b,
        evaluate(divide(w, n, t).local, divide(w, n, t).local.len() as int) == Some(m),
    ensures
        (ket(t, x).at)(r) == times((ket(b, x).at)(clear(w, x, r)), entry(m.m, index(w, r), index(w, x))),
        ket(t, x).k == ket(b, x).k + m.k,
{
    hide(times); hide(entry); hide(ket); hide(divide);
    split_column(w, x, t);
    assert(at(w, x, ket(t, x), ket(b, x), m, r));
}

pub(super) proof fn identity(t: Word, x: Bits)
    requires idle(t),
    ensures ket(t, x) == ket(seq![], x),
    decreases t.len(),
{
    if t.len() > 0 {
        let s = t.drop_last();
        idle_prefix(t);
        identity(s, x);
        assert(t.last() == Effect::Unitary(Gate::H(seq![])) || t.last() == Effect::Cx(seq![]));
    } else { assert(t =~= seq![]); }
}

pub(super) proof fn delta(x: Bits, r: Bits)
    ensures
        ket(seq![], x).k == 0,
        (ket(seq![], x).at)(r) == if r == x { (1int, 0int) } else { (0int, 0int) },
{}

} // verus!
