// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Separate the last operand from the actual batched trace. Each H and
//! CX layer ends in its operation. All earlier targets must be outside.
//! Unbatched operations go to exactly one side. Reject crossing gates.
use super::*;

verus! {

pub(super) struct Parts {
    pub(super) rest: Word,
    pub(super) local: Word,
    pub(super) ok: bool,
}

pub(super) open spec fn outside(w: Wires, n: int, j: int) -> bool {
    0 <= j < n && !hit(w, j)
}

pub(super) open spec fn away(w: Wires, n: int, q: Seq<QubitId>) -> bool {
    forall|i: int| 0 <= i < q.len() ==> outside(w, n, #[trigger] q[i].0 as int)
}

pub(super) open spec fn apart(w: Wires, n: int, p: Seq<Pair>) -> bool {
    forall|i: int| 0 <= i < p.len() ==> {
        let a = #[trigger] p[i];
        outside(w, n, a.0.0 as int) && outside(w, n, a.1.0 as int) && a.0 != a.1
    }
}

pub(super) open spec fn rename(w: Wires, a: QubitId) -> QubitId {
    QubitId(pos(w, a.0 as int) as usize)
}

pub(super) open spec fn append_one(w: Wires, n: int, d: Parts, e: Effect, l: Gate, a: int, b: int) -> Parts {
    if hit(w, a) && hit(w, b) {
        Parts { rest: d.rest, local: d.local.push(Effect::Unitary(l)), ok: d.ok }
    } else {
        Parts { rest: d.rest.push(e), local: d.local,
                ok: d.ok && outside(w, n, a) && outside(w, n, b) }
    }
}

pub(super) open spec fn add(w: Wires, n: int, d: Parts, e: Effect) -> Parts {
    match e {
        Effect::Unitary(Gate::H(q)) if q.len() > 0 => {
            let x = q.last();
            Parts {
                rest: plan::h(d.rest, q.drop_last()),
                local: plan::h(d.local, seq![rename(w, x)]),
                ok: d.ok && hit(w, x.0 as int) && away(w, n, q.drop_last()),
            }
        },
        Effect::Cx(p) if p.len() > 0 => {
            let (a, b) = p.last();
            Parts {
                rest: plan::cx(d.rest, p.drop_last()),
                local: plan::cx(d.local, seq![(rename(w, a), rename(w, b))]),
                ok: d.ok && hit(w, a.0 as int) && hit(w, b.0 as int) && a != b
                    && apart(w, n, p.drop_last()),
            }
        },
        Effect::Unitary(Gate::S(a, dg)) =>
            append_one(w, n, d, e, Gate::S(pos(w, a), dg), a, a),
        Effect::Unitary(Gate::Pauli(a, x, z)) =>
            append_one(w, n, d, e, Gate::Pauli(pos(w, a), x, z), a, a),
        Effect::Unitary(Gate::Cz(a, b)) if a != b =>
            append_one(w, n, d, e, Gate::Cz(pos(w, a), pos(w, b)), a, b),
        _ => Parts { rest: d.rest, local: d.local, ok: false },
    }
}

pub(super) open spec fn divide(w: Wires, n: int, t: Word) -> Parts
    decreases t.len(),
{
    if t.len() == 0 { Parts { rest: seq![], local: seq![], ok: true } }
    else { add(w, n, divide(w, n, t.drop_last()), t.last()) }
}

pub(super) proof fn push(w: Wires, n: int, t: Word, e: Effect)
    ensures divide(w, n, t.push(e)) == add(w, n, divide(w, n, t), e),
{
    assert(t.push(e).drop_last() =~= t);
}

proof fn exterior(w: Wires, a: Signed, b: Signed, c: Signed, g: Gate)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c),
        match g {
            Gate::S(q, _) | Gate::Pauli(q, _, _) => outside(w, a.0.len() as int, q),
            Gate::Cz(q, t) | Gate::Cx(q, t) =>
                outside(w, a.0.len() as int, q) && outside(w, a.0.len() as int, t),
            _ => false,
        },
    ensures
        joins(w, step(Effect::Unitary(g), a), step(Effect::Unitary(g), b), c),
        act(g, a.0).len() == a.0.len(),
{
    match g {
        Gate::S(q, _) | Gate::Pauli(q, _, _) => { assert(aligned(w, a, b, c, q)); },
        Gate::Cz(q, t) | Gate::Cx(q, t) => {
            assert(aligned(w, a, b, c, q)); assert(aligned(w, a, b, c, t));
        },
        _ => {},
    }
    let v = step(Effect::Unitary(g), a);
    assert forall|j: int| 0 <= j < v.0.len() implies
        #[trigger] aligned(w, v, step(Effect::Unitary(g), b), c, j) by {
        assert(aligned(w, a, b, c, j));
    }
}

proof fn interior(w: Wires, a: Signed, b: Signed, c: Signed, g: Gate, l: Gate)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c),
        match g {
            Gate::S(q, d) => hit(w, q) && l == Gate::S(pos(w, q), d),
            Gate::Pauli(q, x, z) => hit(w, q) && l == Gate::Pauli(pos(w, q), x, z),
            Gate::Cz(q, t) => hit(w, q) && hit(w, t) && l == Gate::Cz(pos(w, q), pos(w, t)),
            Gate::Cx(q, t) => hit(w, q) && hit(w, t) && l == Gate::Cx(pos(w, q), pos(w, t)),
            Gate::H(s) => s.len() == 1 && hit(w, s[0].0 as int)
                && l == Gate::H(seq![rename(w, s[0])]),
        },
    ensures
        joins(w, step(Effect::Unitary(g), a), b, step(Effect::Unitary(l), c)),
        act(g, a.0).len() == a.0.len(),
{
    reveal_with_fuel(hadamard::odd, 2);
    reveal_with_fuel(y_count, 2);
    match g {
        Gate::S(q, _) | Gate::Pauli(q, _, _) => { assert(aligned(w, a, b, c, q)); },
        Gate::Cz(q, t) | Gate::Cx(q, t) => {
            assert(aligned(w, a, b, c, q)); assert(aligned(w, a, b, c, t));
        },
        Gate::H(s) => {
            let q = s[0].0 as int;
            assert(aligned(w, a, b, c, q));
            assert(rename(w, s[0]).0 == pos(w, q));
        },
    }
    let v = step(Effect::Unitary(g), a);
    assert forall|j: int| 0 <= j < v.0.len() implies
        #[trigger] aligned(w, v, b, step(Effect::Unitary(l), c), j) by {
        assert(aligned(w, a, b, c, j));
    }
}

pub(super) proof fn h_last(a: Signed, q: Seq<QubitId>, k: int)
    requires 0 < k <= q.len(), q[k-1].0 < a.0.len(),
    ensures
        step(Effect::Unitary(Gate::H(q.take(k))), a) ==
            step(Effect::Unitary(Gate::H(seq![q[k-1]])),
                 step(Effect::Unitary(Gate::H(q.take(k-1))), a)),
{
    h_prefix(a.0, q, k);
    h_prefix(a.0, q, k-1);
    reveal_with_fuel(hadamard::odd, 2);
    reveal_with_fuel(y_count, 2);
    let u = Gate::H(q.take(k-1));
    let v = Gate::H(seq![q[k-1]]);
    let j = q[k-1].0 as int;
    assert(act(u, a.0)[j].x && act(u, a.0)[j].z <==> a.0[j].x && a.0[j].z);
    assert(act(Gate::H(q.take(k)), a.0) =~= act(v, act(u, a.0)));
}

proof fn h_prefix(x: Label, q: Seq<QubitId>, k: int)
    requires 0 <= k <= q.len(),
    ensures
        y_count(x, q.take(k), k) == y_count(x, q, k),
        forall|j: int| #[trigger] hadamard::odd(q.take(k), k, j) == hadamard::odd(q, k, j),
    decreases k,
{
    if k > 0 {
        h_prefix(x, q, k-1);
        h_prefix(x, q.take(k), k-1);
        assert(q.take(k).take(k-1) =~= q.take(k-1));
        assert(q.take(k)[k-1] == q[k-1]);
        assert forall|j: int| #[trigger] hadamard::odd(q.take(k), k, j) == hadamard::odd(q, k, j) by {
            let s = hadamard::odd(q.take(k-1), k-1, j);
        }
    }
}

proof fn h_away(w: Wires, a: Signed, b: Signed, c: Signed, q: Seq<QubitId>, k: int)
    requires joins(w, a, b, c), away(w, a.0.len() as int, q), 0 <= k <= q.len(),
    ensures
        y_count(a.0, q, k) == y_count(b.0, q, k),
        forall|j: int| hit(w, j) ==> !#[trigger] hadamard::odd(q, k, j),
    decreases k,
{
    if k > 0 {
        h_away(w, a, b, c, q, k-1);
        assert(aligned(w, a, b, c, q[k-1].0 as int));
        assert forall|j: int| hit(w, j) implies !#[trigger] hadamard::odd(q, k, j) by {
            assert(!hadamard::odd(q, k-1, j));
        }
    }
}

proof fn hadamards(w: Wires, a: Signed, b: Signed, c: Signed, q: Seq<QubitId>)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c), q.len() > 0,
        away(w, a.0.len() as int, q.drop_last()), hit(w, q.last().0 as int),
    ensures
        joins(w, step(Effect::Unitary(Gate::H(q)), a),
            step(Effect::Unitary(Gate::H(q.drop_last())), b),
            step(Effect::Unitary(Gate::H(seq![rename(w, q.last())])), c)),
{
    let r = q.drop_last();
    let v = step(Effect::Unitary(Gate::H(r)), a);
    let u = step(Effect::Unitary(Gate::H(r)), b);
    h_away(w, a, b, c, r, r.len() as int);
    assert forall|j: int| 0 <= j < v.0.len() implies #[trigger] aligned(w, v, u, c, j) by {
        assert(aligned(w, a, b, c, j));
        let odd = hadamard::odd(r, r.len() as int, j);
    }
    h_last(a, q, q.len() as int);
    assert(q.take(q.len() as int) =~= q);
    assert(q.take(q.len()-1) =~= r);
    interior(w, v, u, c, Gate::H(seq![q.last()]), Gate::H(seq![rename(w, q.last())]));
}

proof fn cx_away(w: Wires, a: Signed, b: Signed, c: Signed, p: Seq<Pair>, k: int)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c), apart(w, a.0.len() as int, p),
        0 <= k <= p.len(),
    ensures
        joins(w, (batch::actions(a.0, p, k), a.1), (batch::actions(b.0, p, k), b.1), c),
        batch::actions(a.0, p, k).len() == a.0.len(),
    decreases k,
{
    if k > 0 {
        cx_away(w, a, b, c, p, k-1);
        let s = (batch::actions(a.0, p, k-1), a.1);
        let t = (batch::actions(b.0, p, k-1), b.1);
        exterior(w, s, t, c, batch::gate(p, k-1));
    }
}

proof fn cx_prefix(x: Label, p: Seq<Pair>, k: int)
    requires 0 <= k < p.len(),
    ensures batch::actions(x, p.drop_last(), k) == batch::actions(x, p, k),
    decreases k,
{
    if k > 0 {
        cx_prefix(x, p, k-1);
        assert(p.drop_last()[k-1] == p[k-1]);
    }
}

proof fn cnots(w: Wires, a: Signed, b: Signed, c: Signed, p: Seq<Pair>)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c), p.len() > 0,
        apart(w, a.0.len() as int, p.drop_last()),
        hit(w, p.last().0.0 as int), hit(w, p.last().1.0 as int),
    ensures
        joins(w, step(Effect::Cx(p), a), step(Effect::Cx(p.drop_last()), b),
            step(Effect::Cx(seq![(rename(w, p.last().0), rename(w, p.last().1))]), c)),
        batch::actions(a.0, p, p.len() as int).len() == a.0.len(),
{
    let k = p.len()-1;
    let (x, y) = p.last();
    cx_away(w, a, b, c, p.drop_last(), k);
    cx_prefix(a.0, p, k);
    let s = (batch::actions(a.0, p, k), a.1);
    let t = step(Effect::Cx(p.drop_last()), b);
    let r = seq![(rename(w, x), rename(w, y))];
    interior(w, s, t, c, batch::gate(p, k), batch::gate(r, 0));
    reveal_with_fuel(batch::actions, 2);
}

proof fn one_more(w: Wires, n: int, d: Parts, e: Effect, a: Signed, b: Signed, c: Signed)
    requires
        live(w, n), add(w, n, d, e).ok, a.0.len() == n,
        joins(w, a, run(d.rest, b), run(d.local, c)),
    ensures
        step(e, a).0.len() == n,
        joins(w, step(e, a), run(add(w, n, d, e).rest, b), run(add(w, n, d, e).local, c)),
{
    hide(joins); hide(run); hide(signed); hide(act);
    let x = run(d.rest, b);
    let y = run(d.local, c);
    match e {
        Effect::Unitary(Gate::H(q)) => {
            hadamards(w, a, x, y, q);
            pushed(d.rest, Effect::Unitary(Gate::H(q.drop_last())), b);
            pushed(d.local, Effect::Unitary(Gate::H(seq![rename(w, q.last())])), c);
            reveal(act);
        },
        Effect::Cx(p) => {
            cnots(w, a, x, y, p);
            pushed(d.rest, Effect::Cx(p.drop_last()), b);
            pushed(d.local, Effect::Cx(seq![(rename(w, p.last().0), rename(w, p.last().1))]), c);
        },
        Effect::Unitary(g) => {
            let (j, l) = match g {
                Gate::S(j, f) => (j, Gate::S(pos(w, j), f)),
                Gate::Pauli(j, r, s) => (j, Gate::Pauli(pos(w, j), r, s)),
                Gate::Cz(j, k) => (j, Gate::Cz(pos(w, j), pos(w, k))),
                _ => { assert(false); (0int, g) },
            };
            if hit(w, j) {
                interior(w, a, x, y, g, l);
                pushed(d.local, Effect::Unitary(l), c);
            } else {
                exterior(w, a, x, y, g);
                pushed(d.rest, e, b);
            }
        },
        _ => { assert(false); },
    }
}

pub(super) proof fn factor(w: Wires, n: int, t: Word, a: Signed, b: Signed, c: Signed)
    requires live(w, n), a.0.len() == n, joins(w, a, b, c), divide(w, n, t).ok,
    ensures
        run(t, a).0.len() == n,
        joins(w, run(t, a), run(divide(w, n, t).rest, b), run(divide(w, n, t).local, c)),
    decreases t.len(),
{
    hide(joins);
    if t.len() > 0 {
        let s = t.drop_last();
        factor(w, n, s, a, b, c);
        one_more(w, n, divide(w, n, s), t.last(), run(s, a), b, c);
        pushed(s, t.last(), a);
        assert(s.push(t.last()) =~= t);
    }
}

} // verus!
