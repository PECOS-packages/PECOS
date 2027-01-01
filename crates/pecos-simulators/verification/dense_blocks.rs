// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Every checked plan separates into one copy of its local word per
//! operand. Prove this for the whole catalog, including empty batches.
use super::*;
use split::{away, apart, rename, push};

verus! {

type Sites = Seq<QubitId>;
type Pairs = Seq<Pair>;

spec fn peel(w: Wires, n: int, q: Sites) -> bool {
    q.len() > 0 && away(w, n, q.drop_last()) && hit(w, q.last().0 as int)
}

spec fn both(w: Wires, n: int, p: Pairs) -> bool {
    &&& p.len() > 0
    &&& apart(w, n, p.drop_last())
    &&& hit(w, p.last().0.0 as int)
    &&& hit(w, p.last().1.0 as int)
    &&& p.last().0 != p.last().1
}

proof fn prefix_single(w: Wires, n: int, q: Sites, t: Word, op: Kind)
    requires away(w, n, q), !(op is Cz),
    ensures divide(w, n, plan::single(t, q, op)) == (Parts {
        rest: plan::single(divide(w, n, t).rest, q, op),
        ..divide(w, n, t)
    }),
    decreases q.len(),
{
    if q.len() == 0 {
        assert(plan::single(t, q, op) =~= t);
        assert(plan::single(divide(w, n, t).rest, q, op) =~= divide(w, n, t).rest);
    } else {
        let k = q.len()-1;
        let j = q[k].0 as int;
        let e = Effect::Unitary(gate(op, j, j));
        let r = q.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies
            split::outside(w, n, #[trigger] r[i].0 as int) by { assert(r[i] == q[i]); }
        prefix_single(w, n, r, t, op);
        let b = divide(w, n, t).rest;
        assert(plan::single(t, q, op) =~= plan::single(t, r, op).push(e));
        assert(plan::single(b, q, op) =~= plan::single(b, r, op).push(e));
        push(w, n, plan::single(t, r, op), e);
    }
}

proof fn prefix_cz(w: Wires, n: int, p: Pairs, t: Word)
    requires apart(w, n, p),
    ensures divide(w, n, plan::cz(t, p)) == (Parts {
        rest: plan::cz(divide(w, n, t).rest, p),
        ..divide(w, n, t)
    }),
    decreases p.len(),
{
    let b = divide(w, n, t).rest;
    if p.len() == 0 {
        assert(plan::cz(t, p) =~= t);
        assert(plan::cz(b, p) =~= b);
    } else {
        let a = p[p.len()-1];
        let e = Effect::Unitary(Gate::Cz(a.0.0 as int, a.1.0 as int));
        let r = p.drop_last();
        assert forall|i: int| 0 <= i < r.len() implies {
            let x = #[trigger] r[i];
            split::outside(w, n, x.0.0 as int) && split::outside(w, n, x.1.0 as int) && x.0 != x.1
        } by { assert(r[i] == p[i]); }
        prefix_cz(w, n, r, t);
        assert(plan::cz(t, p) =~= plan::cz(t, r).push(e));
        assert(plan::cz(b, p) =~= plan::cz(b, r).push(e));
        push(w, n, plan::cz(t, r), e);
    }
}

proof fn site_rules(w: Wires, n: int, q: Sites, s: Sites)
    requires peel(w, n, q), s == seq![rename(w, q.last())],
    ensures
        forall|t: Word| #[trigger] divide(w, n, plan::h(t, q)) == (Parts {
            rest: plan::h(divide(w, n, t).rest, q.drop_last()),
            local: plan::h(divide(w, n, t).local, s), ok: divide(w, n, t).ok }),
        forall|t: Word, op: Kind| !(op is Cz) ==> #[trigger] divide(w, n, plan::single(t, q, op)) == (Parts {
            rest: plan::single(divide(w, n, t).rest, q.drop_last(), op),
            local: plan::single(divide(w, n, t).local, s, op), ok: divide(w, n, t).ok }),
{
    hide(divide);
    assert forall|t: Word| #[trigger] divide(w, n, plan::h(t, q)) == (Parts {
        rest: plan::h(divide(w, n, t).rest, q.drop_last()),
        local: plan::h(divide(w, n, t).local, s), ok: divide(w, n, t).ok }) by {
        push(w, n, t, Effect::Unitary(Gate::H(q)));
    }
    assert forall|t: Word, op: Kind| !(op is Cz) implies #[trigger] divide(w, n, plan::single(t, q, op)) == (Parts {
        rest: plan::single(divide(w, n, t).rest, q.drop_last(), op),
        local: plan::single(divide(w, n, t).local, s, op), ok: divide(w, n, t).ok }) by {
        let d = divide(w, n, t);
        let u = plan::single(t, q.drop_last(), op);
        let x = q.last().0 as int;
        let e = Effect::Unitary(gate(op, x, x));
        prefix_single(w, n, q.drop_last(), t, op);
        assert(plan::single(t, q, op) =~= u.push(e));
        push(w, n, u, e);
        let j = pos(w, x);
        assert(0 <= j <= 1);
        assert(plan::single(d.local, s, op) =~= d.local.push(Effect::Unitary(gate(op, j, j))));
    }
}

proof fn pair_rules(w: Wires, n: int, p: Pairs, s: Pairs)
    requires both(w, n, p), s == seq![(rename(w, p.last().0), rename(w, p.last().1))],
    ensures
        forall|t: Word| #[trigger] divide(w, n, plan::cx(t, p)) == (Parts {
            rest: plan::cx(divide(w, n, t).rest, p.drop_last()),
            local: plan::cx(divide(w, n, t).local, s), ok: divide(w, n, t).ok }),
        forall|t: Word| #[trigger] divide(w, n, plan::cz(t, p)) == (Parts {
            rest: plan::cz(divide(w, n, t).rest, p.drop_last()),
            local: plan::cz(divide(w, n, t).local, s), ok: divide(w, n, t).ok }),
{
    hide(divide);
    assert forall|t: Word| #[trigger] divide(w, n, plan::cx(t, p)) == (Parts {
        rest: plan::cx(divide(w, n, t).rest, p.drop_last()),
        local: plan::cx(divide(w, n, t).local, s), ok: divide(w, n, t).ok }) by {
        push(w, n, t, Effect::Cx(p));
    }
    assert forall|t: Word| #[trigger] divide(w, n, plan::cz(t, p)) == (Parts {
        rest: plan::cz(divide(w, n, t).rest, p.drop_last()),
        local: plan::cz(divide(w, n, t).local, s), ok: divide(w, n, t).ok }) by {
        let d = divide(w, n, t);
        let u = plan::cz(t, p.drop_last());
        let (a, b) = p.last();
        let e = Effect::Unitary(Gate::Cz(a.0 as int, b.0 as int));
        prefix_cz(w, n, p.drop_last(), t);
        assert(plan::cz(t, p) =~= u.push(e));
        push(w, n, u, e);
        let x = pos(w, a.0 as int);
        let y = pos(w, b.0 as int);
        assert(0 <= x <= 1 && 0 <= y <= 1);
        assert(plan::cz(d.local, s) =~= d.local.push(Effect::Unitary(Gate::Cz(x, y))));
    }
}

proof fn halves(w: Wires, n: int, p: Pairs, right: bool)
    requires both(w, n, p),
    ensures
        peel(w, n, plan::half(p, right)),
        plan::half(p, right).drop_last() == plan::half(p.drop_last(), right),
{
    let r = plan::half(p, right);
    assert(r.drop_last() =~= plan::half(p.drop_last(), right));
    assert forall|i: int| 0 <= i < r.drop_last().len() implies
        split::outside(w, n, #[trigger] r.drop_last()[i].0 as int) by {
        let a = p.drop_last()[i];
    }
}

proof fn reverse(w: Wires, n: int, p: Pairs)
    requires both(w, n, p),
    ensures
        both(w, n, plan::reversed(p)),
        plan::reversed(p).drop_last() == plan::reversed(p.drop_last()),
{
    let r = plan::reversed(p).drop_last();
    assert(r =~= plan::reversed(p.drop_last()));
    assert forall|i: int| 0 <= i < r.len() implies {
        let x = #[trigger] r[i];
        split::outside(w, n, x.0.0 as int) && split::outside(w, n, x.1.0 as int) && x.0 != x.1
    } by { let a = p.drop_last()[i]; }
}

proof fn no_targets()
    ensures
        forall|t: Word| idle(t) ==> #[trigger] idle(plan::cx(t, seq![])),
        forall|t: Word| idle(t) ==> #[trigger] idle(plan::h(t, seq![])),
        forall|t: Word| #[trigger] plan::cz(t, seq![]) == t,
        forall|t: Word, op: Kind| #[trigger] plan::single(t, seq![], op) == t,
{
    assert forall|t: Word| idle(t) implies #[trigger] idle(plan::cx(t, seq![])) by {
        let u = plan::cx(t, seq![]);
        assert forall|j: int| 0 <= j < u.len() implies {
            let e = #[trigger] u[j];
            e == Effect::Unitary(Gate::H(seq![])) || e == Effect::Cx(seq![])
        } by { if j < t.len() { assert(u[j] == t[j]); } }
    }
    assert forall|t: Word| idle(t) implies #[trigger] idle(plan::h(t, seq![])) by {
        let u = plan::h(t, seq![]);
        assert forall|j: int| 0 <= j < u.len() implies {
            let e = #[trigger] u[j];
            e == Effect::Unitary(Gate::H(seq![])) || e == Effect::Cx(seq![])
        } by { if j < t.len() { assert(u[j] == t[j]); } }
    }
    assert forall|t: Word| #[trigger] plan::cz(t, seq![]) == t by {
        assert(plan::cz(t, seq![]) =~= t);
    }
    assert forall|t: Word, op: Kind| #[trigger] plan::single(t, seq![], op) == t by {
        assert(plan::single(t, seq![], op) =~= t);
    }
}

proof fn start(w: Wires, n: int)
    ensures divide(w, n, seq![]) == (Parts { rest: seq![], local: seq![], ok: true }),
{}

} // verus!

macro_rules! catalog {
    (single { $($s:ident $one:ident $a:tt $b:tt)* }
     pair { $($p:ident $two:ident $c:tt $d:tt)* }) => {
        layers!([$($one)* default_x default_y default_z default_szdg] [$($two)* default_cz]);
    };
}

macro_rules! layers {
    ([$($one:ident)*] [$($two:ident)*]) => {
        verus! {
        proof fn zero()
            ensures
                $(idle(plan::$one(seq![], seq![])),)*
                $(idle(plan::$two(seq![], seq![])),)*
        {
            hide(idle);
            assert(idle(seq![])) by { reveal(idle); }
            assert(plan::half(seq![], true) =~= seq![]);
            assert(plan::half(seq![], false) =~= seq![]);
            assert(plan::reversed(seq![]) =~= seq![]);
            no_targets();
        }

        proof fn one_layer(n: int, q: Sites, w: Wires)
            requires q.len() > 0, peel(w, n, q), w == singles(q).last(),
            ensures
                $(divide(w, n, plan::$one(seq![], q)) == (Parts {
                    rest: plan::$one(seq![], q.drop_last()),
                    local: plan::$one(seq![], seq![QubitId(0)]), ok: true }),)*
        {
            hide(divide);
            start(w, n);
            site_rules(w, n, q, seq![QubitId(0)]);
        }

        proof fn two_layer(n: int, p: Pairs, w: Wires)
            requires p.len() > 0, both(w, n, p), w == pairs(p).last(),
            ensures
                $(divide(w, n, plan::$two(seq![], p)) == (Parts {
                    rest: plan::$two(seq![], p.drop_last()),
                    local: plan::$two(seq![], seq![(QubitId(0), QubitId(1))]), ok: true }),)*
        {
            hide(divide);
            start(w, n);
            let s = seq![(QubitId(0), QubitId(1))];
            let r = plan::reversed(p);
            halves(w, n, p, true);
            halves(w, n, p, false);
            reverse(w, n, p);
            assert(plan::half(s, true) =~= seq![QubitId(1)]);
            assert(plan::half(s, false) =~= seq![QubitId(0)]);
            assert(plan::reversed(s) =~= seq![(QubitId(1), QubitId(0))]);
            pair_rules(w, n, p, s);
            pair_rules(w, n, r, plan::reversed(s));
            site_rules(w, n, plan::half(p, true), plan::half(s, true));
            site_rules(w, n, plan::half(p, false), plan::half(s, false));
        }

        pub(super) proof fn one(n: int, q: Sites)
            requires valid(n, singles(q)),
            ensures
                $(factors(n, plan::$one(seq![], q), singles(q), plan::$one(seq![], seq![QubitId(0)])),)*
            decreases q.len(),
        {
            hide(divide); hide(idle);
            if q.len() == 0 {
                assert(q =~= seq![]);
                zero();
            } else {
                let l = singles(q);
                let w = l.last();
                let r = q.drop_last();
                assert(singles(r) =~= l.drop_last());
                one(n, r);
                assert forall|j: int| 0 <= j < r.len() implies
                    split::outside(w, n, #[trigger] r[j].0 as int) by {
                    assert(l[j] == singles(r)[j]);
                    assert(live(l[j], n)) by { member(n, l, j); }
                }
                one_layer(n, q, w);
            }
        }

        pub(super) proof fn two(n: int, p: Pairs)
            requires valid(n, pairs(p)),
            ensures
                $(factors(n, plan::$two(seq![], p), pairs(p),
                    plan::$two(seq![], seq![(QubitId(0), QubitId(1))])),)*
            decreases p.len(),
        {
            hide(divide); hide(idle);
            if p.len() == 0 {
                assert(p =~= seq![]);
                zero();
            } else {
                let l = pairs(p);
                let w = l.last();
                let r = p.drop_last();
                assert(pairs(r) =~= l.drop_last());
                two(n, r);
                assert forall|j: int| 0 <= j < r.len() implies {
                    let x = #[trigger] r[j];
                    split::outside(w, n, x.0.0 as int) && split::outside(w, n, x.1.0 as int) && x.0 != x.1
                } by {
                    assert(l[j] == pairs(r)[j]);
                    member(n, l, j);
                }
                two_layer(n, p, w);
            }
        }
        } // verus!
    };
}

clifford_matrices!(catalog);
