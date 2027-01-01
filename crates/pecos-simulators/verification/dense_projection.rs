// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Restrict a batch of disjoint operations to one of its operands.
//! Relabel a single site to 0 or an ordered pair to (0, 1).
use super::*;

verus! {

type Trace = Seq<Effect>;
type Sites = Seq<QubitId>;
type Pairs = Seq<Pair>;
type Wires = (int, int); // -1 in the second position for a single site

spec fn touches(w: Wires, q: int) -> bool { q == w.0 || q == w.1 }

spec fn index(w: Wires, q: int) -> int {
    if q == w.0 { 0 } else if q == w.1 { 1 } else { 2 }
}

spec fn rename(w: Wires, q: QubitId) -> QubitId {
    QubitId(index(w, q.0 as int) as usize)
}

spec fn sites(w: Wires, q: Sites, k: int) -> Sites
    decreases k,
{
    if k <= 0 { seq![] } else {
        let prev = sites(w, q, k-1);
        let a = q[k-1];
        if touches(w, a.0 as int) { prev.push(rename(w, a)) } else { prev }
    }
}

// Keep a gate touching either site. A gate connecting one of our wires
// to an outside wire retains an invalid index 2, so it cannot pass the
// comparison to a local sequence.
spec fn pairs(w: Wires, p: Pairs, k: int) -> Pairs
    decreases k,
{
    if k <= 0 { seq![] } else {
        let prev = pairs(w, p, k-1);
        let a = p[k-1];
        if touches(w, a.0.0 as int) || touches(w, a.1.0 as int) {
            prev.push((rename(w, a.0), rename(w, a.1)))
        } else { prev }
    }
}

spec fn extend(w: Wires, t: Trace, e: Effect) -> Trace {
    match e {
        Effect::Unitary(Gate::H(q)) => {
            let s = sites(w, q, q.len() as int);
            if s.len() > 0 { plan::h(t, s) } else { t }
        },
        Effect::Cx(p) => {
            let s = pairs(w, p, p.len() as int);
            if s.len() > 0 { plan::cx(t, s) } else { t }
        },
        Effect::Unitary(Gate::Pauli(q, x, z)) =>
            if touches(w, q) { t.push(Effect::Unitary(Gate::Pauli(index(w, q), x, z))) } else { t },
        Effect::Unitary(Gate::S(q, dg)) =>
            if touches(w, q) { t.push(Effect::Unitary(Gate::S(index(w, q), dg))) } else { t },
        Effect::Unitary(Gate::Cz(a, b)) =>
            if touches(w, a) || touches(w, b) {
                t.push(Effect::Unitary(Gate::Cz(index(w, a), index(w, b))))
            } else { t },
        _ => t.push(Effect::Start),
    }
}

spec fn project(w: Wires, t: Trace) -> Trace
    decreases t.len(),
{
    if t.len() == 0 { seq![] } else { extend(w, project(w, t.drop_last()), t.last()) }
}

proof fn push(w: Wires, t: Trace, e: Effect)
    ensures project(w, t.push(e)) == extend(w, project(w, t), e),
{
    assert(t.push(e).drop_last() =~= t);
}

// Locality of a one-site layer, including the two halves of a pair list.
// Index len means no hit, so the same induction covers spectators.
spec fn hit_at(w: Wires, q: Sites, i: int) -> bool {
    &&& 0 <= i <= q.len()
    &&& forall|j: int| 0 <= j < q.len() ==> #[trigger] touches(w, q[j].0 as int) == (j == i)
}

spec fn pair_at(w: Wires, p: Pairs, i: int) -> bool {
    &&& 0 <= i <= p.len()
    &&& forall|j: int| 0 <= j < p.len() ==> {
        let a = #[trigger] p[j];
        touches(w, a.0.0 as int) == (j == i) && touches(w, a.1.0 as int) == (j == i)
    }
}

proof fn site_prefix(w: Wires, q: Sites, i: int, k: int)
    requires hit_at(w, q, i), 0 <= k <= q.len(),
    ensures sites(w, q, k) == if i < k { seq![rename(w, q[i])] } else { seq![] },
    decreases k,
{
    if k > 0 { site_prefix(w, q, i, k-1); }
}

proof fn pair_prefix(w: Wires, p: Pairs, i: int, k: int)
    requires pair_at(w, p, i), 0 <= k <= p.len(),
    ensures pairs(w, p, k) == if i < k { seq![(rename(w, p[i].0), rename(w, p[i].1))] } else { seq![] },
    decreases k,
{
    if k > 0 { pair_prefix(w, p, i, k-1); }
}

proof fn single_prefix(w: Wires, t: Trace, q: Sites, i: int, k: int, op: Kind)
    requires hit_at(w, q, i), 0 <= k <= q.len(), !(op is Cz),
    ensures project(w, plan::single(t, q.take(k), op)) ==
        if i < k { plan::single(project(w, t), seq![rename(w, q[i])], op) } else { project(w, t) },
    decreases k,
{
    if k > 0 {
        single_prefix(w, t, q, i, k-1, op);
        let a = q[k-1].0 as int;
        let e = Effect::Unitary(gate(op, a, a));
        let prev = plan::single(t, q.take(k-1), op);
        assert(plan::single(t, q.take(k), op) =~= prev.push(e));
        push(w, prev, e);
        if i == k-1 {
            assert(0 <= index(w, a) <= 1);
            assert(plan::single(project(w, t), seq![rename(w, q[i])], op) =~=
                extend(w, project(w, t), e));
        }
    } else {
        assert(plan::single(t, q.take(k), op) =~= t);
    }
}

proof fn cz_prefix(w: Wires, t: Trace, p: Pairs, i: int, k: int)
    requires pair_at(w, p, i), 0 <= k <= p.len(),
    ensures project(w, plan::cz(t, p.take(k))) ==
        if i < k { plan::cz(project(w, t), seq![(rename(w, p[i].0), rename(w, p[i].1))]) } else { project(w, t) },
    decreases k,
{
    if k > 0 {
        cz_prefix(w, t, p, i, k-1);
        let e = Effect::Unitary(Gate::Cz(p[k-1].0.0 as int, p[k-1].1.0 as int));
        let prev = plan::cz(t, p.take(k-1));
        assert(plan::cz(t, p.take(k)) =~= prev.push(e));
        push(w, prev, e);
        if i == k-1 {
            assert(plan::cz(project(w, t), seq![(rename(w, p[i].0), rename(w, p[i].1))]) =~=
                extend(w, project(w, t), e));
        }
    } else {
        assert(plan::cz(t, p.take(k)) =~= t);
    }
}

// Quantify over the previous trace so these rules apply inside an
// arbitrary composition, including repeated visits to the same site.
proof fn site_rules(w: Wires, q: Sites, i: int, local: Sites)
    requires hit_at(w, q, i), i < q.len(), local == seq![rename(w, q[i])],
    ensures
        forall|t: Trace| #[trigger] project(w, plan::h(t, q)) == plan::h(project(w, t), local),
        forall|t: Trace, op: Kind| !(op is Cz) ==> #[trigger] project(w, plan::single(t, q, op))
            == plan::single(project(w, t), local, op),
{
    site_prefix(w, q, i, q.len() as int);
    assert forall|t: Trace| #[trigger] project(w, plan::h(t, q)) == plan::h(project(w, t), local) by {
        push(w, t, Effect::Unitary(Gate::H(q)));
    }
    assert(q.take(q.len() as int) =~= q);
    assert forall|t: Trace, op: Kind| !(op is Cz) implies #[trigger] project(w, plan::single(t, q, op))
        == plan::single(project(w, t), local, op) by {
        single_prefix(w, t, q, i, q.len() as int, op);
    }
}

proof fn pair_rules(w: Wires, p: Pairs, i: int, local: Pairs)
    requires pair_at(w, p, i), i < p.len(), local == seq![(rename(w, p[i].0), rename(w, p[i].1))],
    ensures
        forall|t: Trace| #[trigger] project(w, plan::cx(t, p)) == plan::cx(project(w, t), local),
        forall|t: Trace| #[trigger] project(w, plan::cz(t, p)) == plan::cz(project(w, t), local),
{
    pair_prefix(w, p, i, p.len() as int);
    assert forall|t: Trace| #[trigger] project(w, plan::cx(t, p)) == plan::cx(project(w, t), local) by {
        push(w, t, Effect::Cx(p));
    }
    assert(p.take(p.len() as int) =~= p);
    assert forall|t: Trace| #[trigger] project(w, plan::cz(t, p)) == plan::cz(project(w, t), local) by {
        cz_prefix(w, t, p, i, p.len() as int);
    }
}

spec fn ordered_pair(p: Pairs, i: int) -> Wires { (p[i].0.0 as int, p[i].1.0 as int) }
spec fn alone(q: Sites, i: int) -> Wires { (q[i].0 as int, -1int) }

proof fn halves(w: Wires, p: Pairs, i: int, right: bool)
    requires pair_at(w, p, i),
    ensures hit_at(w, plan::half(p, right), i),
{
    let q = plan::half(p, right);
    assert forall|j: int| 0 <= j < q.len() implies #[trigger] touches(w, q[j].0 as int) == (j == i) by {
        let a = p[j];
    }
}

proof fn outside_sites(w: Wires, q: Sites)
    requires hit_at(w, q, q.len() as int),
    ensures
        forall|t: Trace| #[trigger] project(w, plan::h(t, q)) == project(w, t),
        forall|t: Trace, op: Kind| !(op is Cz) ==>
            #[trigger] project(w, plan::single(t, q, op)) == project(w, t),
{
    let n = q.len() as int;
    site_prefix(w, q, n, n);
    assert forall|t: Trace| #[trigger] project(w, plan::h(t, q)) == project(w, t) by {
        push(w, t, Effect::Unitary(Gate::H(q)));
    }
    assert(q.take(n) =~= q);
    assert forall|t: Trace, op: Kind| !(op is Cz) implies
        #[trigger] project(w, plan::single(t, q, op)) == project(w, t) by {
        single_prefix(w, t, q, n, n, op);
    }
}

proof fn outside_pairs(w: Wires, p: Pairs)
    requires pair_at(w, p, p.len() as int),
    ensures
        forall|t: Trace| #[trigger] project(w, plan::cx(t, p)) == project(w, t),
        forall|t: Trace| #[trigger] project(w, plan::cz(t, p)) == project(w, t),
{
    let n = p.len() as int;
    pair_prefix(w, p, n, n);
    assert forall|t: Trace| #[trigger] project(w, plan::cx(t, p)) == project(w, t) by {
        push(w, t, Effect::Cx(p));
    }
    assert(p.take(n) =~= p);
    assert forall|t: Trace| #[trigger] project(w, plan::cz(t, p)) == project(w, t) by {
        cz_prefix(w, t, p, n, n);
    }
}

// A command appends the same word of primitives at every history offset.
proof fn append_sites(t: Trace, q: Sites)
    ensures
        forall|u: Trace| #[trigger] plan::h(t + u, q) == t + plan::h(u, q),
        forall|u: Trace, op: Kind| #[trigger] plan::single(t + u, q, op) == t + plan::single(u, q, op),
{
    assert forall|u: Trace| #[trigger] plan::h(t + u, q) == t + plan::h(u, q) by {
        assert(plan::h(t + u, q) =~= t + plan::h(u, q));
    }
    assert forall|u: Trace, op: Kind| #[trigger] plan::single(t + u, q, op)
        == t + plan::single(u, q, op) by {
        assert(plan::single(t + u, q, op) =~= t + plan::single(u, q, op));
    }
}

proof fn append_pairs(t: Trace, p: Pairs)
    ensures
        forall|u: Trace| #[trigger] plan::cx(t + u, p) == t + plan::cx(u, p),
        forall|u: Trace| #[trigger] plan::cz(t + u, p) == t + plan::cz(u, p),
{
    assert forall|u: Trace| #[trigger] plan::cx(t + u, p) == t + plan::cx(u, p) by {
        assert(plan::cx(t + u, p) =~= t + plan::cx(u, p));
    }
    assert forall|u: Trace| #[trigger] plan::cz(t + u, p) == t + plan::cz(u, p) by {
        assert(plan::cz(t + u, p) =~= t + plan::cz(u, p));
    }
}

pub(super) open spec fn isolated(q: Sites, i: int) -> bool {
    &&& 0 <= i < q.len()
    &&& forall|j: int| 0 <= j < q.len() && j != i ==> #[trigger] q[j] != q[i]
}

pub(super) open spec fn disjoint(p: Pairs, i: int) -> bool {
    &&& 0 <= i < p.len()
    &&& p[i].0 != p[i].1
    &&& forall|j: int| 0 <= j < p.len() && j != i ==> {
        let a = #[trigger] p[j];
        a.0 != p[i].0 && a.0 != p[i].1 && a.1 != p[i].0 && a.1 != p[i].1
    }
}

pub(super) closed spec fn on_site(q: Sites, i: int, t: Trace) -> Trace {
    project(alone(q, i), t)
}

pub(super) closed spec fn on_pair(p: Pairs, i: int, t: Trace) -> Trace {
    project(ordered_pair(p, i), t)
}

proof fn suffix(t: Trace)
    ensures forall|u: Trace| #[trigger] (t + u).skip(t.len() as int) == u,
{
    assert forall|u: Trace| #[trigger] (t + u).skip(t.len() as int) == u by {
        assert((t + u).skip(t.len() as int) =~= u);
    }
}

} // verus!

// The catalog determines coverage. All the statements below hold for
// every incoming trace and every choice of an isolated site or pair.
macro_rules! lift {
    (single { $($s:ident $one:ident $a:tt $b:tt)* }
     pair { $($p:ident $two:ident $c:tt $d:tt)* }) => {
        lift_plans!([$($one)* default_x default_y default_z default_szdg] [$($two)* default_cz]);
    };
}

macro_rules! lift_plans {
    ([$($one:ident)*] [$($two:ident)*]) => {
        verus! {
        pub(super) proof fn append(t: Trace, q: Sites, p: Pairs)
            ensures
                $(plan::$one(t, q) == t + plan::$one(seq![], q),)*
                $(plan::$two(t, p) == t + plan::$two(seq![], p),)*
        {
            assert(t + seq![] =~= t);
            append_sites(t, q);
            append_sites(t, plan::half(p, false));
            append_sites(t, plan::half(p, true));
            append_pairs(t, p);
            append_pairs(t, plan::reversed(p));
        }

        // A gate exclusively on spectators would escape the projections
        // onto operands. Check every unmentioned wire separately.
        proof fn spectator(t: Trace, q: Sites, p: Pairs, x: usize)
            requires
                forall|j: int| 0 <= j < q.len() ==> #[trigger] q[j].0 != x,
                forall|j: int| 0 <= j < p.len() ==> {
                    let pair = #[trigger] p[j];
                    pair.0.0 != x && pair.1.0 != x
                },
            ensures
                $(project((x as int, -1), plan::$one(t, q)) == project((x as int, -1), t),)*
                $(project((x as int, -1), plan::$two(t, p)) == project((x as int, -1), t),)*
        {
            hide(project);
            let w = (x as int, -1int);
            let n = p.len() as int;
            let r = plan::reversed(p);
            assert forall|j: int| 0 <= j < r.len() implies {
                let a = #[trigger] r[j];
                !touches(w, a.0.0 as int) && !touches(w, a.1.0 as int)
            } by { let a = p[j]; }
            halves(w, p, n, false);
            halves(w, p, n, true);
            outside_sites(w, q);
            outside_sites(w, plan::half(p, false));
            outside_sites(w, plan::half(p, true));
            outside_pairs(w, p);
            outside_pairs(w, r);
        }

        proof fn singles(t: Trace, q: Sites, i: int)
            requires 0 <= i < q.len(), hit_at(alone(q, i), q, i),
            ensures
                $(project(alone(q, i), plan::$one(t, q)) ==
                    plan::$one(project(alone(q, i), t), seq![QubitId(0)]),)*
        {
            hide(project);
            site_rules(alone(q, i), q, i, seq![QubitId(0)]);
        }

        proof fn paired(t: Trace, p: Pairs, i: int)
            requires
                0 <= i < p.len(), p[i].0 != p[i].1,
                pair_at(ordered_pair(p, i), p, i),
            ensures
                $(project(ordered_pair(p, i), plan::$two(t, p)) ==
                    plan::$two(project(ordered_pair(p, i), t), seq![(QubitId(0), QubitId(1))]),)*
        {
            hide(project);
            let w = ordered_pair(p, i);
            let local = seq![(QubitId(0), QubitId(1))];
            let r = plan::reversed(p);
            assert forall|j: int| 0 <= j < r.len() implies {
                let a = #[trigger] r[j];
                touches(w, a.0.0 as int) == (j == i) && touches(w, a.1.0 as int) == (j == i)
            } by { let a = p[j]; }
            halves(w, p, i, false);
            halves(w, p, i, true);
            assert(plan::half(local, false) =~= seq![QubitId(0)]);
            assert(plan::half(local, true) =~= seq![QubitId(1)]);
            assert(plan::reversed(local) =~= seq![(QubitId(1), QubitId(0))]);
            site_rules(w, plan::half(p, false), i, plan::half(local, false));
            site_rules(w, plan::half(p, true), i, plan::half(local, true));
            pair_rules(w, p, i, local);
            pair_rules(w, r, i, plan::reversed(local));
        }

        pub(super) proof fn single_word(t: Trace, q: Sites, i: int)
            requires isolated(q, i),
            ensures
                $(on_site(q, i, plan::$one(t, q).skip(t.len() as int)) ==
                    plan::$one(seq![], seq![QubitId(0)]),)*
        {
            append(t, q, seq![]);
            suffix(t);
            singles(seq![], q, i);
            assert(project(alone(q, i), seq![]) == seq![]);
        }

        pub(super) proof fn pair_word(t: Trace, p: Pairs, i: int)
            requires disjoint(p, i),
            ensures
                $(on_pair(p, i, plan::$two(t, p).skip(t.len() as int)) ==
                    plan::$two(seq![], seq![(QubitId(0), QubitId(1))]),)*
        {
            append(t, seq![], p);
            suffix(t);
            paired(seq![], p, i);
            assert(project(ordered_pair(p, i), seq![]) == seq![]);
        }
        } // verus!
    };
}

clifford_matrices!(lift);
