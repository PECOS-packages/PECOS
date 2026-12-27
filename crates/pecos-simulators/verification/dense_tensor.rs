// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Tensor action of disjoint Clifford batches on a register of any width.
//!
//! The contract is realizes. The named module proves it for every method.
//! The public module applies it to actual signed command windows.
//! There are two independent interpreters. The chronological one acts
//! on basis kets. The other replays the checked signed kernel transitions.
//! Both use the same verified split into disjoint operand traces.
use super::*;

#[path = "dense_split.rs"]
mod split;

#[path = "dense_born.rs"]
mod born;
use split::{divide, Parts};

#[path = "dense_blocks.rs"]
mod blocks;

#[path = "dense_amplitude.rs"]
mod amp;

#[path = "dense_tensor_entries.rs"]
mod entries;

#[path = "dense_chronological.rs"]
mod time;

verus! {

type Word = Seq<Effect>;
type Wires = (int, int); // -1 denotes the unused second site of a single.
type Layout = Seq<Wires>;
type Phase = (bool, bool);
type Bits = Seq<bool>;

spec fn live(w: Wires, n: int) -> bool {
    0 <= w.0 < n && (w.1 == -1 || (0 <= w.1 < n && w.0 != w.1))
}

spec fn hit(w: Wires, j: int) -> bool { j == w.0 || (j == w.1 && j >= 0) }
spec fn pos(w: Wires, j: int) -> int { if j == w.0 { 0 } else { 1 } }
spec fn empty() -> Site { Site { x: false, z: false } }

spec fn compose(f: Phase, g: Phase) -> Phase {
    ((f.0 != g.0) != (f.1 && g.1), f.1 != g.1)
}

// The remainder keeps the register's numbering with I on removed wires.
// One-wire factors use the high bit and I on the low bit.
spec fn aligned(w: Wires, a: Signed, b: Signed, c: Signed, j: int) -> bool {
    if hit(w, j) { b.0[j] == empty() && a.0[j] == c.0[pos(w, j)] } else { a.0[j] == b.0[j] }
}

spec fn joins(w: Wires, a: Signed, b: Signed, c: Signed) -> bool {
    &&& a.0.len() == b.0.len()
    &&& c.0.len() == 2
    &&& w.1 == -1 ==> c.0[1] == empty()
    &&& a.1 == compose(b.1, c.1)
    &&& forall|j: int| 0 <= j < a.0.len() ==> #[trigger] aligned(w, a, b, c, j)
}

spec fn run(t: Word, p: Signed) -> Signed { replay(t, t.len() as int, p) }

spec fn step(e: Effect, a: Signed) -> Signed {
    match e {
        Effect::Unitary(g) => (act(g, a.0), signed(g, a.0, a.1)),
        Effect::Cx(s) => (batch::actions(a.0, s, s.len() as int), a.1),
        _ => (seq![], (false, false)),
    }
}

proof fn prefix(t: Word, k: int, p: Signed)
    requires 0 <= k <= t.len(),
    ensures run(t.take(k), p) == replay(t, k, p),
    decreases k,
{
    if k > 0 {
        prefix(t, k-1, p);
        prefix(t.take(k), k-1, p);
        assert(t.take(k).take(k-1) =~= t.take(k-1));
        assert(t.take(k)[k-1] == t[k-1]);
    }
}

proof fn pushed(t: Word, e: Effect, p: Signed)
    ensures run(t.push(e), p) == step(e, run(t, p)),
{
    prefix(t.push(e), t.len() as int, p);
    assert(t.push(e).take(t.len() as int) =~= t);
}

spec fn free(w: Wires, v: Wires) -> bool { !hit(w, v.0) && !hit(w, v.1) }

spec fn valid(n: int, l: Layout) -> bool
    decreases l.len(),
{
    l.len() == 0 || (
        live(l.last(), n) && valid(n, l.drop_last())
        && forall|i: int| 0 <= i < l.len()-1 ==> free(l.last(), #[trigger] l[i]))
}

spec fn singles(q: Seq<QubitId>) -> Layout {
    Seq::new(q.len(), |i: int| (q[i].0 as int, -1int))
}

spec fn pairs(p: Seq<Pair>) -> Layout {
    Seq::new(p.len(), |i: int| (p[i].0.0 as int, p[i].1.0 as int))
}

spec fn idle(t: Word) -> bool {
    forall|j: int| 0 <= j < t.len() ==> {
        let e = #[trigger] t[j];
        e == Effect::Unitary(Gate::H(seq![])) || e == Effect::Cx(seq![])
    }
}

// Each split checks that the peeled operand has exactly the local word.
// The two interpreters separately prove that this preserves the action.
spec fn factors(n: int, t: Word, l: Layout, local: Word) -> bool
    decreases l.len(),
{
    if l.len() == 0 { idle(t) } else {
        let d = divide(l.last(), n, t);
        d.ok && d.local == local && factors(n, d.rest, l.drop_last(), local)
    }
}

proof fn member(n: int, l: Layout, i: int)
    requires valid(n, l), 0 <= i < l.len(),
    ensures live(l[i], n),
    decreases l.len(),
{
    if i < l.len()-1 {
        member(n, l.drop_last(), i);
        assert(l.drop_last()[i] == l[i]);
    }
}

// Row and column indices have one bit per physical wire. The dummy
// index for a one-site factor is fixed at zero on both sides.
spec fn index(w: Wires, x: Bits) -> amp::Index {
    (x[w.0], w.1 >= 0 && x[w.1])
}

spec fn unused(l: Layout, j: int) -> bool
    decreases l.len(),
{
    l.len() == 0 || (!hit(l.last(), j) && unused(l.drop_last(), j))
}

spec fn spectators(l: Layout, r: Bits, x: Bits) -> bool {
    forall|j: int| 0 <= j < r.len() && #[trigger] unused(l, j) ==> r[j] == x[j]
}

spec fn product(l: Layout, m: Matrix, r: Bits, x: Bits) -> Gaussian
    decreases l.len(),
{
    if l.len() == 0 { (1, 0) } else {
        let w = l.last();
        times(product(l.drop_last(), m, r, x), amp::entry(m, index(w, r), index(w, x)))
    }
}

// Numerator of the permuted Kronecker product, with an identity factor
// on every spectator. Its common denominator is sqrt(2)^(l.len * u.k).
spec fn tensor(l: Layout, u: Scaled, r: Bits, x: Bits) -> Gaussian {
    if spectators(l, r, x) { product(l, u.m, r, x) } else { (0, 0) }
}

spec fn flip(p: Signed, x: Bits) -> Bits {
    Seq::new(x.len(), |j: int| x[j] != p.0[j].x)
}

spec fn parity(p: Signed, x: Bits, k: int) -> bool
    decreases k,
{
    k > 0 && (parity(p, x, k-1) != (p.0[k-1].z && x[k-1]))
}

spec fn weight(p: Signed, x: Bits) -> Gaussian {
    amp::root((p.1.0 != parity(p, x, x.len() as int), p.1.1))
}

// U P = P' U at entry (r, x). A Pauli has exactly one nonzero entry
// in each row and column, so each sum has one term. The denominator of
// U is common to both sides. The inverse X permutation is itself.
spec fn intertwines(l: Layout, u: Scaled, a: Signed, b: Signed, r: Bits, x: Bits) -> bool {
    times(weight(a, x), tensor(l, u, r, flip(a, x))) ==
        times(weight(b, flip(b, r)), tensor(l, u, flip(b, r), x))
}

spec fn inside(w: Wires, a: Signed) -> Signed {
    (seq![a.0[w.0], if w.1 == -1 { empty() } else { a.0[w.1] }], (false, false))
}

spec fn remaining(w: Wires, a: Signed) -> Signed {
    (Seq::new(a.0.len(), |j: int| if hit(w, j) { empty() } else { a.0[j] }), a.1)
}

proof fn separate(w: Wires, a: Signed)
    requires live(w, a.0.len() as int),
    ensures joins(w, a, remaining(w, a), inside(w, a)),
{
    assert forall|j: int| 0 <= j < a.0.len() implies
        #[trigger] aligned(w, a, remaining(w, a), inside(w, a), j) by {}
}

proof fn sign(w: Wires, a: Signed, b: Signed, c: Signed, x: Bits, y: Bits, k: int)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c), 0 <= k <= x.len() == y.len() == a.0.len(),
        forall|j: int| 0 <= j < x.len() && !hit(w, j) ==> #[trigger] x[j] == y[j],
    ensures
        parity(a, x, k) == ((parity(b, y, k) != (w.0 < k && c.0[0].z && x[w.0]))
            != (0 <= w.1 < k && c.0[1].z && x[w.1])),
    decreases k,
{
    if k > 0 {
        sign(w, a, b, c, x, y, k-1);
        assert(aligned(w, a, b, c, k-1));
        if k-1 == w.0 {} else if k-1 == w.1 {} else { assert(x[k-1] == y[k-1]); }
    }
}

proof fn roots(f: Phase, g: Phase)
    ensures amp::root(compose(f, g)) == times(amp::root(f), amp::root(g)),
{
    if f.0 { if f.1 {} } else { if f.1 {} }
}

proof fn coefficients(w: Wires, a: Signed, b: Signed, c: Signed, x: Bits, y: Bits)
    requires
        live(w, a.0.len() as int), joins(w, a, b, c), x.len() == y.len() == a.0.len(),
        forall|j: int| 0 <= j < x.len() && !hit(w, j) ==> #[trigger] x[j] == y[j],
    ensures
        weight(a, x) == times(weight(b, y), amp::amplitude(c, index(w, x))),
{
    hide(times);
    sign(w, a, b, c, x, y, x.len() as int);
    let j = index(w, x);
    let f = (b.1.0 != parity(b, y, y.len() as int), b.1.1);
    let g = ((c.1.0 != (c.0[0].z && j.0)) != (c.0[1].z && j.1), c.1.1);
    assert(compose(f, g) == (a.1.0 != parity(a, x, x.len() as int), a.1.1));
    roots(f, g);
}

proof fn shifted(w: Wires, a: Signed, b: Signed, c: Signed, x: Bits)
    requires live(w, a.0.len() as int), joins(w, a, b, c), x.len() == a.0.len(),
    ensures
        index(w, flip(a, x)) == amp::move_by(c, index(w, x)),
        forall|j: int| 0 <= j < x.len() && !hit(w, j) ==> #[trigger] flip(a, x)[j] == flip(b, x)[j],
{
    assert(aligned(w, a, b, c, w.0));
    if w.1 >= 0 { assert(aligned(w, a, b, c, w.1)); }
    assert forall|j: int| 0 <= j < x.len() && !hit(w, j) implies
        #[trigger] flip(a, x)[j] == flip(b, x)[j] by { assert(aligned(w, a, b, c, j)); }
}

proof fn same_product(n: int, l: Layout, m: Matrix, w: Wires, r: Bits, x: Bits, s: Bits, y: Bits)
    requires
        valid(n, l), r.len() == x.len() == s.len() == y.len() == n,
        forall|j: int| 0 <= j < l.len() ==> free(w, #[trigger] l[j]),
        forall|j: int| 0 <= j < n && !hit(w, j) ==> #[trigger] r[j] == s[j],
        forall|j: int| 0 <= j < n && !hit(w, j) ==> #[trigger] x[j] == y[j],
    ensures product(l, m, r, x) == product(l, m, s, y),
    decreases l.len(),
{
    hide(times); hide(amp::entry);
    if l.len() > 0 {
        let v = l.last();
        assert(free(w, v));
        assert(index(v, r) == index(v, s));
        assert(index(v, x) == index(v, y));
        assert forall|j: int| 0 <= j < l.drop_last().len() implies
            free(w, #[trigger] l.drop_last()[j]) by { assert(l.drop_last()[j] == l[j]); }
        same_product(n, l.drop_last(), m, w, r, x, s, y);
    }
}

proof fn arithmetic(x: int, y: int, z: int)
    ensures
        (x*y)*z == x*(y*z),
        (x+y)*z == x*z + y*z, (x-y)*z == x*z - y*z,
        z*(x+y) == z*x + z*y, z*(x-y) == z*x - z*y,
{
    assert((x*y)*z == x*(y*z)) by (nonlinear_arith);
    assert((x+y)*z == x*z + y*z) by (nonlinear_arith);
    assert((x-y)*z == x*z - y*z) by (nonlinear_arith);
    assert(z*(x+y) == z*x + z*y) by (nonlinear_arith);
    assert(z*(x-y) == z*x - z*y) by (nonlinear_arith);
}

proof fn associate(a: Gaussian, b: Gaussian, c: Gaussian)
    ensures times(times(a, b), c) == times(a, times(b, c)),
{
    let (x, y) = a;
    let (s, t) = b;
    let (u, v) = c;
    arithmetic(x, s, u); arithmetic(x, t, u); arithmetic(y, s, u); arithmetic(y, t, u);
    arithmetic(x, s, v); arithmetic(x, t, v); arithmetic(y, s, v); arithmetic(y, t, v);
    arithmetic(x*s, y*t, u); arithmetic(x*t, y*s, u);
    arithmetic(x*s, y*t, v); arithmetic(x*t, y*s, v);
    arithmetic(s*u, t*v, x); arithmetic(s*v, t*u, x);
    arithmetic(s*u, t*v, y); arithmetic(s*v, t*u, y);
}

proof fn zero_product(a: Gaussian)
    ensures times(a, (0, 0)) == (0, 0), times((0, 0), a) == (0, 0),
{}

proof fn commute(a: Gaussian, b: Gaussian)
    ensures
        times(a, b) == times(b, a),
        times(a, (0, 0)) == (0, 0), times((0, 0), a) == (0, 0),
{
    zero_product(a);
    assert(a.0 * b.0 == b.0 * a.0) by (nonlinear_arith);
    assert(a.1 * b.1 == b.1 * a.1) by (nonlinear_arith);
    assert(a.0 * b.1 == b.1 * a.0) by (nonlinear_arith);
    assert(a.1 * b.0 == b.0 * a.1) by (nonlinear_arith);
}

proof fn regroup(a: Gaussian, b: Gaussian, c: Gaussian, d: Gaussian)
    ensures times(times(a, b), times(c, d)) == times(times(a, c), times(b, d)),
{
    hide(times);
    associate(a, b, times(c, d));
    associate(a, c, times(b, d));
    associate(b, c, d);
    associate(c, b, d);
    commute(b, c);
}

proof fn idle_prefix(t: Word)
    requires idle(t), t.len() > 0,
    ensures idle(t.drop_last()),
{
    let s = t.drop_last();
    assert forall|j: int| 0 <= j < s.len() implies {
        let e = #[trigger] s[j];
        e == Effect::Unitary(Gate::H(seq![])) || e == Effect::Cx(seq![])
    } by { assert(s[j] == t[j]); }
}

// An empty operand list may still record empty H or CX layers.
proof fn nothing(t: Word, a: Signed)
    requires idle(t),
    ensures run(t, a) == a,
    decreases t.len(),
{
    if t.len() > 0 {
        let s = t.drop_last();
        idle_prefix(t);
        nothing(s, a);
        let e = t.last();
        assert(e == Effect::Unitary(Gate::H(seq![])) || e == Effect::Cx(seq![]));
        assert(act(Gate::H(seq![]), a.0) =~= a.0);
        pushed(s, e, a);
        assert(s.push(e) =~= t);
    }
}

spec fn compatible(l: Layout, a: Signed, r: Bits, x: Bits) -> bool {
    forall|j: int| 0 <= j < x.len() && #[trigger] unused(l, j) && a.0[j].z ==> flip(a, r)[j] == x[j]
}

spec fn unchanged(l: Layout, a: Signed, b: Signed) -> bool {
    forall|j: int| 0 <= j < a.0.len() && #[trigger] unused(l, j) ==> a.0[j] == b.0[j]
}

proof fn no_phase_difference(a: Signed, r: Bits, x: Bits, k: int)
    requires
        compatible(seq![], a, r, x), 0 <= k <= r.len() == x.len() == a.0.len(),
    ensures parity(a, flip(a, r), k) == parity(a, x, k),
    decreases k,
{
    if k > 0 {
        no_phase_difference(a, r, x, k-1);
        assert(unused(seq![], k-1));
    }
}

spec fn identity_at(l: Layout, u: Scaled, a: Signed, b: Signed, r: Bits, x: Bits) -> bool {
    times(weight(a, x), product(l, u.m, r, flip(a, x))) ==
        times(weight(b, flip(b, r)), product(l, u.m, flip(b, r), x))
}

proof fn combine(l: Layout, u: Scaled, a: Signed, b: Signed, c: Signed,
    v: Signed, s: Signed, d: Signed, r: Bits, x: Bits)
    requires
        l.len() > 0, valid(x.len() as int, l), x.len() == r.len() == a.0.len() == v.0.len(),
        joins(l.last(), a, b, c), joins(l.last(), v, s, d),
        identity_at(l.drop_last(), u, b, s, r, x),
        times(amp::amplitude(c, index(l.last(), x)),
            amp::entry(u.m, index(l.last(), r), amp::move_by(c, index(l.last(), x)))) ==
        times(amp::amplitude(d, amp::move_by(d, index(l.last(), r))),
            amp::entry(u.m, amp::move_by(d, index(l.last(), r)), index(l.last(), x))),
    ensures identity_at(l, u, a, v, r, x),
{
    hide(times); hide(amp::entry); hide(weight); hide(amp::amplitude); hide(amp::move_by);
    let n = x.len() as int;
    let w = l.last();
    let z = l.drop_last();
    assert forall|j: int| 0 <= j < z.len() implies free(w, #[trigger] z[j]) by { assert(z[j] == l[j]); }
    shifted(w, a, b, c, x);
    shifted(w, v, s, d, r);
    coefficients(w, a, b, c, x, x);
    coefficients(w, v, s, d, flip(v, r), flip(s, r));
    same_product(n, z, u.m, w, r, flip(a, x), r, flip(b, x));
    same_product(n, z, u.m, w, flip(v, r), x, flip(s, r), x);
    regroup(weight(b, x), amp::amplitude(c, index(w, x)), product(z, u.m, r, flip(b, x)),
        amp::entry(u.m, index(w, r), index(w, flip(a, x))));
    regroup(weight(s, flip(s, r)), amp::amplitude(d, index(w, flip(v, r))), product(z, u.m, flip(s, r), x),
        amp::entry(u.m, index(w, flip(v, r)), index(w, x)));
}

// The induction carries an unmasked product. Removed sites become I
// in the residual Pauli, so they impose no condition on its Z parity.
proof fn induction(l: Layout, t: Word, local: Word, u: Scaled, a: Signed, r: Bits, x: Bits)
    requires
        x.len() == r.len() == a.0.len(), valid(x.len() as int, l),
        factors(x.len() as int, t, l, local), all_inputs(local, u, 64),
    ensures
        run(t, a).0.len() == x.len(), unchanged(l, a, run(t, a)),
        compatible(l, a, r, x) ==> identity_at(l, u, a, run(t, a), r, x),
    decreases l.len(),
{
    hide(run); hide(times); hide(amp::entry); hide(amp::amplitude); hide(amp::move_by);
    hide(all_inputs); hide(divide);
    let n = x.len() as int;
    if l.len() == 0 {
        nothing(t, a);
        assert(l =~= seq![]);
        if compatible(l, a, r, x) {
            no_phase_difference(a, r, x, n);
            assert(weight(a, x) == weight(a, flip(a, r)));
        }
    } else {
        let w = l.last();
        let z = l.drop_last();
        let e = divide(w, n, t);
        let b = remaining(w, a);
        let c = inside(w, a);
        separate(w, a);
        split::factor(w, n, t, a, b, c);
        let v = run(t, a);
        let s = run(e.rest, b);
        let d = run(local, c);
        induction(z, e.rest, local, u, b, r, x);
        assert forall|j: int| 0 <= j < n && #[trigger] unused(l, j) implies a.0[j] == v.0[j] by {
            assert(unused(z, j));
            assert(aligned(w, v, s, d, j));
        }
        if compatible(l, a, r, x) {
            assert forall|j: int| 0 <= j < n && #[trigger] unused(z, j) && b.0[j].z
                implies flip(b, r)[j] == x[j] by { assert(unused(l, j)); }
            amp::local(local, u, c, index(w, r), index(w, x));
            combine(l, u, a, b, c, v, s, d, r, x);
        }
    }
}

proof fn action(l: Layout, t: Word, local: Word, u: Scaled, a: Signed, r: Bits, x: Bits)
    requires
        x.len() == r.len() == a.0.len(), valid(x.len() as int, l),
        factors(x.len() as int, t, l, local), all_inputs(local, u, 64),
    ensures intertwines(l, u, a, run(t, a), r, x), unchanged(l, a, run(t, a)),
{
    hide(product); hide(weight); hide(times); hide(run); hide(unchanged);
    hide(compatible); hide(spectators); hide(factors); hide(all_inputs);
    induction(l, t, local, u, a, r, x);
    let b = run(t, a);
    spectator_mask(l, a, b, r, x);
    if !spectators(l, r, flip(a, x)) {
        zero_product(weight(a, x));
        zero_product(weight(b, flip(b, r)));
    }
}

proof fn spectator_mask(l: Layout, a: Signed, b: Signed, r: Bits, x: Bits)
    requires a.0.len() == b.0.len() == r.len() == x.len(), unchanged(l, a, b),
    ensures
        spectators(l, r, flip(a, x)) == spectators(l, flip(b, r), x),
        spectators(l, r, flip(a, x)) ==> compatible(l, a, r, x),
{
    hide(unused);
    if spectators(l, r, flip(a, x)) {
        assert forall|j: int| 0 <= j < x.len() && #[trigger] unused(l, j)
            implies flip(b, r)[j] == x[j] && flip(a, r)[j] == x[j] by {
            assert(a.0[j] == b.0[j]);
        }
        assert(compatible(l, a, r, x));
    } else if spectators(l, flip(b, r), x) {
        assert forall|j: int| 0 <= j < r.len() && #[trigger] unused(l, j)
            implies r[j] == flip(a, x)[j] by { assert(a.0[j] == b.0[j]); }
        assert(false);
    }
}

proof fn no_reads(n: int, w: Wires, t: Word)
    requires divide(w, n, t).ok,
    ensures unitary_trace(t, t.len() as int),
    decreases t.len(),
{
    if t.len() > 0 {
        let s = t.drop_last();
        no_reads(n, w, s);
        assert forall|j: int| 0 <= j < t.len() implies {
            let e = #[trigger] t[j];
            e is Unitary || e is Cx
        } by {
            if j < s.len() { assert(s[j] == t[j]); }
            else { assert(t[j] == t.last()); }
        }
    }
}

spec fn realizes(n: int, t: Word, l: Layout, e: int, u: Scaled) -> bool {
    &&& unitary_trace(t, t.len() as int)
    &&& forall|r: Bits, x: Bits| r.len() == x.len() == n ==> #[trigger] entries::matches(l, t, e, u, r, x)
    &&& forall|a: Signed, r: Bits, x: Bits| a.0.len() == r.len() == x.len() == n ==>
        #[trigger] intertwines(l, u, a, run(t, a), r, x)
    &&& forall|a: Signed| a.0.len() == n ==> #[trigger] unchanged(l, a, run(t, a))
}

proof fn certify(n: int, t: Word, l: Layout, local: Word, e: int, u: Scaled)
    requires valid(n, l), factors(n, t, l, local), implements(local, e, u),
    ensures realizes(n, t, l, e, u),
{
    hide(intertwines); hide(unchanged); hide(run); hide(all_inputs);
    if l.len() == 0 {
        assert forall|j: int| 0 <= j < t.len() implies {
            let a = #[trigger] t[j];
            a is Unitary || a is Cx
        } by {}
    } else {
        no_reads(n, l.last(), t);
    }
    assert(unitary_trace(t, t.len() as int));
    assert forall|r: Bits, x: Bits| r.len() == x.len() == n implies
        #[trigger] entries::matches(l, t, e, u, r, x) by {
        entries::equality(l, t, local, e, u, r, x);
    }
    assert forall|a: Signed, r: Bits, x: Bits| a.0.len() == r.len() == x.len() == n implies
        #[trigger] intertwines(l, u, a, run(t, a), r, x) by {
        action(l, t, local, u, a, r, x);
    }
    assert forall|a: Signed| a.0.len() == n implies #[trigger] unchanged(l, a, run(t, a)) by {
        let zero = Seq::new(a.0.len(), |j: int| false);
        action(l, t, local, u, a, zero, zero);
    }
}

proof fn physical_batch(h: Seq<Frame>, start: int, end: int, l: Layout, t: Word, e: int,
    u: Scaled, i: int, dual: bool, r: Bits, x: Bits)
    requires
        chain(h), 1 <= start <= end <= h.len(), 0 <= i < h[start-1].a.n,
        r.len() == x.len() == h[start-1].a.n, end == start + t.len(),
        actions(h).subrange(start, end) == t, realizes(x.len() as int, t, l, e, u),
    ensures
        entries::matches(l, t, e, u, r, x),
        intertwines(l, u, generator(h[start-1].a, i, dual), generator(h[end-1].a, i, dual), r, x),
        unchanged(l, generator(h[start-1].a, i, dual), generator(h[end-1].a, i, dual)),
{
    hide(intertwines); hide(unchanged); hide(replay);
    let a = generator(h[start-1].a, i, dual);
    assert(a.0.len() == x.len());
    follow(h, start, t, t.len() as int, i, dual);
    assert(intertwines(l, u, a, run(t, a), r, x));
}

} // verus!

// Give every public trait method and each shadowed default a theorem
// about its actual schedule on a disjoint, in-range batch.
mod named {
    use super::*;
    macro_rules! register {
        ($args:ty, $layout:ident, $layers:ident, $local:expr, $($tag:ident $method:ident)*) => {
            verus! {
            $(
                pub(super) proof fn $method(n: int, q: $args)
                    requires valid(n, $layout(q)),
                    ensures realizes(n, plan::$method(seq![], q), $layout(q), turns::$method(), target::$tag()),
                {
                    hide(realizes); hide(factors); hide(implements); hide(plan::$method);
                    blocks::$layers(n, q);
                    super::super::$method(seq![], q, 0);
                    certify(n, plan::$method(seq![], q), $layout(q), plan::$method(seq![], $local),
                        turns::$method(), target::$tag());
                }
            )*
            }
        };
    }

    macro_rules! catalog {
        (single { $($s:ident $one:ident $a:tt $b:tt)* }
         pair { $($p:ident $two:ident $c:tt $d:tt)* }) => {
            register!(Seq<QubitId>, singles, one, seq![QubitId(0)], $($s $one)*
                X default_x Y default_y Z default_z SZdg default_szdg);
            register!(Seq<Pair>, pairs, two, seq![(QubitId(0), QubitId(1))], $($p $two)* CZ default_cz);
        };
    }
    clifford_matrices!(catalog);
}

#[cfg(pecos_verus_dispatch)]
mod public {
    use super::*;
    use commands::{Command, Cut, describes, interval, window};

    macro_rules! commands_on {
        (single, $($g:tt)*) => { commands_on!(q, q, singles, true, $($g)*); };
        (pair, $($g:tt)*) => { commands_on!(q, plan::pairs(q), pairs, q.len()%2 == 0, $($g)*); };
        ($q:ident, $args:expr, $layout:ident, $shape:expr, $($tag:ident $method:ident),*) => {
            verus! {
            $(
                proof fn $method(c: Command, $q: Seq<QubitId>, h: Seq<Frame>, m: Seq<MeasurementResult>,
                    lo: Cut, hi: Cut, i: int, dual: bool, r: Bits, x: Bits)
                    requires
                        chain(h), window(c, h, m, lo, hi), 1 <= lo.0 <= hi.0 <= h.len(),
                        describes(c, GateType::$tag, $q), $shape, valid(x.len() as int, $layout($args)),
                        0 <= i < h[lo.0-1].a.n, r.len() == x.len() == h[lo.0-1].a.n,
                    ensures
                        entries::matches($layout($args), actions(h).subrange(lo.0, hi.0),
                            turns::$method(), target::$tag(), r, x),
                        intertwines($layout($args), target::$tag(), generator(h[lo.0-1].a, i, dual),
                            generator(h[hi.0-1].a, i, dual), r, x),
                        unchanged($layout($args), generator(h[lo.0-1].a, i, dual), generator(h[hi.0-1].a, i, dual)),
                {
                    hide(intertwines); hide(unchanged); hide(generator); hide(chain);
                    hide(realizes); hide(plan::$method); hide(actions); hide(target::$tag);
                    interval(c, h, m, lo, hi, GateType::$tag, $q);
                    let t = plan::$method(seq![], $args);
                    let pre = actions(h.take(lo.0));
                    assert(plan::$method(pre, $args) == pre + t) by {
                        projection::append(pre, $q, plan::pairs($q));
                    }
                    dispatch::extract(h, lo.0, hi.0, t);
                    named::$method(x.len() as int, $args);
                    physical_batch(h, lo.0, hi.0, $layout($args), t, turns::$method(), target::$tag(), i, dual, r, x);
                }
            )*
            }
        };
    }
    public_gates!(commands_on);
}
