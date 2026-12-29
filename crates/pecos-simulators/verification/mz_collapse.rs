// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Random Z collapse in a complete signed symplectic tableau. Arbitrary
//! anticommuting pivots and both outcomes use the same preservation proof.
use super::*;
use crate::{exponent, updated_phase};

#[path = "mz_packed.rs"]
mod packed_steps;
#[path = "mz_collapse_rows.rs"]
mod row_views;

verus! {

struct Group {
    x: Seq<u64>,
    z: Seq<u64>,
    minus: Seq<u64>,
    imag: Seq<u64>,
}

struct State {
    n: int,
    s: Group,
    d: Group,
}

spec fn tableau(a: State) -> Tableau {
    Tableau { n: a.n, sx: a.s.x, sz: a.s.z, dx: a.d.x, dz: a.d.z }
}

spec fn group(a: State, dual: bool) -> Group {
    if dual { a.d } else { a.s }
}

spec fn phase(g: Group, i: int) -> (bool, bool) {
    (selected(g.minus, i), selected(g.imag, i))
}

spec fn clean(x: Seq<u64>, n: int) -> bool {
    &&& x.len() == n * width(n)
    &&& forall|q: int, i: int| 0 <= q < n && n <= i < 64 * width(n) ==>
        !#[trigger] entry(x, n, q, i)
}

spec fn packed(g: Group, n: int) -> bool {
    &&& clean(g.x, n)
    &&& clean(g.z, n)
    &&& padded(g.minus, n)
    &&& padded(g.imag, n)
}

// Include the dual-dual relation and both sets of phases, even though
// deterministic selection only needs the stabilizer half of these facts.
spec fn canonical(t: Tableau) -> bool {
    forall|i: int, j: int, u: bool, v: bool| 0 <= i < t.n && 0 <= j < t.n ==>
        #[trigger] pair(row(t, i, u), row(t, j, v), t.n) == (i == j && u != v)
}

spec fn sound(a: State) -> bool {
    &&& 0 < a.n
    &&& packed(a.s, a.n)
    &&& packed(a.d, a.n)
    &&& canonical(tableau(a))
    &&& complete(tableau(a))
    &&& forall|i: int, d: bool| 0 <= i < a.n ==>
        #[trigger] phase(group(a, d), i).1 == overlap(row(tableau(a), i, d), a.n)
}

spec fn pivot(t: Tableau, q: int, p: int) -> bool {
    &&& 0 <= p < t.n
    &&& 0 <= q < t.n
    &&& row(t, p, false)[q].x
}

// In X-before-Z order the old pivot multiplies on the left. Each
// pivot Z crossing the destination's old X adds two quarter turns.
spec fn crosses(a: Label, b: Label, k: int) -> bool
    decreases k,
{
    k > 0 && (crosses(a, b, k - 1) != (a[k - 1].z && b[k - 1].x))
}

spec fn eliminate(a: Label, r: Label, q: int) -> Label {
    if a[q].x { plus(a, r) } else { a }
}

spec fn next_row(t: Tableau, q: int, p: int, i: int, dual: bool) -> Label {
    let r = row(t, p, false);
    if i == p {
        if dual { r } else { target(t.n, q) }
    } else {
        eliminate(row(t, i, dual), r, q)
    }
}

spec fn next_phase(a: State, q: int, p: int, outcome: bool, i: int, dual: bool) -> int {
    let pivot_phase = phase(a.s, p);
    if i == p {
        if dual { exponent(pivot_phase.0, pivot_phase.1) } else { exponent(outcome, false) }
    } else {
        let b = row(tableau(a), i, dual);
        let old = phase(group(a, dual), i);
        updated_phase(exponent(old.0, old.1), pivot_phase, b[q].x,
            crosses(row(tableau(a), p, false), b, a.n))
    }
}

// This is a transition relation, independent of the implementation's
// traversal order, sparse site lists, mask snapshots and scratch buffers.
spec fn collapsed(a: State, b: State, q: int, p: int, outcome: bool) -> bool {
    &&& b.n == a.n
    &&& packed(b.s, b.n)
    &&& packed(b.d, b.n)
    &&& forall|i: int, d: bool| 0 <= i < a.n ==>
        #[trigger] row(tableau(b), i, d) == next_row(tableau(a), q, p, i, d)
    &&& forall|i: int, d: bool| 0 <= i < a.n ==> {
        let r = #[trigger] phase(group(b, d), i);
        exponent(r.0, r.1) == next_phase(a, q, p, outcome, i, d)
    }
}

proof fn symmetric(x: Label, y: Label, k: int)
    requires
        0 <= k <= x.len() == y.len(),
    ensures
        pair(x, y, k) == pair(y, x, k),
        !pair(x, x, k),
    decreases k,
{
    if k > 0 {
        symmetric(x, y, k - 1);
    }
}

proof fn right_linear(a: Label, b: Label, c: Label, n: int)
    requires
        n == a.len() == b.len() == c.len(),
    ensures
        pair(a, plus(b, c), n) == (pair(a, b, n) != pair(a, c, n)),
{
    linear(b, c, a, n);
    symmetric(plus(b, c), a, n);
    symmetric(b, a, n);
    symmetric(c, a, n);
}

// Elimination makes every non-pivot row commute with Z. It preserves
// pairings among those rows because all of them commute with the pivot.
proof fn eliminate_pair(a: Label, b: Label, r: Label, q: int, n: int)
    requires
        n == a.len() == b.len() == r.len(),
        0 <= q < n,
        r[q].x,
        !pair(a, r, n),
        !pair(b, r, n),
    ensures
        !pair(target(n, q), eliminate(a, r, q), n),
        !pair(r, eliminate(a, r, q), n),
        pair(eliminate(a, r, q), eliminate(b, r, q), n) == pair(a, b, n),
{
    symmetric(r, b, n);
    symmetric(r, a, n);
    linear(a, r, r, n);
    linear(a, r, b, n);
    right_linear(eliminate(a, r, q), b, r, n);
    pair_z(n, q, eliminate(a, r, q), n);
    assert(!eliminate(a, r, q)[q].x);
    symmetric(r, eliminate(a, r, q), n);
}

proof fn pairing(t: Tableau, q: int, p: int, i: int, j: int, u: bool, v: bool)
    requires
        canonical(t),
        pivot(t, q, p),
        0 <= i < t.n,
        0 <= j < t.n,
    ensures
        pair(next_row(t, q, p, i, u), next_row(t, q, p, j, v), t.n) == (i == j && u != v),
{
    let r = row(t, p, false);
    let z = target(t.n, q);
    let a = row(t, i, u);
    let b = row(t, j, v);
    if i == p && j == p {
        pair_z(t.n, q, r, t.n);
        symmetric(r, z, t.n);
        symmetric(z, r, t.n);
    } else if i == p {
        eliminate_pair(b, b, r, q, t.n);
    } else if j == p {
        eliminate_pair(a, a, r, q, t.n);
        symmetric(eliminate(a, r, q), next_row(t, q, p, j, v), t.n);
    } else {
        eliminate_pair(a, b, r, q, t.n);
        assert(pair(a, b, t.n) == (i == j && u != v));
    }
}

// The old pivot survives as the new destabilizer. Matching signatures
// therefore agree on every old row except possibly the retired dual.
// Adding the old pivot to a label corrects that one disagreement, but
// necessarily flips its commutator with the newly installed Z.
proof fn recover(t: Tableau, next: Tableau, q: int, p: int, a: Label, b: Label)
    requires
        canonical(t),
        complete(t),
        pivot(t, q, p),
        next.n == t.n == a.len() == b.len(),
        forall|i: int, d: bool| 0 <= i < t.n ==>
            #[trigger] row(next, i, d) == next_row(t, q, p, i, d),
        signatures_match(next, a, b),
    ensures
        a == b,
{
    let r = row(t, p, false);
    let z = target(t.n, q);
    let dual = row(t, p, true);
    let changed = pair(a, dual, t.n) != pair(b, dual, t.n);
    let c = if changed { plus(a, r) } else { a };
    assert(row(next, p, true) == r);
    assert(row(next, p, false) == z);
    assert(pair(a, r, t.n) == pair(b, r, t.n));
    assert(pair(a, z, t.n) == pair(b, z, t.n));
    assert forall|i: int, d: bool| 0 <= i < t.n implies
        #[trigger] pair(c, row(t, i, d), t.n) == pair(b, row(t, i, d), t.n) by {
        let old = row(t, i, d);
        linear(a, r, old, t.n);
        assert(pair(r, old, t.n) == (i == p && d));
        if i != p {
            assert(pair(a, row(next, i, d), t.n) == pair(b, row(next, i, d), t.n));
            assert(row(next, i, d) == eliminate(old, r, q));
            right_linear(a, old, r, t.n);
            right_linear(b, old, r, t.n);
        }
    }
    assert(signatures_match(t, c, b));
    assert(c == b);
    if changed {
        linear(a, r, z, t.n);
        symmetric(z, r, t.n);
        pair_z(t.n, q, r, t.n);
        assert(false);
    }
}

proof fn real_row(a: State, b: State, q: int, p: int, outcome: bool, i: int, d: bool)
    requires
        sound(a),
        pivot(tableau(a), q, p),
        collapsed(a, b, q, p, outcome),
        0 <= i < a.n,
    ensures
        phase(group(b, d), i).1 == overlap(row(tableau(b), i, d), b.n),
{
    let r = row(tableau(a), p, false);
    let l = row(tableau(a), i, d);
    let f = phase(group(b, d), i);
    assert(exponent(f.0, f.1) == next_phase(a, q, p, outcome, i, d));
    assert(phase(group(a, false), p).1 == overlap(r, a.n));
    if i == p {
        diagonal(a.n, q, a.n);
    } else {
        assert(!pair(l, r, a.n));
        assert(phase(group(a, d), i).1 == overlap(l, a.n));
        overlap_sum(l, r, a.n);
    }
}

proof fn packed_column(x: Seq<u64>, n: int, q: int)
    requires
        clean(x, n),
        0 <= q < n,
    ensures
        padded(column(x, n, q), n),
{
    let w = width(n);
    assert(0 <= q * w && q * w + w <= n * w) by (nonlinear_arith)
        requires 0 <= q < n, w > 0;
    assert forall|i: int| n <= i < 64 * w implies
        !#[trigger] selected(column(x, n, q), i) by {
        column_bit(x, n, q, i);
    }
}

// Turn the global invariant into the preconditions of deterministic
// selection at any site, including the very next measurement.
proof fn usable(a: State, q: int)
    requires
        sound(a),
        0 <= q < a.n,
    ensures
        valid(tableau(a), q),
        hermitian(tableau(a), a.s.imag),
{
    let t = tableau(a);
    packed_column(a.s.x, a.n, q);
    packed_column(a.d.x, a.n, q);
    assert forall|i: int| 0 <= i < a.n implies
        #[trigger] selected(a.s.imag, i) == overlap(row(t, i, false), a.n) by {
        assert(phase(group(a, false), i).1 == overlap(row(t, i, false), a.n));
    }
}

// The measured X column is now empty on stabilizers. Among destabilizers
// only the copied pivot anticommutes, and its partner is the requested ±Z.
spec fn repeatable(b: State, q: int, p: int, outcome: bool) -> bool {
    &&& clear(column(b.s.x, b.n, q))
    &&& row(tableau(b), p, false) == target(b.n, q)
    &&& phase(b.s, p) == (outcome, false)
    &&& forall|i: int| 0 <= i < b.n ==>
        #[trigger] selected(column(b.d.x, b.n, q), i) == (i == p)
}

proof fn preserve(a: State, b: State, q: int, p: int, outcome: bool)
    requires
        sound(a),
        pivot(tableau(a), q, p),
        collapsed(a, b, q, p, outcome),
    ensures
        sound(b),
        valid(tableau(b), q),
        hermitian(tableau(b), b.s.imag),
        repeatable(b, q, p, outcome),
{
    let t = tableau(a);
    let next = tableau(b);
    assert forall|i: int, j: int, u: bool, v: bool|
        0 <= i < b.n && 0 <= j < b.n implies
        #[trigger] pair(row(next, i, u), row(next, j, v), b.n) == (i == j && u != v) by {
        pairing(t, q, p, i, j, u, v);
    }
    assert forall|x: Label, y: Label| x.len() == b.n && y.len() == b.n &&
        #[trigger] signatures_match(next, x, y) implies x == y by {
        recover(t, next, q, p, x, y);
    }
    assert forall|i: int, d: bool| 0 <= i < b.n implies
        #[trigger] phase(group(b, d), i).1 == overlap(row(next, i, d), b.n) by {
        real_row(a, b, q, p, outcome, i, d);
    }
    assert(sound(b));
    usable(b, q);
    assert(row(next, p, false) == target(b.n, q));
    assert(phase(group(b, false), p) == (outcome, false));
    assert forall|i: int, d: bool| 0 <= i < b.n implies
        #[trigger] selected(column(group(b, d).x, b.n, q), i) == (d && i == p) by {
        column_bit(group(b, d).x, b.n, q, i);
        pair_z(b.n, q, row(next, i, d), b.n);
        assert(pair(row(next, p, false), row(next, i, d), b.n) == (d && i == p));
        assert(row(next, i, d)[q].x == entry(group(b, d).x, b.n, q, i));
    }
    assert forall|i: int| 0 <= i < b.n implies !#[trigger] selected(column(b.s.x, b.n, q), i) by {
        assert(!selected(column(group(b, false).x, b.n, q), i));
    }
    assert forall|i: int| 0 <= i < b.n implies
        #[trigger] selected(column(b.d.x, b.n, q), i) == (i == p) by {
        assert(selected(column(group(b, true).x, b.n, q), i) == (i == p));
    }
    zero_column(column(b.s.x, b.n, q), b.n);
}

} // verus!
