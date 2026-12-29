// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! DenseStab batches CX by generator family. Only a matched pair of
//! prefixes is required to be a complete symplectic tableau.
use super::*;

verus! {

pub(super) type Pairs = Seq<(QubitId, QubitId)>;

pub(super) open spec fn gate(pairs: Pairs, j: int) -> Gate {
    Gate::Cx(pairs[j].0.0 as int, pairs[j].1.0 as int)
}

pub(super) open spec fn in_range(pairs: Pairs, n: int) -> bool {
    forall|j: int| 0 <= j < pairs.len() ==> #[trigger] legal(gate(pairs, j), n)
}

// Record the states visited by one family. Its next step needs packed,
// consistent planes, with no reference to the other family.
type History = Seq<(Group, Rows)>;

spec fn run(h: History, n: int, pairs: Pairs, k: int) -> bool {
    &&& h.len() == k + 1
    &&& forall|j: int| 0 <= j < k ==>
        applied(gate(pairs, j), #[trigger] h[j].0, h[j + 1].0, h[j + 1].1, n)
}

proof fn advance(h: History, b: Group, r: Rows, n: int, pairs: Pairs, k: int)
    requires
        0 <= k < pairs.len(), run(h, n, pairs, k), applied(gate(pairs, k), h[k].0, b, r, n),
    ensures run(h.push((b, r)), n, pairs, k + 1),
{
    let t = h.push((b, r));
    assert forall|j: int| 0 <= j <= k implies
        #[trigger] applied(gate(pairs, j), t[j].0, t[j + 1].0, t[j + 1].1, n) by {
        if j < k { assert(applied(gate(pairs, j), h[j].0, h[j + 1].0, h[j + 1].1, n)); }
    }
}

pub(super) open spec fn actions(x: Label, pairs: Pairs, k: int) -> Label
    decreases k,
{
    if k <= 0 { x } else { act(gate(pairs, k - 1), actions(x, pairs, k - 1)) }
}

pub(super) open spec fn paired_run(a: State, b: State, r: Rows, d: Rows, pairs: Pairs, k: int) -> bool {
    &&& valid_dual(b, r, d)
    &&& forall|i: int, u: bool| 0 <= i < a.n ==> #[trigger] row(tableau(b), i, u)
        == actions(row(tableau(a), i, u), pairs, k)
    &&& forall|i: int, u: bool| 0 <= i < a.n ==> #[trigger] phase(group(b, u), i)
        == phase(group(a, u), i)
}

// Pair the two independent histories at equal prefix lengths. This avoids
// assuming soundness between the first pass and the second.
proof fn join(n: int, s: History, d: History, pairs: Pairs, k: int)
    requires
        0 <= k <= pairs.len(), in_range(pairs, n),
        run(s, n, pairs, pairs.len() as int), run(d, n, pairs, pairs.len() as int),
        valid_dual(state(n, s[0].0, d[0].0), s[0].1, d[0].1),
    ensures paired_run(state(n, s[0].0, d[0].0), state(n, s[k].0, d[k].0), s[k].1, d[k].1, pairs, k),
    decreases k,
{
    if k > 0 {
        let a = state(n, s[0].0, d[0].0);
        let prev = state(n, s[k - 1].0, d[k - 1].0);
        let b = state(n, s[k].0, d[k].0);
        let g = gate(pairs, k - 1);
        join(n, s, d, pairs, k - 1);
        assert(applied(g, s[k - 1].0, s[k].0, s[k].1, n));
        assert(applied(g, d[k - 1].0, d[k].0, d[k].1, n));
        assert(legal(g, n));
        assert(pairs[k - 1].0.0 < n && pairs[k - 1].1.0 < n);
        preserve(g, prev, b, s[k].1, d[k].1);
        assert forall|i: int, u: bool| 0 <= i < n implies
            #[trigger] phase(group(b, u), i) == phase(group(a, u), i) by {
            assert(row(tableau(prev), i, u).len() == n);
            assert(phase(group(prev, u), i) == phase(group(a, u), i));
            assert(!odd_change(g, row(tableau(prev), i, u), n));
            assert(phase(group(b, u), i) == signed(g, row(tableau(prev), i, u), phase(group(prev, u), i)));
        }
    }
}

fn check_pass(
    rx: &mut [u64], rz: &mut [u64], x: &mut [u64], z: &mut [u64],
    m: &[u64], f: &[u64], n: usize, w: usize, pairs: &[(QubitId, QubitId)],
) -> (history: Ghost<History>)
    requires
        w == width(n as int), in_range(pairs@, n as int),
        views(planes_of(old(x)@, old(z)@, m@, f@), rows(old(rx)@, old(rz)@), n as int),
    ensures
        run(history@, n as int, pairs@, pairs@.len() as int),
        history@[0] == (planes_of(old(x)@, old(z)@, m@, f@), rows(old(rx)@, old(rz)@)),
        history@[pairs@.len() as int] == (planes_of(final(x)@, final(z)@, m@, f@), rows(final(rx)@, final(rz)@)),
{
    let ghost mut h = seq![(planes_of(x@, z@, m@, f@), rows(rx@, rz@))];
    for k in 0..pairs.len()
        invariant
            k <= pairs.len(), w == width(n as int), in_range(pairs@, n as int),
            views(planes_of(x@, z@, m@, f@), rows(rx@, rz@), n as int),
            run(h, n as int, pairs@, k as int),
            h[0] == (planes_of(old(x)@, old(z)@, m@, f@), rows(old(rx)@, old(rz)@)),
            h[k as int] == (planes_of(x@, z@, m@, f@), rows(rx@, rz@)),
    {
        let (c, t) = pairs[k];
        assert(legal(gate(pairs@, k as int), n as int));
        check_cx(rx, rz, x, z, m, f, n, w, c.0, t.0);
        proof {
            let b = planes_of(x@, z@, m@, f@);
            let r = rows(rx@, rz@);
            advance(h, b, r, n as int, pairs@, k as int);
            h = h.push((b, r));
        }
    }
    Ghost(h)
}

// Execute the two passes in storage order, then reassemble the proof in
// circuit order. No history is allocated by the simulator.
pub(super) fn check_batch(
    n: usize, w: usize, pairs: &[(QubitId, QubitId)],
    rx: &mut [u64], rz: &mut [u64], sx: &mut [u64], sz: &mut [u64], sm: &[u64], si: &[u64],
    ux: &mut [u64], uz: &mut [u64], dx: &mut [u64], dz: &mut [u64], dm: &[u64], di: &[u64],
)
    requires
        w == width(n as int), in_range(pairs@, n as int),
        valid_dual(state(n as int, planes_of(old(sx)@, old(sz)@, sm@, si@), planes_of(old(dx)@, old(dz)@, dm@, di@)),
            rows(old(rx)@, old(rz)@), rows(old(ux)@, old(uz)@)),
    ensures paired_run(
        state(n as int, planes_of(old(sx)@, old(sz)@, sm@, si@), planes_of(old(dx)@, old(dz)@, dm@, di@)),
        state(n as int, planes_of(final(sx)@, final(sz)@, sm@, si@), planes_of(final(dx)@, final(dz)@, dm@, di@)),
        rows(final(rx)@, final(rz)@), rows(final(ux)@, final(uz)@), pairs@, pairs@.len() as int),
{
    let s = check_pass(rx, rz, sx, sz, sm, si, n, w, pairs);
    let d = check_pass(ux, uz, dx, dz, dm, di, n, w, pairs);
    proof { join(n as int, s@, d@, pairs@, pairs@.len() as int); }
}
} // verus!
