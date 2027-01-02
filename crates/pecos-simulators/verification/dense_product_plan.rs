// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Translate a sparse tensor product to a Z on the first site.
use super::*;

verus! {

pub(super) type Terms = Seq<(Pauli, QubitId)>;

pub(super) open spec fn valid(t: Terms, n: int) -> bool {
    &&& forall|i: int| 0 <= i < t.len() ==> {
        let a = #[trigger] t[i];
        a.1.0 < n && !(a.0 is I)
    }
    &&& forall|i: int, j: int| 0 <= i < j < t.len() ==> (#[trigger] t[i]).1.0 < (#[trigger] t[j]).1.0
}

spec fn site(axis: Pauli) -> Site {
    Site { x: axis is X || axis is Y, z: axis is Z || axis is Y }
}

// Each sparse factor occupies a distinct site. Each Y contributes i
// because the tableau represents a string as phase times X^x Z^z.
pub(super) closed spec fn tail(t: Terms, n: int, k: int) -> Signed
    decreases t.len()-k,
{
    if k >= t.len() { z_at(n, n, false) } else {
        let r = tail(t, n, k+1);
        let a = t[k];
        (r.0.update(a.1.0 as int, site(a.0)), compose(r.1, (false, a.0 is Y)))
    }
}

pub(super) open spec fn observable(t: Terms, n: int) -> Signed {
    tail(t, n, 0)
}

pub(super) closed spec fn remaining(t: Terms, n: int, k: int) -> Signed {
    let p = tail(t, n, k);
    if k == 0 { p } else { (p.0.update(t[0].1.0 as int, site(Pauli::Z)), p.1) }
}

proof fn sparse(t: Terms, n: int, k: int, j: int)
    requires valid(t, n), n > 0, 0 <= j < k <= t.len(),
    ensures tail(t, n, k).0.len() == n, tail(t, n, k).0[t[j].1.0 as int] == site(Pauli::I),
    decreases t.len()-k,
{
    if k < t.len() {
        sparse(t, n, k+1, j);
        assert(t[j].1.0 < t[k].1.0);
    }
}

pub(super) open spec fn walk(w: Seq<Pulse>, p: Signed, k: int) -> Signed
    decreases k,
{
    if k <= 0 { p } else { moved(w[k-1], walk(w, p, k-1)) }
}

pub(super) open spec fn allowed(w: Seq<Pulse>, n: int) -> bool {
    forall|j: int| 0 <= j < w.len() ==> permitted(#[trigger] w[j], n)
}

pub(super) open spec fn ready_plan(t: Terms, n: int, w: Seq<Pulse>) -> bool {
    allowed(w, n) && walk(w, observable(t, n), w.len() as int) == z_at(n, t[0].1.0 as int, false)
}

pub(super) open spec fn built(t: Terms, n: int, w: Seq<Pulse>, k: int) -> bool {
    allowed(w, n) && walk(w, observable(t, n), w.len() as int) == remaining(t, n, k)
}

proof fn prefix(w: Seq<Pulse>, p: Signed, u: Pulse, k: int)
    requires 0 <= k <= w.len(),
    ensures walk(w.push(u), p, k) == walk(w, p, k),
    decreases k,
{
    if k > 0 { prefix(w, p, u, k-1); }
}

proof fn push(w: Seq<Pulse>, p: Signed, u: Pulse, n: int)
    requires allowed(w, n), permitted(u, n),
    ensures allowed(w.push(u), n),
        walk(w.push(u), p, w.len() as int+1) == moved(u, walk(w, p, w.len() as int)),
{
    prefix(w, p, u, w.len() as int);
    assert forall|i: int| 0 <= i < w.len()+1 implies permitted(#[trigger] w.push(u)[i], n) by {
        if i < w.len() { assert(w.push(u)[i] == w[i]); }
    }
}

// S-dagger takes Y to X, including its factor i. H then takes X to Z.
proof fn rotate(p: Signed, q: QubitId, axis: Pauli)
    requires q.0 < p.0.len(), p.0[q.0 as int] == site(axis), !(axis is I),
    ensures ({
        let s = if axis is Y { moved(Pulse::Phase(q), p) } else { p };
        let h = if axis is Z { s } else { moved(Pulse::H(q), s) };
        &&& h.0 == p.0.update(q.0 as int, site(Pauli::Z))
        &&& compose(h.1, (false, axis is Y)) == p.1
    }),
{
    reveal_with_fuel(y_count, 2);
    reveal_with_fuel(hadamard::odd, 2);
    let s = if axis is Y { moved(Pulse::Phase(q), p) } else { p };
    let h = if axis is Z { s } else { moved(Pulse::H(q), s) };
    assert(h.0 =~= p.0.update(q.0 as int, site(Pauli::Z)));
}

pub(super) proof fn next(t: Terms, n: int, w: Seq<Pulse>, z: Seq<Pulse>, k: int)
    requires
        0 <= k < t.len(), valid(t, n), built(t, n, w, k),
        ({
            let (a, q) = t[k];
            let s = if a is Y { w.push(Pulse::Phase(q)) } else { w };
            let h = if a is X || a is Y { s.push(Pulse::H(q)) } else { s };
            z == if k != 0 { h.push(Pulse::Parity(q, t[0].1)) } else { h }
        }),
    ensures built(t, n, z, k+1),
{
    let (a, q) = t[k];
    let c = q.0 as int;
    let pivot = t[0].1;
    let j = pivot.0 as int;
    let p = remaining(t, n, k);
    let f = observable(t, n);
    sparse(t, n, k+1, k);
    if k > 0 { assert(j < c); }
    rotate(p, q, a);
    if a is Y { push(w, f, Pulse::Phase(q), n); }
    let s = if a is Y { w.push(Pulse::Phase(q)) } else { w };
    if a is X || a is Y { push(s, f, Pulse::H(q), n); }
    let h = if a is X || a is Y { s.push(Pulse::H(q)) } else { s };
    let r = walk(h, f, h.len() as int);
    assert(r.0 == p.0.update(c, site(Pauli::Z)));
    assert(r.1 == tail(t, n, k+1).1);
    if k > 0 { push(h, f, Pulse::Parity(q, pivot), n); }
    assert(walk(z, f, z.len() as int).0 =~= remaining(t, n, k+1).0);
}

pub(super) proof fn finish(t: Terms, n: int, w: Seq<Pulse>)
    requires t.len() > 0, valid(t, n), built(t, n, w, t.len() as int),
    ensures ready_plan(t, n, w),
{
    assert(remaining(t, n, t.len() as int).0 =~= target(n, t[0].1.0 as int));
}

pub(super) proof fn begin(t: Terms, n: int)
    requires valid(t, n), n > 0,
    ensures
        built(t, n, seq![], 0), observable(t, n).0.len() == n,
        t.len() == 0 ==> observable(t, n) == z_at(n, n, false),
{
    if t.len() > 0 { sparse(t, n, 1, 0); }
}

pub(super) proof fn size(w: Seq<Pulse>, p: Signed, k: int)
    requires 0 <= k <= w.len(),
    ensures walk(w, p, k).0.len() == p.0.len(),
    decreases k,
{
    if k > 0 { size(w, p, k-1); }
}

// The syndrome circuit visits the sparse factors from right to left.
// Its next factor is disjoint from all sites already visited.
pub(super) proof fn prepend(t: Terms, n: int, k: int)
    requires valid(t, n), 0 <= k < t.len(),
    ensures ({
        let (axis, q) = t[k];
        let p = tail(t, n, k);
        let r = tail(t, n, k+1);
        let s = Site { x: axis is X || axis is Y, z: axis is Y || axis is Z };
        &&& r.0.len() == n && !r.0[q.0 as int].x && !r.0[q.0 as int].z
        &&& p.0 == r.0.update(q.0 as int, s)
        &&& p.1 == compose(r.1, (false, axis is Y))
    }),
{
    sparse(t, n, k+1, k);
}

pub(super) proof fn empty_tail(t: Terms, n: int)
    ensures tail(t, n, t.len() as int) == z_at(n, n, false),
{}
} // verus!
