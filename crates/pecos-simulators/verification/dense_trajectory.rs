// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Composition on any contiguous interval of a checked history.
//! Includes internal reads and arbitrary input stabilizer states.
use super::*;

verus! {

pub(super) open spec fn weight(w: Word, k: int) -> real
    decreases k,
{
    if k <= 0 { 1real } else {
        let p = weight(w, k-1);
        match w[k-1] {
            Effect::Read(_, m) => p * probability(m, m.outcome),
            _ => p,
        }
    }
}

pub(super) proof fn trajectory(h: Seq<Frame>, i: int, f: Ket, w: Word, k: int)
    requires
        chain(h), 1 <= i <= i+w.len() <= h.len(), 0 <= k <= w.len(),
        actions(h).subrange(i, i+w.len()) == w, represents(h[i-1].a, f),
    ensures ({
        let n = h[i-1].a.n;
        let b = h[i+k-1];
        let g = evolve(f, w, k);
        &&& sound(b.a) && b.a.n == n && represents(b.a, g)
        &&& weight(w, k) == norm(g, n) / norm(f, n) && weight(w, k) > 0real
        &&& gates_only(w) ==> b.tape == h[i-1].tape && norm(g, n) == norm(f, n)
    }),
    decreases k,
{
    let n = h[i-1].a.n;
    if k == 0 {
        if i > 1 { assert(transition(h[i-2].a, h[i-1])); }
        sample::chain_rule(norm(f, n), norm(f, n), norm(f, n));
    } else {
        trajectory(h, i, f, w, k-1);
        let j = i+k-1;
        let g = evolve(f, w, k-1);
        assert(transition(h[j-1].a, h[j]));
        assert(linked(h[j-1], h[j]));
        assert(w[k-1] == actions(h)[j]);
        if let Effect::Read(q, m) = w[k-1] {
            measurement(h[j-1].a, h[j].a, q, m, g);
            assert(born(g, n, q, m.outcome) == probability(m, m.outcome));
            sample::chain_rule(norm(f, n), norm(g, n), norm(project(g, q, m.outcome), n));
        } else {
            gates::gate_step(h[j-1].a, h[j], g);
        }
    }
}

} // verus!
