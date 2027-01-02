// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! A permutation and its phases act on the full ket. Prove the
//! corresponding Pauli intertwining identity for every basis column.
use super::*;

verus! {

pub(super) proof fn inverse_at(g: Gate, x: Bits)
    requires legal(g, x.len() as int),
    ensures perm(g, x).len() == x.len(), perm(g, perm(g, x)) == x,
{
    match g {
        Gate::Cx(c, t) => {
            local::twice(x, t);
            assert(toggle(x, t)[c] == x[c]);
        },
        Gate::Pauli(q, _, _) => { local::twice(x, q); },
        _ => {},
    }
}

// For CX the control and target corrections cancel when k reaches n.
// CZ contributes the two cross terms of its quadratic sign.
spec fn delta(g: Gate, p: Label, x: Bits, k: int) -> bool {
    match g {
        Gate::Cx(c, t) => ((c < k) != (t < k)) && x[c] && p[t].z,
        Gate::Cz(c, t) => (c < k && x[c] && p[t].x) != (t < k && x[t] && p[c].x),
        Gate::S(q, _) => q < k && x[q] && p[q].x,
        Gate::Pauli(q, a, _) => q < k && a && p[q].z,
        _ => false,
    }
}

pub(super) open spec fn moved(g: Gate, p: Signed) -> Signed { step(Effect::Unitary(g), p) }

proof fn parity_step(g: Gate, p: Signed, x: Bits, k: int)
    requires !(g is H), legal(g, x.len() as int), 0 <= k <= x.len() == p.0.len(),
    ensures parity(moved(g, p), perm(g, x), k) == (parity(p, x, k) != delta(g, p.0, x, k)),
    decreases k,
{
    if k > 0 {
        parity_step(g, p, x, k-1);
        let j = k-1;
        let y = perm(g, x);
        let t = moved(g, p);
        assert(t.0[j] == act(g, p.0)[j]);
        match g {
            Gate::Cx(c, r) => { assert(y[j] == (x[j] != (j == r && x[c]))); },
            Gate::Pauli(q, a, _) => { assert(y[j] == (x[j] != (j == q && a))); },
            _ => {},
        }
    }
}

pub(super) proof fn column(g: Gate, p: Signed, x: Bits)
    requires !(g is H), legal(g, x.len() as int), x.len() == p.0.len(),
    ensures
        flip(moved(g, p), perm(g, x)) == perm(g, flip(p, x)),
        compose(coeff(g, flip(p, x)), factor(p, x)) ==
            compose(factor(moved(g, p), perm(g, x)), coeff(g, x)),
{
    let n = x.len() as int;
    let y = perm(g, x);
    let r = flip(p, x);
    let t = moved(g, p);
    inverse_at(g, x);
    inverse_at(g, r);
    parity_step(g, p, x, n);
    assert(flip(t, y) =~= perm(g, r)) by {
        match g {
            Gate::Cx(c, j) => {
                assert(r[c] == (x[c] != p.0[c].x));
                assert forall|i: int| 0 <= i < n implies
                    #[trigger] flip(t, y)[i] == perm(g, r)[i] by {
                    assert(y[i] == (x[i] != (i == j && x[c])));
                    assert(perm(g, r)[i] == (r[i] != (i == j && r[c])));
                    assert(t.0[i].x == (p.0[i].x != (i == j && p.0[c].x)));
                }
            },
            _ => {},
        }
    }
    match g {
        Gate::Cz(c, j) => { assert(r[c] == (x[c] != p.0[c].x) && r[j] == (x[j] != p.0[j].x)); },
        Gate::Pauli(q, _, _) | Gate::S(q, _) => { assert(r[q] == (x[q] != p.0[q].x)); },
        _ => {},
    }
}

pub(super) proof fn transfer(f: Ket, g: Gate, p: Signed)
    requires legal(g, p.0.len() as int), !(g is H), fixes(f, p),
    ensures fixes(apply(f, g), moved(g, p)),
{
    let t = moved(g, p);
    assert forall|y: Bits| y.len() == p.0.len() implies #[trigger] eigen(apply(f, g), t, y) by {
        inverse_at(g, y);
        let x = perm(g, y);
        column(g, p, x);
        inverse_at(g, flip(p, x));
        assert(eigen(f, p, x));
        ket::turns(coeff(g, flip(p, x)), factor(p, x), f(x));
        ket::turns(factor(t, y), coeff(g, x), f(x));
    }
}

pub(super) proof fn preserve(f: Ket, n: int, g: Gate)
    requires legal(g, n), !(g is H),
    ensures norm(apply(f, g), n) == norm(f, n),
{
    let q = match g {
        Gate::Cx(_, t) | Gate::Cz(_, t) | Gate::Pauli(t, _, _) | Gate::S(t, _) => t,
        _ => 0int,
    };
    let v = apply(f, g);
    assert forall|x: Bits| x.len() == n && !x[q] implies
        #[trigger] isometry::equal_pair(f, v, x, q) by {
        local::twice(x, q);
        let y = toggle(x, q);
        mass::invariant(coeff(g, perm(g, x)), f(perm(g, x)));
        mass::invariant(coeff(g, perm(g, y)), f(perm(g, y)));
        if let Gate::Cx(c, t) = g { assert(x[c] == y[c]); }
    }
    isometry::split_sum(f, n, q, v, seq![]);
}

} // verus!
