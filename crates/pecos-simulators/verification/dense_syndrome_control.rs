// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The controlled product on both ancilla sectors.
use super::*;

verus! {

use gather::tail;

pub(super) open spec fn factor_gate(axis: Pauli, q: int) -> Gate {
    Gate::Pauli(q, axis is X || axis is Y, axis is Y || axis is Z)
}

pub(super) open spec fn controlled(f: Ket, a: int, q: int, axis: Pauli) -> Ket {
    match axis {
        Pauli::X => apply(f, Gate::Cx(a, q)),
        Pauli::Y => apply(apply(apply(f, Gate::S(q, true)), Gate::Cx(a, q)), Gate::S(q, false)),
        Pauli::Z => apply(f, Gate::Cz(a, q)),
        Pauli::I => f,
    }
}

pub(super) proof fn column(f: Ket, a: int, q: int, axis: Pauli, x: Bits)
    requires 0 <= a < x.len(), 0 <= q < x.len(), a != q,
    ensures controlled(f, a, q, axis)(x) ==
        if x[a] { apply(f, factor_gate(axis, q))(x) } else { f(x) },
{
    local::twice(x, q);
    match axis {
        Pauli::Y => { if x[a] { if x[q] {} } else if x[q] {} },
        _ => {},
    }
}

pub(super) open spec fn sector(f: Ket, a: int, p: Signed) -> Ket {
    |x: Bits| if x[a] { exist::apply(p, f)(x) } else { f(x) }
}

proof fn z_sign(r: Signed, s: Signed, q: int, x: Bits, k: int)
    requires r.0.len() == s.0.len() == x.len(), 0 <= q < x.len(), 0 <= k <= x.len(),
        !r.0[q].z, s.0 == r.0.update(q, s.0[q]),
    ensures parity(s, x, k) == (parity(r, x, k) != (q < k && s.0[q].z && x[q])),
    decreases k,
{
    if k > 0 {
        z_sign(r, s, q, x, k-1);
        if q != k-1 { assert(s.0[k-1] == r.0[k-1]); }
    }
}

pub(super) proof fn prepend(f: Ket, t: Terms, n: int, k: int, x: Bits)
    requires valid(t, n), x.len() == n, 0 <= k < t.len(),
    ensures ({
        let (axis, q) = t[k];
        apply(exist::apply(tail(t, n, k+1), f), factor_gate(axis, q.0 as int))(x) ==
            exist::apply(tail(t, n, k), f)(x)
    }),
{
    gather::prepend(t, n, k);
    let r = tail(t, n, k+1);
    let s = tail(t, n, k);
    let q = t[k].1.0 as int;
    let g = factor_gate(t[k].0, q);
    let y = perm(g, x);
    let z = basis_flip(s, x);
    mono::inverse_at(g, x);
    assert(s.0 == r.0.update(q, s.0[q]));
    assert(z =~= basis_flip(r, y)) by {
        assert forall|j: int| 0 <= j < n implies #[trigger] z[j] == basis_flip(r, y)[j] by {
            if j == q { local::twice(x, q); }
            else { assert(y[j] == x[j]); }
        }
    }
    assert(z[q] == y[q]);
    z_sign(r, s, q, z, n);
    assert(compose(coeff(g, y), factor(r, z)) == factor(s, z));
    ket::turns(coeff(g, y), factor(r, z), f(z));
}

pub(super) proof fn start(f: Ket, t: Terms, n: int, a: int, b: State)
    requires 0 <= a < n == b.n, sound(b), represents(b, f),
    ensures represents(b, sector(f, a, tail(t, n, t.len() as int))),
        norm(sector(f, a, tail(t, n, t.len() as int)), n) == norm(f, n),
{
    gather::empty_tail(t, n);
    let h = sector(f, a, tail(t, n, t.len() as int));
    assert forall|x: Bits| x.len() == n implies #[trigger] f(x) == h(x) by {
        ket::diagonal(n, n, false, x, n);
    }
    projector::replace(b, f, h);
}

pub(super) proof fn grow(f: Ket, t: Terms, n: int, a: int, k: int, b: State)
    requires
        valid(t, n), separate(t, a), 0 <= k < t.len(), 0 <= a < n == b.n, sound(b),
        represents(b, controlled(sector(f, a, tail(t, n, k+1)), a, t[k].1.0 as int, t[k].0)),
    ensures represents(b, sector(f, a, tail(t, n, k))),
        norm(sector(f, a, tail(t, n, k)), n) ==
            norm(controlled(sector(f, a, tail(t, n, k+1)), a, t[k].1.0 as int, t[k].0), n),
{
    let r = tail(t, n, k+1);
    let u = sector(f, a, r);
    let q = t[k].1.0 as int;
    let g = factor_gate(t[k].0, q);
    let h = controlled(u, a, q, t[k].0);
    let v = sector(f, a, tail(t, n, k));
    assert forall|x: Bits| x.len() == n implies #[trigger] h(x) == v(x) by {
        column(u, a, q, t[k].0, x);
        assert(perm(g, x)[a] == x[a]);
        prepend(f, t, n, k, x);
    }
    projector::replace(b, h, v);
}

pub(super) proof fn forward(a: Frame, b: Frame, m: Mask, g: Gate, f: Ket)
    requires acted(a, b, g), fits(m, a.a.n), represents(corrected(a.a, m), f),
    ensures represents(corrected(b.a, m), apply(f, g)), sound(corrected(b.a, m)),
        norm(apply(f, g), a.a.n) == norm(f, a.a.n),
{
    let v = Frame { effect: Effect::Unitary(g), ..b };
    commute(a, v, m);
    gates::gate_step(corrected(a.a, m), Frame { a: corrected(b.a, m), ..v }, f);
}

// A data-only operator is the identity on the ancilla factor.
pub(super) proof fn leaves_wire(t: Terms, n: int, a: int, k: int)
    requires valid(t, n), separate(t, a), 0 <= a < n, 0 <= k <= t.len(),
    ensures tail(t, n, k).0.len() == n, !tail(t, n, k).0[a].x, !tail(t, n, k).0[a].z,
    decreases t.len()-k,
{
    if k == t.len() {
        gather::empty_tail(t, n);
    } else {
        gather::prepend(t, n, k);
        leaves_wire(t, n, a, k+1);
        assert(t[k].1.0 != a);
    }
}
} // verus!
