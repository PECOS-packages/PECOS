// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Norm preservation by pairing amplitudes that differ only at q.
//! This includes entanglement with any number of spectator qubits.
use super::*;

verus! {

#[verifier::nonlinear]
proof fn sum_squares(a: real, b: real)
    ensures
        ((a-b)/2real)*((a-b)/2real) + ((a+b)/2real)*((a+b)/2real) == (a*a+b*b)/2real,
        (a-b)*(a-b) + (a+b)*(a+b) == (a*a+b*b)+(a*a+b*b),
{}

proof fn scale(z: C, d: bool)
    ensures square(half(add(z, turn((d, true), z)))) == square(z)/2real,
{
    sum_squares(z.0, z.1);
    sum_squares(z.1, z.0);
}

proof fn butterfly(a: C, b: C, d: bool)
    ensures
        square(row_value(Op::H(d), false, a, b)) +
        square(row_value(Op::H(d), true, b, a)) == square(a) + square(b),
{
    scale(add(a, b), d);
    scale(add(turn((true, false), b), a), d);
    sum_squares(a.0, b.0);
    sum_squares(a.1, b.1);
}

pub(super) open spec fn equal_pair(f: Ket, g: Ket, x: Bits, q: int) -> bool {
    let y = toggle(x, q);
    square(g(x)) + square(g(y)) == square(f(x)) + square(f(y))
}

pub(super) open spec fn paired_mass(f: Ket, g: Ket, n: int, q: int) -> bool {
    forall|x: Bits| x.len() == n && !x[q] ==> #[trigger] equal_pair(f, g, x, q)
}

proof fn pair_sum(f: Ket, n: int, q: int, g: Ket, x: Bits)
    requires paired_mass(f, g, n, q), 0 <= q < x.len() <= n, !x[q],
    ensures ({
        let y = toggle(x, q);
        sum(g, n, x) + sum(g, n, y) == sum(f, n, x) + sum(f, n, y)
    }),
    decreases n-x.len(),
{
    local::twice(x, q);
    let y = toggle(x, q);
    if x.len() == n {
        assert(equal_pair(f, g, x, q));
    } else {
        assert(y.push(false) =~= toggle(x.push(false), q));
        assert(y.push(true) =~= toggle(x.push(true), q));
        pair_sum(f, n, q, g, x.push(false));
        pair_sum(f, n, q, g, x.push(true));
    }
}

pub(super) proof fn split_sum(f: Ket, n: int, q: int, g: Ket, x: Bits)
    requires paired_mass(f, g, n, q), x.len() <= q < n,
    ensures sum(g, n, x) == sum(f, n, x),
    decreases q-x.len(),
{
    if x.len() == q {
        assert(toggle(x.push(false), q) =~= x.push(true));
        pair_sum(f, n, q, g, x.push(false));
    } else {
        split_sum(f, n, q, g, x.push(false));
        split_sum(f, n, q, g, x.push(true));
    }
}

pub(super) proof fn preserve(f: Ket, n: int, q: int, u: Op)
    requires rotation(u), 0 <= q < n,
    ensures norm(on(f, q, u), n) == norm(f, n),
{
    let g = on(f, q, u);
    assert forall|x: Bits| x.len() == n && !x[q] implies #[trigger] equal_pair(f, g, x, q) by {
        local::twice(x, q);
        let y = toggle(x, q);
        match u {
            Op::H(d) => { butterfly(f(x), f(y), d); },
            Op::S(d) => { mass::invariant((d, true), f(y)); },
            _ => {},
        }
    }
    split_sum(f, n, q, g, seq![]);
}

} // verus!
