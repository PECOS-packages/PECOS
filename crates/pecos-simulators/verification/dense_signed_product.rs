// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The deterministic kernel evaluates the selected product on |0...0>.
//! Recover the full signed Pauli, including the sign of its real phase.
use super::*;
use crate::mz_selection::{bit, clear_lowest, shift, suffix};
verus! {

spec fn accum(a: State, m: Seq<u64>, k: int) -> Signed
    decreases k,
{
    if k <= 0 { z_at(a.n, a.n, false) } else {
        let r = accum(a, m, k-1);
        if selected(m, k-1) { multiply(generator(a, k-1, false), r) } else { r }
    }
}

proof fn span(a: State, m: Seq<u64>, f: Ket, k: int)
    requires a.n > 0, padded(m, a.n), stabilized(a, f, a.n), 0 <= k <= 64*m.len(),
    ensures
        accum(a, m, k).0.len() == a.n,
        accum(a, m, k).0 == support(tableau(a), m, if k < a.n { k } else { a.n }),
        fixes(f, accum(a, m, k)),
    decreases k,
{
    if k == 0 {
        ket::identity(a.n, f);
    } else {
        span(a, m, f, k-1);
        if selected(m, k-1) {
            assert(k <= a.n);
            ket::both(f, generator(a, k-1, false), accum(a, m, k-1));
        }
    }
}

spec fn xs(p: Signed) -> Bits {
    Seq::new(p.0.len(), |i: int| p.0[i].x)
}

spec fn power(p: Signed) -> int { exponent(p.1.0, p.1.1) }

proof fn dots(a: State, r: Signed, w: int, j: u32, k: int)
    requires 0 <= k <= a.n == r.0.len(), w >= 0, j < 64,
    ensures
        crate::dot(xs(r), a.s.z, width(a.n), w, j, k) % 2 ==
            crosses(generator(a, 64*w+j, false).0, r.0, k) as int,
    decreases k,
{
    if k > 0 {
        dots(a, r, w, j, k-1);
        assert(xs(r)[k-1] == r.0[k-1].x);
        assert(generator(a, 64*w+j, false).0[k-1].z ==
            bit(a.s.z[(k-1)*width(a.n)+w], j));
    }
}

// Scalar signs were added for the entire word before scanning its set
// bits. Carry just the unconsumed signs as an offset to the exponent.
spec fn offset(a: State, m: Seq<u64>, w: int, j: int) -> int {
    crate::scalar(suffix(m[w], j), suffix(a.s.minus[w], j), suffix(a.s.imag[w], j))
}

spec fn current(a: State, m: Seq<u64>, w: int, j: int) -> Action {
    let r = accum(a, m, 64*w+j);
    Action { basis: xs(r), phase: (power(r) + offset(a, m, w, j)) % 4 }
}

proof fn lane(a: State, m: Seq<u64>, f: Ket, w: int, j: int)
    requires a.n > 0, padded(m, a.n), stabilized(a, f, a.n), 0 <= w < m.len(), 0 <= j < 64,
    ensures current(a, m, w, j+1) == if bit(m[w], j as u32) {
        crate::act(a.s.x, a.s.z, width(a.n), w, j as u32, current(a, m, w, j))
    } else { current(a, m, w, j) },
{
    let i = 64*w+j;
    assert(i / 64 == w && i % 64 == j);
    shift(m[w], j);
    shift(a.s.minus[w], j);
    shift(a.s.imag[w], j);
    if suffix(m[w], j) == 0 {
        assert(0u64 >> 0 == 0 && 0u64 & 1 == 0) by (bit_vector);
    }
    if selected(m, i) {
        let r = accum(a, m, i);
        let l = generator(a, i, false);
        span(a, m, f, i);
        dots(a, r, w, j as u32, a.n);
        ket::exponent_product(l, r);
        assert(accum(a, m, i+1) == multiply(l, r));
        assert(crate::flip(xs(r), a.s.x, width(a.n), w, j as u32) =~= xs(multiply(l, r)));
        assert(offset(a, m, w, j) == power(l) + offset(a, m, w, j+1));
    }
}


spec fn rest(mask: u64, left: u64, j: int) -> bool {
    forall|k: u32| k < 64 ==> #[trigger] bit(left, k) == (j <= k && bit(mask, k))
}

proof fn low(mask: u64, left: u64, j: u32)
    requires j < 64, rest(mask, left, j as int), bit(mask, j),
    ensures left != 0, left.trailing_zeros() == j, rest(mask, left ^ (1u64 << j), j+1),
{
    assert(bit(left, j));
    assert((0u64 >> j) & 1 == 0) by (bit_vector);
    let i = left.trailing_zeros();
    clear_lowest(left, i);
    assert(i >= j);
    if i > j { assert((left >> j) & 1 == 0); }
    assert forall|k: u32| k < 64 implies #[trigger] bit(left ^ (1u64 << j), k) ==
        (j+1 <= k && bit(mask, k)) by {
        assert(bit(left, k) == (j <= k && bit(mask, k)));
    }
}

proof fn scan(a: State, m: Seq<u64>, f: Ket, w: int, j: int, left: u64)
    requires
        a.n > 0, padded(m, a.n), stabilized(a, f, a.n), 0 <= w < m.len(),
        0 <= j <= 64, rest(m[w], left, j),
    ensures
        crate::block(a.s.x, a.s.z, width(a.n), w, left, current(a, m, w, j)) == current(a, m, w, 64),
    decreases 64-j,
{
    if j == 64 {
        if left != 0 { clear_lowest(left, left.trailing_zeros()); }
    } else {
        lane(a, m, f, w, j);
        if bit(m[w], j as u32) {
            low(m[w], left, j as u32);
            scan(a, m, f, w, j+1, left ^ (1u64 << (j as u32)));
        } else {
            assert forall|k: u32| k < 64 implies #[trigger] bit(left, k) ==
                (j+1 <= k && bit(m[w], k)) by {
                if k == j {}
            }
            scan(a, m, f, w, j+1, left);
        }
    }
}

proof fn words(a: State, m: Seq<u64>, f: Ket, k: int)
    requires a.n > 0, padded(m, a.n), stabilized(a, f, a.n), 0 <= k <= m.len(),
    ensures ({
        let p = accum(a, m, 64*k);
        crate::product(a.n, m, a.s.minus, a.s.imag, a.s.x, a.s.z, k) ==
            (Action { basis: xs(p), phase: power(p) })
    }),
    decreases k,
{
    if k == 0 {
        assert(xs(z_at(a.n, a.n, false)) =~= Seq::new(a.n as nat, |_: int| false));
    } else {
        let w = k-1;
        words(a, m, f, w);
        assert forall|x: u64| #[trigger] suffix(x, 0) == x by {
            assert(x >> 0 == x) by (bit_vector);
        }
        scan(a, m, f, w, 0, m[w]);
        assert(offset(a, m, w, 64) == 0);
        assert(0 <= power(accum(a, m, 64*k)) < 4);
    }
}

pub(super) proof fn fixed(a: State, f: Ket, q: int, m: MeasurementResult)
    requires sound(a), stabilized(a, f, a.n), read(a, a, q, m), m.is_deterministic,
    ensures fixes(f, z_at(a.n, q, m.outcome)),
{
    usable(a, q);
    let mask = column(a.d.x, a.n, q);
    let w = width(a.n);
    words(a, mask, f, w);
    span(a, mask, f, 64*w);
    assert(accum(a, mask, 64*w) == z_at(a.n, q, m.outcome));
}

} // verus!
