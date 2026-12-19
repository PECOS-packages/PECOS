// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Check the production DenseStabColOnly CX update with `just verus`.
//! The caller supplies the allocated plane lengths and distinct qubits
//! inside the register. The same proof applies to stabilizer and
//! destabilizer planes. No sign storage is passed into the kernel.
#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/dense_stab_variants/cx.rs"]
mod cx;

verus! {

// Range preconditions for the unchecked loads and stores. The driver
// derives both containment and disjointness from the public gate bounds.
spec fn valid(d: Seq<u64>, w: usize, c: usize, t: usize) -> bool {
    &&& 0 < w
    &&& c * w + w <= d.len()
    &&& t * w + w <= d.len()
    &&& (c * w + w <= t * w || t * w + w <= c * w)
}

// Only the first n destination words have changed. For a completed
// column n is the width. Every other word retains its original value.
spec fn updated(before: Seq<u64>, after: Seq<u64>, a: int, b: int, n: int) -> bool {
    &&& after.len() == before.len()
    &&& forall|j: int|
        0 <= j < before.len() ==> #[trigger] after[j] == if b <= j < b + n {
            before[j] ^ before[a + (j - b)]
        } else {
            before[j]
        }
}

spec fn changed(before: Seq<u64>, after: Seq<u64>, w: usize, c: usize, t: usize) -> bool {
    updated(before, after, c * w, t * w, w as int)
}

// One generator, restricted to the two qubits. In the X-before-Z basis
// the label is i^p X_c^xc X_t^xt Z_c^zc Z_t^zt, including when X and Z
// overlap. The scalar i^p factors out of both sides of conjugation.
struct Row {
    xc: bool,
    xt: bool,
    zc: bool,
    zt: bool,
}

spec fn conjugate(r: Row) -> Row {
    Row { xc: r.xc, xt: r.xt != r.xc, zc: r.zc != r.zt, zt: r.zt }
}

spec fn sign(r: Row, c: bool, t: bool) -> bool {
    (r.zc && c) != (r.zt && t)
}

// The two output bits and the minus sign agree on every basis state:
// applying CX, the input generator, then CX equals the transformed generator.
proof fn basis_action(r: Row, c: bool, t: bool)
    ensures
        (c != r.xc) == (c != conjugate(r).xc),
        (((t != c) != r.xt) != (c != r.xc)) == (t != conjugate(r).xt),
        sign(r, c, t != c) == sign(conjugate(r), c, t),
{
}

// For arbitrary generators, z.x' is invariant. In both directions this
// preserves the symplectic pairing, including between the two tableaux.
proof fn pairing(a: Row, b: Row)
    ensures
        sign(a, b.xc, b.xt) == sign(conjugate(a), conjugate(b).xc, conjugate(b).xt),
{
}

spec fn bit(word: u64, k: u32) -> bool {
    (word >> k) & 1 != 0
}

proof fn xor_bit(a: u64, b: u64, k: u32)
    requires
        k < 64,
    ensures
        bit(a ^ b, k) == (bit(a, k) != bit(b, k)),
{
    assert((((a ^ b) >> k) & 1 != 0) == ((((a >> k) & 1) != 0) != (((b >> k) & 1) != 0)))
        by (bit_vector);
}

spec fn row(x: Seq<u64>, z: Seq<u64>, a: int, b: int, k: u32) -> Row {
    Row { xc: bit(x[a], k), xt: bit(x[b], k), zc: bit(z[a], k), zt: bit(z[b], k) }
}

// Express the caller's register bounds in terms of packed column spans.
proof fn spans(d: Seq<u64>, n: usize, w: usize, c: usize, t: usize)
    requires
        c < n,
        t < n,
        c != t,
        0 < w,
        d.len() == n * w,
    ensures
        valid(d, w, c, t),
{
    assert(c * w + w <= n * w && t * w + w <= n * w && (c * w + w <= t * w || t * w + w <= c * w))
        by (nonlinear_arith)
        requires
            c < n,
            t < n,
            c != t,
            0 < w,
    ;
}

// Require the complete production contract. Word i and bit k select an
// arbitrary generator, including every unused lane of the last word.
fn check_cx(x: &mut [u64], z: &mut [u64], n: usize, w: usize, c: usize, t: usize, i: usize, k: u32)
    requires
        c < n,
        t < n,
        c != t,
        w == (n + 63) / 64,
        i < w,
        k < 64,
        old(x)@.len() == n * w,
        old(z)@.len() == n * w,
    ensures
        changed(old(x)@, final(x)@, w, c, t),
        changed(old(z)@, final(z)@, w, t, c),
        row(final(x)@, final(z)@, c * w + i, t * w + i, k) == conjugate(
            row(old(x)@, old(z)@, c * w + i, t * w + i, k),
        ),
{
    proof {
        spans(old(x)@, n, w, c, t);
    }
    unsafe {
        cx::apply(x, z, w, c, t);
    }
    proof {
        let a = c * w + i;
        let b = t * w + i;
        xor_bit(old(x)@[b], old(x)@[a], k);
        xor_bit(old(z)@[a], old(z)@[b], k);
    }
}

proof fn zero_padding(r: Row)
    requires
        !r.xc,
        !r.xt,
        !r.zc,
        !r.zt,
    ensures
        conjugate(r) == r,
{
}

} // verus!
