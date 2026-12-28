// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0
//! Check both storage updates for a packed Hadamard batch.
use super::bit;
use super::dense_views::transposed;
use vstd::prelude::*;

#[path = "../src/dense_stab/h.rs"]
mod h;

verus! {

proof fn toggle_bit(mask: u64, lane: u32)
    requires
        lane < 64,
    ensures
        forall|k: u32|
            k < 64 ==> #[trigger] bit(mask ^ (1u64 << lane), k) == (bit(mask, k) != (k == lane)),
{
    assert forall|k: u32| k < 64 implies #[trigger] bit(mask ^ (1u64 << lane), k) == (bit(mask, k)
        != (k == lane)) by {
        assert((((mask ^ (1u64 << lane)) >> k) & 1 != 0) == ((((mask >> k) & 1) != 0) != (k
            == lane))) by (bit_vector)
            requires
                k < 64,
                lane < 64,
        ;
    }
}

spec fn exchanged(x: Seq<u64>, z: Seq<u64>, after: Seq<u64>, base: int, done: int) -> bool {
    &&& after.len() == x.len()
    &&& forall|j: int|
        0 <= j < x.len() ==> #[trigger] after[j] == (if base <= j < base + done {
            z[j]
        } else {
            x[j]
        })
}

spec fn signed(
    x: Seq<u64>,
    z: Seq<u64>,
    before: Seq<u64>,
    after: Seq<u64>,
    base: int,
    done: int,
) -> bool {
    &&& after.len() == before.len()
    &&& forall|j: int|
        0 <= j < before.len() ==> #[trigger] after[j] == (if j < done {
            before[j] ^ (x[base + j] & z[base + j])
        } else {
            before[j]
        })
}

// Specify the selected bits from the other plane, not the kernel's XOR swap.
spec fn swapped(
    x: Seq<u64>,
    z: Seq<u64>,
    after: Seq<u64>,
    n: usize,
    width: usize,
    word: usize,
    mask: u64,
    done: int,
) -> bool {
    &&& after.len() == x.len()
    &&& forall|r: int, j: int|
        0 <= r < n && 0 <= j < width ==> #[trigger] after[r * width + j] == (if r < done && j
            == word {
            (x[r * width + j] & !mask) | (z[r * width + j] & mask)
        } else {
            x[r * width + j]
        })
}

proof fn row_slot(g: usize, n: usize, w: usize, word: usize)
    requires
        g < n,
        word < w,
    ensures
        g * w + word < n * w,
        forall|r: int, j: int|
            0 <= r < n && 0 <= j < w && #[trigger] (r * w + j) == g * w + word ==> r == g && j
                == word,
{
    assert(g * w + word < n * w) by (nonlinear_arith)
        requires
            g < n,
            word < w,
    ;
    assert forall|r: int, j: int|
        0 <= r < n && 0 <= j < w && #[trigger] (r * w + j) == g * w + word implies r == g && j
        == word by {
        assert(r == g) by (nonlinear_arith)
            requires
                0 <= j < w,
                word < w,
                r * w + j == g * w + word,
        ;
    }
}

proof fn exchange(a: u64, b: u64, mask: u64)
    ensures
        a ^ ((a ^ b) & mask) == (a & !mask) | (b & mask),
        b ^ ((a ^ b) & mask) == (b & !mask) | (a & mask),
{
    assert(a ^ ((a ^ b) & mask) == (a & !mask) | (b & mask)) by (bit_vector);
    assert(b ^ ((a ^ b) & mask) == (b & !mask) | (a & mask)) by (bit_vector);
}

// Stand-in for the transparent pecos_core tuple struct. The production
// loop only reads the field, with no calls to an unverified conversion.
#[derive(Copy, Clone)]
pub(crate) struct QubitId(pub(crate) usize);

fn snapshot(a: &[u64]) -> (s: Ghost<Seq<u64>>)
    ensures
        s@ == a@,
{
    Ghost(a@)
}

// Reference semantics of the first i targets. A repeated site cancels.
// H preserves X & Z, so every Y sign can be read from the input columns.
pub(crate) open spec fn odd(t: Seq<QubitId>, i: int, q: int) -> bool
    decreases i,
{
    i > 0 && (odd(t, i - 1, q) != (t[i - 1].0 == q))
}

pub(crate) open spec fn signs(x: Seq<u64>, z: Seq<u64>, m: Seq<u64>, t: Seq<QubitId>, i: int, j: int) -> u64
    decreases i,
{
    if i <= 0 {
        m[j]
    } else {
        let a = t[i - 1].0 * m.len() + j;
        signs(x, z, m, t, i - 1, j) ^ (x[a] & z[a])
    }
}

pub(crate) open spec fn columns_at(
    x: Seq<u64>,
    z: Seq<u64>,
    a: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
) -> bool {
    &&& a.len() == x.len()
    &&& forall|q: int, j: int|
        0 <= q < n && 0 <= j < w ==> #[trigger] a[q * w + j] == if odd(t, i, q) {
            z[q * w + j]
        } else {
            x[q * w + j]
        }
}

pub(crate) open spec fn signs_at(
    x: Seq<u64>,
    z: Seq<u64>,
    m: Seq<u64>,
    a: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
) -> bool {
    &&& a.len() == m.len()
    &&& forall|j: int| 0 <= j < m.len() ==> #[trigger] a[j] == signs(x, z, m, t, i, j)
}

proof fn advance_column(
    x: Seq<u64>,
    z: Seq<u64>,
    a: Seq<u64>,
    b: Seq<u64>,
    next: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
)
    requires
        0 <= i < t.len(),
        t[i].0 < n,
        x.len() == z.len() == n * w,
        columns_at(x, z, a, t, i, n, w),
        columns_at(z, x, b, t, i, n, w),
        exchanged(a, b, next, t[i].0 * w, w as int),
    ensures
        columns_at(x, z, next, t, i + 1, n, w),
{
    assert forall|q: int, j: int| 0 <= q < n && 0 <= j < w implies #[trigger] next[q * w + j]
        == if odd(t, i + 1, q) {
        z[q * w + j]
    } else {
        x[q * w + j]
    } by {
        let p = t[i].0;
        assert(0 <= q * w + j < n * w && (p * w <= q * w + j < p * w + w) == (q == p))
            by (nonlinear_arith)
            requires
                0 <= q < n,
                0 <= j < w,
        ;
        assert(odd(t, i + 1, q) == (odd(t, i, q) != (p == q)));
    }
}

proof fn advance_signs(
    x: Seq<u64>,
    z: Seq<u64>,
    m: Seq<u64>,
    a: Seq<u64>,
    b: Seq<u64>,
    prev: Seq<u64>,
    next: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
)
    requires
        0 <= i < t.len(),
        t[i].0 < n,
        m.len() == w,
        columns_at(x, z, a, t, i, n, w),
        columns_at(z, x, b, t, i, n, w),
        signs_at(x, z, m, prev, t, i),
        signed(a, b, prev, next, t[i].0 * w, w as int),
    ensures
        signs_at(x, z, m, next, t, i + 1),
{
    assert forall|j: int| 0 <= j < m.len() implies #[trigger] next[j] == signs(
        x,
        z,
        m,
        t,
        i + 1,
        j,
    ) by {
        let idx = t[i].0 * w + j;
        assert(a[idx] & b[idx] == x[idx] & z[idx]) by {
            let u = x[idx];
            let v = z[idx];
            assert(u & v == v & u) by (bit_vector);
        }
        assert(next[j] == prev[j] ^ (a[idx] & b[idx]));
    }
}

// A set bit in the pending word accounts for a column swap that has
// not yet reached the rows. Quantify over all lanes, including padding.
pub(crate) open spec fn rows_at(
    x: Seq<u64>,
    z: Seq<u64>,
    a: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
    word: int,
    mask: u64,
) -> bool {
    &&& a.len() == x.len()
    &&& forall|g: int, j: int, k: u32|
        0 <= g < n && 0 <= j < w && k < 64 ==> #[trigger] bit(a[g * w + j], k) == if odd(
            t,
            i,
            64 * j + k,
        ) != (j == word && bit(mask, k)) {
            bit(z[g * w + j], k)
        } else {
            bit(x[g * w + j], k)
        }
}

proof fn defer(
    x: Seq<u64>,
    z: Seq<u64>,
    a: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
    word: usize,
    mask: u64,
    next: u64,
)
    requires
        0 <= i < t.len(),
        word == t[i].0 / 64,
        rows_at(x, z, a, t, i, n, w, word as int, mask),
        forall|k: u32| k < 64 ==> #[trigger] bit(next, k) == (bit(mask, k) != (k == t[i].0 % 64)),
    ensures
        rows_at(x, z, a, t, i + 1, n, w, word as int, next),
{
    assert forall|g: int, j: int, k: u32| 0 <= g < n && 0 <= j < w && k < 64 implies #[trigger] bit(
        a[g * w + j],
        k,
    ) == if odd(t, i + 1, 64 * j + k) != (j == word && bit(next, k)) {
        bit(z[g * w + j], k)
    } else {
        bit(x[g * w + j], k)
    } by {
        assert((t[i].0 == 64 * j + k) == (j == word && k == t[i].0 % 64));
    }
}

proof fn flush(
    x: Seq<u64>,
    z: Seq<u64>,
    a: Seq<u64>,
    b: Seq<u64>,
    next: Seq<u64>,
    t: Seq<QubitId>,
    i: int,
    n: usize,
    w: usize,
    word: usize,
    mask: u64,
    next_word: int,
)
    requires
        rows_at(x, z, a, t, i, n, w, word as int, mask),
        rows_at(z, x, b, t, i, n, w, word as int, mask),
        swapped(a, b, next, n, w, word, mask, n as int),
    ensures
        rows_at(x, z, next, t, i, n, w, next_word, 0),
{
    assert forall|g: int, j: int, k: u32| 0 <= g < n && 0 <= j < w && k < 64 implies #[trigger] bit(
        next[g * w + j],
        k,
    ) == if odd(t, i, 64 * j + k) != (j == next_word && bit(0, k)) {
        bit(z[g * w + j], k)
    } else {
        bit(x[g * w + j], k)
    } by {
        assert(!bit(0, k)) by (bit_vector)
            requires
                k < 64,
        ;
        let u = a[g * w + j];
        let v = b[g * w + j];
        assert(bit((u & !mask) | (v & mask), k) == if bit(mask, k) {
            bit(v, k)
        } else {
            bit(u, k)
        }) by (bit_vector)
            requires
                k < 64,
        ;
    }
}

spec fn current(t: Seq<QubitId>, i: int) -> int {
    if i < t.len() {
        t[i].0 as int / 64
    } else {
        0
    }
}

// Relate the packed sign calculation to one generator. Each occurrence
// of Y contributes a minus, independently of every other site.
pub(crate) open spec fn y_parity(x: Seq<u64>, z: Seq<u64>, t: Seq<QubitId>, i: int, w: int, g: usize) -> bool
    decreases i,
{
    if i <= 0 {
        false
    } else {
        let index = t[i - 1].0 * w + g as int / 64;
        let lane = (g % 64) as u32;
        y_parity(x, z, t, i - 1, w, g) != (bit(x[index], lane) && bit(z[index], lane))
    }
}

pub(crate) proof fn sign_parity(x: Seq<u64>, z: Seq<u64>, m: Seq<u64>, t: Seq<QubitId>, i: int, g: usize)
    requires
        0 <= i <= t.len(),
        g as int / 64 < m.len(),
    ensures
        bit(signs(x, z, m, t, i, g as int / 64), (g % 64) as u32) == (bit(
            m[g as int / 64],
            (g % 64) as u32,
        ) != y_parity(x, z, t, i, m.len() as int, g)),
    decreases i,
{
    if i > 0 {
        sign_parity(x, z, m, t, i - 1, g);
        let index = t[i - 1].0 * m.len() + g as int / 64;
        let a = x[index];
        let b = z[index];
        let k = (g % 64) as u32;
        super::xor_bit(signs(x, z, m, t, i - 1, g as int / 64), a & b, k);
        assert(bit(a & b, k) == (bit(a, k) && bit(b, k))) by (bit_vector)
            requires
                k < 64,
        ;
    }
}

spec fn site(plane: Seq<u64>, n: usize, r: usize, q: usize) -> bool {
    bit(plane[r * ((n + 63) / 64) + q / 64], (q % 64) as u32)
}

// Both views swap the same live sites. Either choice in a padded row
// lane gives zero because both input planes are zero there.
proof fn preserve_transpose(
    rx: Seq<u64>,
    rz: Seq<u64>,
    cx: Seq<u64>,
    cz: Seq<u64>,
    rows: Seq<u64>,
    cols: Seq<u64>,
    targets: Seq<QubitId>,
    n: usize,
    w: usize,
)
    requires
        w == (n + 63) / 64,
        transposed(n as int, rx, cx),
        transposed(n as int, rz, cz),
        rows_at(rx, rz, rows, targets, targets.len() as int, n, w, 0, 0),
        columns_at(cx, cz, cols, targets, targets.len() as int, n, w),
    ensures
        transposed(n as int, rows, cols),
{
    assert forall|g: int, j: int, k: u32|
        0 <= g < n && 0 <= j < w && k < 64 implies
            #[trigger] bit(rows[g * w + j], k) == (64 * j + k < n &&
                bit(cols[(64 * j + k) * w + g / 64], (g % 64) as u32)) by {
        assert(!bit(0, k)) by (bit_vector) requires k < 64;
        let q = 64 * j + k;
        let lane = (g % 64) as u32;
        assert(bit(rx[g * w + j], k) == (q < n && bit(cx[q * w + g / 64], lane)));
        assert(bit(rz[g * w + j], k) == (q < n && bit(cz[q * w + g / 64], lane)));
    }
}

// Expose the entire signed batch to the global invariant proof.
pub(crate) fn apply(
    rx: &mut [u64],
    rz: &mut [u64],
    cx: &mut [u64],
    cz: &mut [u64],
    minus: &mut [u64],
    n: usize,
    targets: &[QubitId],
)
    requires
        old(minus)@.len() == (n + 63) / 64,
        old(rx)@.len() == old(rz)@.len() == old(cx)@.len() == old(cz)@.len() == n * old(
            minus,
        )@.len(),
        forall|i: int| 0 <= i < targets@.len() ==> #[trigger] targets@[i].0 < n,
    ensures
        columns_at(old(cx)@, old(cz)@, final(cx)@, targets@, targets@.len() as int, n, old(minus).len()),
        columns_at(old(cz)@, old(cx)@, final(cz)@, targets@, targets@.len() as int, n, old(minus).len()),
        signs_at(old(cx)@, old(cz)@, old(minus)@, final(minus)@, targets@, targets@.len() as int),
        rows_at(old(rx)@, old(rz)@, final(rx)@, targets@, targets@.len() as int, n, old(minus).len(), 0, 0),
        rows_at(old(rz)@, old(rx)@, final(rz)@, targets@, targets@.len() as int, n, old(minus).len(), 0, 0),
        transposed(n as int, old(rx)@, old(cx)@) && transposed(n as int, old(rz)@, old(cz)@)
            ==> transposed(n as int, final(rx)@, final(cx)@) && transposed(n as int, final(rz)@, final(cz)@),
{
    unsafe {
        h::batch(rx, rz, cx, cz, minus, n, targets);
    }
    proof {
        if transposed(n as int, old(rx)@, old(cx)@) && transposed(n as int, old(rz)@, old(cz)@) {
            preserve_transpose(old(rx)@, old(rz)@, old(cx)@, old(cz)@, rx@, cx@, targets@, n, minus.len());
            preserve_transpose(old(rz)@, old(rx)@, old(cz)@, old(cx)@, rz@, cz@, targets@, n, minus.len());
        }
    }
}

// Check agreement at any site, including sites outside the batch.
fn check_batch(
    rx: &mut [u64],
    rz: &mut [u64],
    cx: &mut [u64],
    cz: &mut [u64],
    minus: &mut [u64],
    n: usize,
    targets: &[QubitId],
    q: usize,
    g: usize,
)
    requires
        q < n,
        g < n,
        old(minus)@.len() == (n + 63) / 64,
        old(rx)@.len() == old(rz)@.len() == old(cx)@.len() == old(cz)@.len() == n * old(
            minus,
        )@.len(),
        forall|i: int| 0 <= i < targets@.len() ==> #[trigger] targets@[i].0 < n,
        site(old(rx)@, n, g, q) == site(old(cx)@, n, q, g),
        site(old(rz)@, n, g, q) == site(old(cz)@, n, q, g),
    ensures
        transposed(n as int, old(rx)@, old(cx)@) && transposed(n as int, old(rz)@, old(cz)@)
            ==> transposed(n as int, final(rx)@, final(cx)@) && transposed(n as int, final(rz)@, final(cz)@),
        site(final(rx)@, n, g, q) == site(final(cx)@, n, q, g),
        site(final(rz)@, n, g, q) == site(final(cz)@, n, q, g),
        bit(final(minus)@[g as int / 64], (g % 64) as u32) == (bit(
            old(minus)@[g as int / 64],
            (g % 64) as u32,
        ) != y_parity(
            old(cx)@,
            old(cz)@,
            targets@,
            targets@.len() as int,
            old(minus)@.len() as int,
            g,
        )),
{
    apply(rx, rz, cx, cz, minus, n, targets);
    proof {
        let lane = (q % 64) as u32;
        assert(!bit(0, lane)) by (bit_vector)
            requires
                lane < 64,
        ;
        sign_parity(old(cx)@, old(cz)@, old(minus)@, targets@, targets@.len() as int, g);
    }
}

} // verus!
