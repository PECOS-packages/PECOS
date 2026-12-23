// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Verify the Rust kernels used by F2Matrix::mul and F2Matrix::transpose.
//! Inputs have one row per matrix row and exactly ceil(width / 64) words
//! per row. High padding bits may be arbitrary. Outputs have zero padding.
//! The independent scalar definition folds AND with XOR over logical bits.
//! Rust callers still supply the dimensions and maintain the packed shape.
#![feature(proc_macro_hygiene)]
use vstd::bits::nat_count_ones;
use vstd::prelude::*;
#[path = "../src/pauli_sequence/packed.rs"]
mod packed;
#[path = "../../pecos-simulators/verification/set_bits.rs"]
mod set_bits;

verus! {

spec fn bit(r: Seq<u64>, i: int) -> bool {
    (r[i / 64] & (1u64 << (i % 64))) != 0
}

spec fn clear_tail(r: Seq<u64>, width: int) -> bool {
    forall|i: int| width <= i < 64 * r.len() ==> !bit(r, i)
}

// A scalar definition, independent of popcount, word grouping or iteration order.
spec fn dot(a: Seq<u64>, b: Seq<u64>, n: int) -> bool
    decreases n,
{
    if n <= 0 {
        false
    } else {
        dot(a, b, n - 1) != (bit(a, n - 1) && bit(b, n - 1))
    }
}

spec fn odd(x: u64) -> bool {
    x.count_ones() % 2 == 1
}

spec fn low(x: u64) -> bool {
    x & 1 != 0
}

proof fn popcount_step(x: u64)
    ensures
        x.count_ones() == (if low(x) {
            1int
        } else {
            0int
        }) + (x / 2).count_ones() as int,
{
    assert((x & 1) == x % 2) by (bit_vector);
    vstd::bits::lemma_unsigned_int_max_is_pow2_minus_1();
    vstd::bits::lemma_nat_count_ones_bound(x as nat, 64);
    vstd::bits::lemma_nat_count_ones_bound((x / 2) as nat, 64);
    assert(x.count_ones() == nat_count_ones(x as nat));
    assert((x / 2).count_ones() == nat_count_ones((x / 2) as nat));
    reveal_with_fuel(nat_count_ones, 2);
}

proof fn parity_step(x: u64)
    ensures
        odd(x) == (low(x) != odd(x / 2)),
{
    popcount_step(x);
}

// At lane k, the remaining count is the suffix of the current word.
proof fn lanes(a: Seq<u64>, b: Seq<u64>, w: int, k: u64, x: u64, y: u64)
    requires
        0 <= w < a.len(),
        w < b.len(),
        k < 64,
        a[w] == x,
        b[w] == y,
    ensures
        dot(a, b, 64 * w + 64) == (dot(a, b, 64 * w + k) != odd((x & y) >> k)),
    decreases 64 - k,
{
    let t = (x & y) >> k;
    parity_step(t);
    assert(((((x & y) >> k) & 1) != 0) == ((x & (1u64 << k)) != 0 && (y & (1u64 << k)) != 0))
        by (bit_vector);
    assert(low(t) == (bit(a, 64 * w + k) && bit(b, 64 * w + k)));
    assert(dot(a, b, 64 * w + k + 1) == (dot(a, b, 64 * w + k) != low(t)));
    if k == 63 {
        assert(((x & y) >> 63u64) / 2 == 0) by (bit_vector);
        assert(0u64.count_ones() == 0) by (compute);
    } else {
        assert(((x & y) >> k) / 2 == (x & y) >> (add(k, 1u64))) by (bit_vector)
            requires
                k < 63,
        ;
        lanes(a, b, w, (k + 1) as u64, x, y);
    }
}

proof fn fold_word(a: Seq<u64>, b: Seq<u64>, w: int, p: u32)
    requires
        0 <= w < a.len(),
        w < b.len(),
        p == dot(a, b, 64 * w) as u32,
    ensures
        p ^ ((a[w] & b[w]).count_ones() & 1) == dot(a, b, 64 * (w + 1)) as u32,
{
    let x = a[w];
    let y = b[w];
    let count = (x & y).count_ones();
    lanes(a, b, w, 0, x, y);
    assert(((x & y) >> 0u64) == (x & y)) by (bit_vector);
    assert((count & 1) == count % 2) by (bit_vector);
    assert(0u32 ^ 0u32 == 0 && 0u32 ^ 1u32 == 1 && 1u32 ^ 0u32 == 1 && 1u32 ^ 1u32 == 0)
        by (bit_vector);
}

proof fn trim(a: Seq<u64>, b: Seq<u64>, width: int, n: int)
    requires
        0 <= width <= n <= 64 * b.len(),
        clear_tail(b, width),
    ensures
        dot(a, b, n) == dot(a, b, width),
    decreases n - width,
{
    if width < n {
        assert(!bit(b, n - 1));
        trim(a, b, width, n - 1);
    }
}

type Rows = Seq<Vec<u64>>;

type Grid = spec_fn(int, int) -> bool;

spec fn shape(a: Rows, h: int, w: int) -> bool {
    &&& a.len() == h
    &&& forall|i: int| 0 <= i < h ==> #[trigger] a[i]@.len() == (w + 63) / 64
}

spec fn cell(a: Rows, i: int, j: int) -> bool {
    bit(a[i]@, j)
}

spec fn transposed(a: Rows) -> Grid {
    |i: int, j: int| cell(a, j, i)
}

// The first `end` words in input row `row` have been read. Some set
// bits of the last word still await their write to the output column.
spec fn pending(row: int, end: int, mask: u64, u: int, v: int) -> bool {
    v == row && u / 64 == end - 1 && set_bits::bit(mask, (u % 64) as u32)
}

spec fn scanned(row: int, end: int, u: int, v: int) -> bool {
    v < row || (v == row && u / 64 < end)
}

// Each scanned one is either in the output or still pending. Unscanned
// cells and output padding remain zero, even with dirty input padding.
spec fn copied(r: Rows, a: Rows, width: int, row: int, end: int, mask: u64) -> bool {
    &&& shape(r, width, a.len() as int)
    &&& forall|u: int, v: int|
        0 <= u < width && 0 <= v < 64 * ((a.len() + 63) / 64) ==> (#[trigger] cell(r, u, v)
            || pending(row, end, mask, u, v)) == (scanned(row, end, u, v) && cell(a, v, u))
}

proof fn start_word(r: Rows, a: Rows, width: int, row: int, word: int)
    requires
        0 <= row < a.len(),
        0 <= word < a[row]@.len(),
        copied(r, a, width, row, word, 0),
    ensures
        copied(r, a, width, row, word + 1, a[row]@[word]),
{
    let x = a[row]@[word];
    empty_mask();
    assert forall|k: u32| k < 64 implies #[trigger] set_bits::bit(x, k) == (x & (1u64 << k)
        != 0) by {
        assert(((x >> k) & 1 != 0) == (x & (1u64 << k) != 0)) by (bit_vector);
    }
}

proof fn copy_bit(
    before: Rows,
    after: Rows,
    a: Rows,
    width: int,
    row: int,
    word: int,
    mask: u64,
    lane: u32,
)
    requires
        0 <= row < a.len(),
        0 <= word,
        mask != 0,
        lane == mask.trailing_zeros(),
        copied(before, a, width, row, word + 1, mask),
        wrote(before, after, word * 64 + lane, row, true),
    ensures
        copied(after, a, width, row, word + 1, mask & ((mask - 1) as u64)),
        (mask & ((mask - 1) as u64)) < mask,
{
    set_bits::clear_lowest(mask, lane);
    let rest = mask & ((mask - 1) as u64);
    assert forall|u: int, v: int| 0 <= u < width && 0 <= v < 64 * ((a.len() + 63) / 64) implies (
    cell(after, u, v) || pending(row, word + 1, rest, u, v)) == (cell(before, u, v) || pending(
        row,
        word + 1,
        mask,
        u,
        v,
    )) by {
        assert(cell(after, u, v) == (cell(before, u, v) || (u == word * 64 + lane && v == row)));
    }
}

proof fn empty_mask()
    ensures
        forall|k: u32| k < 64 ==> !set_bits::bit(0, k),
{
    assert forall|k: u32| k < 64 implies !set_bits::bit(0, k) by {
        assert((0u64 >> k) & 1 == 0) by (bit_vector);
    }
}

// A partially filled matrix, including the high bits in its last word.
spec fn progress(r: Rows, h: int, w: int, f: Grid, i: int, j: int) -> bool {
    &&& shape(r, h, w)
    &&& forall|u: int, v: int|
        0 <= u < h && 0 <= v < 64 * ((w + 63) / 64) ==> cell(r, u, v) == (v < w && (u < i || (u == i
            && v < j)) && f(u, v))
}

spec fn represents(r: Rows, h: int, w: int, f: Grid) -> bool {
    &&& shape(r, h, w)
    &&& forall|i: int, j: int| 0 <= i < h && 0 <= j < w ==> cell(r, i, j) == f(i, j)
    &&& forall|i: int| 0 <= i < h ==> #[trigger] clear_tail(r[i]@, w)
}

proof fn finish(r: Rows, h: int, w: int, f: Grid)
    requires
        0 <= w,
        progress(r, h, w, f, h, 0),
    ensures
        represents(r, h, w, f),
{
    assert forall|i: int| 0 <= i < h implies #[trigger] clear_tail(r[i]@, w) by {
        assert forall|j: int| w <= j < 64 * r[i]@.len() implies !bit(r[i]@, j) by {
            assert(!cell(r, i, j));
        }
    }
}

proof fn next_row(r: Rows, h: int, w: int, f: Grid, i: int)
    requires
        progress(r, h, w, f, i, w),
    ensures
        progress(r, h, w, f, i + 1, 0),
{
}

proof fn mark_bit(x: u64, j: u64, v: u64)
    requires
        j < 64,
        v < 64,
    ensures
        ((x | (1u64 << j)) & (1u64 << v) != 0) == (v == j || (x & (1u64 << v) != 0)),
{
    assert(((x | (1u64 << j)) & (1u64 << v) != 0) == (v == j || (x & (1u64 << v) != 0)))
        by (bit_vector)
        requires
            j < 64,
            v < 64,
    ;
}

spec fn wrote(a: Rows, b: Rows, i: int, j: int, value: bool) -> bool {
    &&& a.len() == b.len()
    &&& forall|u: int| 0 <= u < a.len() ==> #[trigger] b[u]@.len() == a[u]@.len()
    &&& forall|u: int, v: int|
        0 <= u < a.len() && 0 <= v < 64 * a[u]@.len() ==> cell(b, u, v) == (cell(a, u, v) || (u == i
            && v == j && value))
}

proof fn advance(a: Rows, b: Rows, h: int, w: int, f: Grid, i: int, j: int)
    requires
        0 <= i < h,
        0 <= j < w,
        progress(a, h, w, f, i, j),
        wrote(a, b, i, j, f(i, j)),
    ensures
        progress(b, h, w, f, i, j + 1),
{
    assert forall|u: int, v: int| 0 <= u < h && 0 <= v < 64 * ((w + 63) / 64) implies cell(b, u, v)
        == (v < w && (u < i || (u == i && v < j + 1)) && f(u, v)) by {
        assert(cell(b, u, v) == (cell(a, u, v) || (u == i && v == j && f(i, j))));
    }
}

// Matrix product defined only from decoded inputs. No transpose or packed loop.
spec fn scalar(a: Grid, b: Grid, i: int, j: int, n: int) -> bool
    decreases n,
{
    if n <= 0 {
        false
    } else {
        scalar(a, b, i, j, n - 1) != (a(i, n - 1) && b(n - 1, j))
    }
}

spec fn view(a: Rows) -> Grid {
    |i: int, j: int| cell(a, i, j)
}

spec fn product(a: Rows, b: Rows) -> Grid {
    |i: int, j: int| scalar(view(a), view(b), i, j, b.len() as int)
}

proof fn via_transpose(a: Rows, b: Rows, t: Rows, w: int, i: int, j: int, k: int)
    requires
        shape(a, a.len() as int, b.len() as int),
        0 <= i < a.len(),
        0 <= j < w,
        represents(t, w, b.len() as int, transposed(b)),
        0 <= k <= b.len(),
    ensures
        dot(a[i]@, t[j]@, k) == scalar(view(a), view(b), i, j, k),
    decreases k,
{
    if k > 0 {
        via_transpose(a, b, t, w, i, j, k - 1);
        assert(cell(t, j, k - 1) == cell(b, k - 1, j));
    }
}

// Callers require the complete contracts, even if a helper loses its annotation.
fn check_product(a: &[Vec<u64>], n: usize, b: &[Vec<u64>], p: usize) -> (r: Vec<Vec<u64>>)
    requires
        shape(a@, a.len() as int, n as int),
        shape(b@, n as int, p as int),
    ensures
        represents(r@, a.len() as int, p as int, product(a@, b@)),
{
    packed::multiply(a, n, b, p)
}

fn check_transpose(a: &[Vec<u64>], n: usize) -> (r: Vec<Vec<u64>>)
    requires
        shape(a@, a.len() as int, n as int),
    ensures
        represents(r@, n as int, a.len() as int, transposed(a@)),
{
    packed::transpose(a, n)
}

} // verus!
