// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Verify matrix multiplication, transpose and the first odd row overlap.
//! Inputs have one row per matrix row and exactly ceil(width / 64) words
//! per row. High padding bits may be arbitrary. Matrix outputs have zero padding.
//! The independent scalar definition folds AND with XOR over logical bits.
//! Rust callers still supply the dimensions and maintain the packed shape.
#![feature(proc_macro_hygiene)]
use vstd::bits::nat_count_ones;
use vstd::prelude::*;
#[path = "../src/pauli_sequence/packed.rs"]
mod packed;
#[path = "../../pecos-simulators/verification/set_bits.rs"]
mod set_bits;
#[path = "../src/pauli_sequence/words.rs"]
mod words;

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

// XOR combines lane parities even when contributions cancel across words.
proof fn parity_xor(x: u64, y: u64)
    ensures
        odd(x ^ y) == (odd(x) != odd(y)),
    decreases (x as int) + (y as int),
{
    if x == 0 && y == 0 {
        assert(0u64.count_ones() == 0) by (compute);
        assert(0u64 ^ 0u64 == 0) by (bit_vector);
    } else {
        parity_step(x);
        parity_step(y);
        parity_step(x ^ y);
        assert(((x ^ y) & 1 != 0) == ((x & 1 != 0) != (y & 1 != 0))) by (bit_vector);
        assert((x ^ y) / 2 == (x / 2) ^ (y / 2)) by (bit_vector);
        parity_xor(x / 2, y / 2);
    }
}

proof fn fold_word(a: Seq<u64>, b: Seq<u64>, w: int, folded: u64)
    requires
        0 <= w < a.len(),
        w < b.len(),
        odd(folded) == dot(a, b, 64 * w),
    ensures
        odd(folded ^ (a[w] & b[w])) == dot(a, b, 64 * (w + 1)),
{
    let x = a[w];
    let y = b[w];
    lanes(a, b, w, 0, x, y);
    assert(((x & y) >> 0u64) == (x & y)) by (bit_vector);
    parity_xor(folded, x & y);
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

proof fn scalar_transpose(b: Rows)
    requires
        shape(b, 1, 1),
        b[0]@[0] <= 1,
    ensures
        represents(b, 1, 1, transposed(b)),
{
    let x = b[0]@[0];
    assert forall|k: int| 1 <= k < 64 implies !bit(b[0]@, k) by {
        let lane = k as u64;
        assert(x & (1u64 << lane) == 0) by (bit_vector)
            requires
                x <= 1,
                1 <= lane < 64,
        ;
    }
    assert(clear_tail(b[0]@, 1));
}

proof fn mask_prefix(x: u64, len: u32)
    requires
        len < 64,
    ensures
        1u64 << len > 0,
        forall|k: u32|
            k < 64 ==> #[trigger] set_bits::bit(x & (((1u64 << len) - 1) as u64), k) == (k < len
                && set_bits::bit(x, k)),
{
    assert(1u64 << len > 0) by (bit_vector)
        requires
            len < 64,
    ;
    assert forall|k: u32| k < 64 implies #[trigger] set_bits::bit(
        x & (((1u64 << len) - 1) as u64),
        k,
    ) == (k < len && set_bits::bit(x, k)) by {
        assert((((x & (((1u64 << len) - 1) as u64)) >> k) & 1 != 0) == (k < len && (x >> k) & 1
            != 0)) by (bit_vector)
            requires
                k < 64,
                len < 64,
        ;
    }
}

// Input (v, u) is read in order of row block, word within the block,
// then row within the tile. The last row read can still have pending bits.
spec fn pending(word: int, end: int, mask: u64, u: int, v: int) -> bool {
    v == end - 1 && u / 64 == word && set_bits::bit(mask, (u % 64) as u32)
}

spec fn scanned(block: int, word: int, end: int, u: int, v: int) -> bool {
    v / 64 < block || (v / 64 == block && (u / 64 < word || (u / 64 == word && v < end)))
}

// Count pending writes together with the output. Cells outside the
// scanned prefix, including output padding, must still be zero.
spec fn copied(r: Rows, a: Rows, width: int, block: int, word: int, end: int, mask: u64) -> bool {
    &&& shape(r, width, a.len() as int)
    &&& forall|u: int, v: int|
        0 <= u < width && 0 <= v < 64 * ((a.len() + 63) / 64) ==> (#[trigger] cell(r, u, v)
            || pending(word, end, mask, u, v)) == (v < a.len() && scanned(block, word, end, u, v)
            && cell(a, v, u))
}

proof fn start_word(r: Rows, a: Rows, width: int, row: int, word: int, mask: u64)
    requires
        0 <= row < a.len(),
        0 <= word < a[row]@.len(),
        copied(r, a, width, row / 64, word, row, 0),
        forall|k: u32|
            k < 64 ==> #[trigger] set_bits::bit(mask, k) == (64 * word + k < width && set_bits::bit(
                a[row]@[word],
                k,
            )),
    ensures
        copied(r, a, width, row / 64, word, row + 1, mask),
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
        copied(before, a, width, row / 64, word, row + 1, mask),
        wrote(before, after, word * 64 + lane, row, true),
    ensures
        copied(after, a, width, row / 64, word, row + 1, mask & ((mask - 1) as u64)),
        (mask & ((mask - 1) as u64)) < mask,
{
    set_bits::clear_lowest(mask, lane);
    let rest = mask & ((mask - 1) as u64);
    assert forall|u: int, v: int| 0 <= u < width && 0 <= v < 64 * ((a.len() + 63) / 64) implies (
    cell(after, u, v) || pending(word, row + 1, rest, u, v)) == (cell(before, u, v) || pending(
        word,
        row + 1,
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

proof fn mark_bit(x: u64, j: u64, v: u64, value: bool)
    requires
        j < 64,
        v < 64,
    ensures
        ((x | ((value as u64) << j)) & (1u64 << v) != 0) == ((v == j && value) || (x & (1u64 << v)
            != 0)),
{
    assert(((x | ((value as u64) << j)) & (1u64 << v) != 0) == ((v == j && value) || (x & (1u64
        << v) != 0))) by (bit_vector)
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

fn check_first_odd_overlap(a: &[Vec<u64>], b: &[Vec<u64>], n: usize) -> (r: Option<(usize, usize)>)
    requires
        shape(a@, a.len() as int, n as int),
        shape(b@, b.len() as int, n as int),
    ensures
        first_odd_pair(a@, b@, n as int, r),
{
    packed::first_odd_overlap(a, b, n)
}

// Relate masked final-word parity to the logical scalar dot product.
proof fn partial_word(a: Seq<u64>, b: Seq<u64>, w: int, n: int, z: u64, k: u32)
    requires
        0 <= w < a.len(),
        w < b.len(),
        64 * w < n < 64 * w + 64,
        k < 64,
        forall|i: u32|
            i < 64 ==> #[trigger] set_bits::bit(z, i) == (64 * w + i < n && set_bits::bit(
                a[w] & b[w],
                i,
            )),
    ensures
        dot(a, b, n) == (dot(
            a,
            b,
            if 64 * w + k < n {
                64 * w + k
            } else {
                n
            },
        ) != odd(z >> k)),
    decreases 64 - k,
{
    let x = a[w];
    let y = b[w];
    assert(set_bits::bit(z, k) == (64 * w + k < n && set_bits::bit(x & y, k)));
    assert(((x & y) >> k & 1 != 0) == ((x & (1u64 << k) != 0) && (y & (1u64 << k) != 0)))
        by (bit_vector);
    assert(low(z >> k) == (64 * w + k < n && bit(a, 64 * w + k) && bit(b, 64 * w + k)));
    parity_step(z >> k);
    if k == 63 {
        assert((z >> 63u32) / 2 == 0) by (bit_vector);
        assert(0u64.count_ones() == 0) by (compute);
    } else {
        assert((z >> k) / 2 == z >> add(k, 1u32)) by (bit_vector)
            requires
                k < 63,
        ;
        partial_word(a, b, w, n, z, (k + 1) as u32);
    }
}

spec fn no_hit(a: Rows, b: Rows, n: int, i: int, j: int) -> bool {
    forall|u: int, v: int|
        0 <= u < a.len() && 0 <= v < b.len() && (u < i || (u == i && v < j)) ==> !#[trigger] dot(
            a[u]@,
            b[v]@,
            n,
        )
}

spec fn first_odd_pair(a: Rows, b: Rows, n: int, r: Option<(usize, usize)>) -> bool {
    match r {
        None => no_hit(a, b, n, a.len() as int, 0),
        Some((i, j)) => i < a.len() && j < b.len() && dot(a[i as int]@, b[j as int]@, n) && no_hit(
            a,
            b,
            n,
            i as int,
            j as int,
        ),
    }
}

} // verus!
