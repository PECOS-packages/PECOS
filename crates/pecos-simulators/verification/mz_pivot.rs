// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Pivot selection and support transfer for random column-only Z measurement.
use super::super::{access, copy_bits, read, replaced, valid_sites};
use super::*;

#[path = "../src/dense_stab_variants/mz_pivot.rs"]
mod kernel;
#[path = "mz_score.rs"]
mod score;
#[path = "mz_collapse.rs"]
mod collapse;

verus! {

spec fn planes(n: int, w: int, x: Seq<u64>, z: Seq<u64>) -> bool {
    &&& 0 < n && w == width(n)
    &&& x.len() == z.len() == n * w
    &&& n * w <= usize::MAX
    &&& 2 * n < usize::MAX
}

spec fn ready(n: int, w: int, q: int, x: Seq<u64>, z: Seq<u64>) -> bool {
    &&& planes(n, w, x, z)
    &&& 0 <= q < n
    &&& padded(column(x, n, q), n)
    &&& !clear(column(x, n, q))
}

// The storage already allocated for the planes bounds both the column
// span and the largest possible score. MAX is a strict upper bound.
proof fn layout(n: usize, w: usize, q: usize, len: usize)
    requires
        q < n,
        w == (n + 63) / 64,
        len == n * w,
    ensures
        q * w + w <= len,
        2 * n < usize::MAX,
{
    assert(q * w + w <= n * w) by (nonlinear_arith)
        requires
            q < n,
            w > 0,
    ;
    if w >= 3 {
        assert(2 * n < n * w) by (nonlinear_arith)
            requires
                n > 0,
                w >= 3,
        ;
    }
}

pub(super) open spec fn cost(x: Seq<u64>, z: Seq<u64>, n: int, row: int, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        cost(x, z, n, row, k - 1) + (entry(x, n, k - 1, row) as int) + (entry(
            z,
            n,
            k - 1,
            row,
        ) as int)
    }
}

pub(super) open spec fn chosen(n: int, q: int, x: Seq<u64>, z: Seq<u64>, p: int) -> bool {
    &&& 0 <= p < n
    &&& entry(x, n, q, p)
    &&& forall|i: int|
        0 <= i < n && #[trigger] entry(x, n, q, i) ==> {
            let a = cost(x, z, n, p, n);
            let b = cost(x, z, n, i, n);
            a < b || (a == b && p <= i)
        }
}

// Words below end have been visited, except the remaining set bits
// in word end-1. Every pending candidate follows the current winner.
spec fn pending(end: int, rem: u64, i: int) -> bool {
    i / 64 >= end || (i / 64 == end - 1 && bit(rem, (i % 64) as u32))
}

spec fn ranked(
    n: int,
    q: int,
    x: Seq<u64>,
    z: Seq<u64>,
    end: int,
    rem: u64,
    p: int,
    best: int,
) -> bool {
    let m = column(x, n, q);
    &&& best == usize::MAX || (0 <= p < n && selected(m, p) && best == cost(x, z, n, p, n))
    &&& forall|k: u32| k < 64 && #[trigger] bit(rem, k) ==> 0 < end && bit(m[end - 1], k)
    &&& forall|i: int|
        0 <= i < n && #[trigger] selected(m, i) ==> if pending(end, rem, i) {
            best == usize::MAX || p < i
        } else {
            best != usize::MAX && (best < cost(x, z, n, i, n) || (best == cost(x, z, n, i, n) && p
                <= i))
        }
}

proof fn cost_bounds(x: Seq<u64>, z: Seq<u64>, n: int, q: int, i: int, k: int)
    requires
        0 <= k <= n,
        0 <= q < n,
    ensures
        0 <= cost(x, z, n, i, k) <= 2 * k,
        q < k && entry(x, n, q, i) ==> cost(x, z, n, i, k) >= 1,
    decreases k,
{
    if k > 0 {
        cost_bounds(x, z, n, q, i, k - 1);
    }
}

proof fn empty_mask()
    ensures
        forall|k: u32| k < 64 ==> !#[trigger] bit(0, k),
{
    assert forall|k: u32| k < 64 implies !#[trigger] bit(0, k) by {
        assert((0u64 >> k) & 1 == 0) by (bit_vector)
            requires
                k < 64,
        ;
    }
}

proof fn start_word(n: int, q: int, x: Seq<u64>, z: Seq<u64>, w: int, mask: u64, p: int, best: int)
    requires
        ready(n, width(n), q, x, z),
        0 <= w < width(n),
        mask == column(x, n, q)[w],
        ranked(n, q, x, z, w, 0, p, best),
    ensures
        ranked(n, q, x, z, w + 1, mask, p, best),
{
    let m = column(x, n, q);
    empty_mask();
    assert forall|i: int| 0 <= i < n && #[trigger] selected(m, i) implies pending(w, 0, i)
        == pending(w + 1, mask, i) by {
        assert(((i % 64) as u32) < 64);
        assert(!bit(0, (i % 64) as u32));
        if i / 64 == w {
            assert(bit(mask, (i % 64) as u32));
        }
    }
}

proof fn next_row(n: int, q: int, x: Seq<u64>, z: Seq<u64>, w: int, mask: u64, p: int, best: int)
    requires
        ready(n, width(n), q, x, z),
        0 <= w < width(n),
        mask != 0,
        ranked(n, q, x, z, w + 1, mask, p, best),
    ensures
        ({
            let g = 64 * w + mask.trailing_zeros();
            let score = cost(x, z, n, g, n);
            let rest = mask & ((mask - 1) as u64);
            &&& rest < mask
            &&& 0 <= g < n
            &&& ranked(
                n,
                q,
                x,
                z,
                w + 1,
                rest,
                if score < best {
                    g
                } else {
                    p
                },
                if score < best {
                    score
                } else {
                    best
                },
            )
            &&& score < best && score == 1 ==> chosen(n, q, x, z, g)
        }),
{
    let m = column(x, n, q);
    let lane = mask.trailing_zeros();
    let g = 64 * w + lane;
    let score = cost(x, z, n, g, n);
    let rest = mask & ((mask - 1) as u64);
    clear_lowest(mask, lane);
    assert(g / 64 == w && g % 64 == lane);
    assert(selected(m, g));
    assert(g < n);
    assert(pending(w + 1, mask, g));
    column_bit(x, n, q, g);
    cost_bounds(x, z, n, q, g, n);
    let winner = if score < best {
        g
    } else {
        p
    };
    let low = if score < best {
        score
    } else {
        best
    };
    assert forall|i: int| 0 <= i < n && #[trigger] selected(m, i) implies if pending(
        w + 1,
        rest,
        i,
    ) {
        low == usize::MAX || winner < i
    } else {
        low != usize::MAX && (low < cost(x, z, n, i, n) || (low == cost(x, z, n, i, n) && winner
            <= i))
    } by {
        let k = (i % 64) as u32;
        assert(k < 64);
        if i / 64 == w {
            assert(bit(rest, k) == (k != lane && bit(mask, k)));
            if k < lane {
                assert((mask >> k) & 1 == 0);
            }
        }
        assert(pending(w + 1, rest, i) == (pending(w + 1, mask, i) && i != g));
        if pending(w + 1, rest, i) {
            assert(g < i);
        }
    }
    if score < best && score == 1 {
        assert forall|i: int| 0 <= i < n && #[trigger] entry(x, n, q, i) implies score < cost(
            x,
            z,
            n,
            i,
            n,
        ) || (score == cost(x, z, n, i, n) && g <= i) by {
            column_bit(x, n, q, i);
            cost_bounds(x, z, n, q, i, n);
        }
    }
}

proof fn only_candidate(n: int, q: int, x: Seq<u64>, z: Seq<u64>, w: int, mask: u64, p: int)
    requires
        ready(n, width(n), q, x, z),
        0 <= w < width(n),
        mask != 0,
        ranked(n, q, x, z, w + 1, mask, p, usize::MAX as int),
        mask & ((mask - 1) as u64) == 0,
        forall|j: int| w < j < width(n) ==> #[trigger] column(x, n, q)[j] == 0,
    ensures
        chosen(n, q, x, z, 64 * w + mask.trailing_zeros()),
{
    let m = column(x, n, q);
    let lane = mask.trailing_zeros();
    let g = 64 * w + lane;
    clear_lowest(mask, lane);
    empty_mask();
    assert(g / 64 == w && g % 64 == lane);
    assert(selected(m, g));
    assert(g < n);
    column_bit(x, n, q, g);
    assert forall|i: int| 0 <= i < n && #[trigger] entry(x, n, q, i) implies i == g by {
        column_bit(x, n, q, i);
        assert(pending(w + 1, mask, i));
        let k = (i % 64) as u32;
        assert(k < 64 && !bit(0, k));
        if i / 64 > w {
            assert(m[i / 64] == 0);
        }
        assert(bit(mask, k));
    }
}

proof fn finish_search(n: int, q: int, x: Seq<u64>, z: Seq<u64>, p: int, best: int)
    requires
        ready(n, width(n), q, x, z),
        ranked(n, q, x, z, width(n), 0, p, best),
    ensures
        chosen(n, q, x, z, p),
{
    let m = column(x, n, q);
    empty_mask();
    assert forall|i: int| 0 <= i < n implies !#[trigger] pending(width(n), 0, i) by {
        let k = (i % 64) as u32;
        assert(k < 64 && !bit(0, k));
        assert(i / 64 < width(n));
    }
    if best == usize::MAX {
        assert forall|i: int| 0 <= i < n implies !#[trigger] selected(m, i) by {
            assert(!pending(width(n), 0, i));
        }
        zero_column(m, n);
    }
    column_bit(x, n, q, p);
    assert forall|i: int| 0 <= i < n && #[trigger] entry(x, n, q, i) implies best < cost(
        x,
        z,
        n,
        i,
        n,
    ) || (best == cost(x, z, n, i, n) && p <= i) by {
        column_bit(x, n, q, i);
        assert(!pending(width(n), 0, i));
    }
}

// The pivot sites in ascending order, with one entry per set bit.
spec fn positions(s: Seq<u64>, n: int, p: int, end: int) -> Seq<usize>
    decreases end,
{
    if end <= 0 {
        Seq::empty()
    } else {
        let prev = positions(s, n, p, end - 1);
        if entry(s, n, end - 1, p) {
            prev.push((end - 1) as usize)
        } else {
            prev
        }
    }
}

// State the copy by row and qubit, independently of the word mask.
// Every other row, including padding, retains its original value.
spec fn copied(s: Seq<u64>, d: Seq<u64>, after: Seq<u64>, n: int, p: int, end: int) -> bool {
    forall|q: int, i: int|
        0 <= q < n && 0 <= i < 64 * width(n) ==> #[trigger] entry(after, n, q, i) == if q < end && i
            == p {
            entry(s, n, q, p)
        } else {
            entry(d, n, q, i)
        }
}

proof fn copy_step(
    s: Seq<u64>,
    d: Seq<u64>,
    before: Seq<u64>,
    after: Seq<u64>,
    n: int,
    p: int,
    k: int,
)
    requires
        0 <= p < n,
        0 <= k < n,
        s.len() == d.len() == before.len() == after.len() == n * width(n),
        k * width(n) + p / 64 < before.len(),
        copied(s, d, before, n, p, k),
        ({
            let idx = k * width(n) + p / 64;
            &&& after == before.update(idx, after[idx])
            &&& replaced(before[idx], after[idx], (p % 64) as u32, entry(s, n, k, p))
        }),
    ensures
        copied(s, d, after, n, p, k + 1),
{
    let w = width(n);
    let idx = k * w + p / 64;
    assert forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * w implies #[trigger] entry(
        after,
        n,
        q,
        i,
    ) == if q < k + 1 && i == p {
        entry(s, n, q, p)
    } else {
        entry(d, n, q, i)
    } by {
        let j = q * w + i / 64;
        assert(0 <= j < n * w) by (nonlinear_arith)
            requires
                0 <= q < n,
                j == q * w + i / 64,
                0 <= i / 64 < w,
        ;
        assert(entry(before, n, q, i) == if q < k && i == p {
            entry(s, n, q, p)
        } else {
            entry(d, n, q, i)
        });
        if q != k {
            assert(j != idx) by (nonlinear_arith)
                requires
                    q != k,
                    j == q * w + i / 64,
                    idx == k * w + p / 64,
                    0 <= i / 64 < w,
                    0 <= p / 64 < w,
            ;
        }
        if j == idx {
            let lane = (i % 64) as u32;
            assert(lane < 64);
            assert((lane == (p % 64) as u32) == (i == p));
            assert(bit(after[idx], lane) == if i == p {
                entry(s, n, k, p)
            } else {
                bit(before[idx], lane)
            });
        } else {
            assert(after[j] == before[j]);
        }
    }
}

proof fn excluded(col: Seq<u64>, rows: Seq<u64>, p: int)
    requires
        0 <= p < 64 * col.len(),
        rows == col.update(p / 64, col[p / 64] & !(1u64 << (p % 64) as u32)),
    ensures
        forall|i: int|
            0 <= i < 64 * col.len() ==> #[trigger] selected(rows, i) == (i != p && selected(
                col,
                i,
            )),
{
    let w = p / 64;
    let mask = 1u64 << (p % 64) as u32;
    let d = col[w];
    assert((d & !mask) == (d & !mask) | (0u64 & mask)) by (bit_vector);
    copy_bits(0, d, (p % 64) as u32, rows[w]);
    empty_mask();
    assert forall|i: int| 0 <= i < 64 * col.len() implies #[trigger] selected(rows, i) == (i != p
        && selected(col, i)) by {
        let lane = (i % 64) as u32;
        assert(lane < 64);
        if i / 64 == w {
            assert((lane == (p % 64) as u32) == (i == p));
            assert(!bit(0, lane));
        }
    }
}

} // verus!
