// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.

//! Solve `[A | b]` in place. Directions are packed rows in free-column order.
use super::elimination::{dense_range, has_bit, mark, reduce};
use super::words::word_count;
#[cfg(verus_keep_ghost)]
use super::*;

// Column n supplies the particular solution. A free column c supplies
// a homogeneous direction with a single free bit set at c.
#[cfg_attr(verus_keep_ghost, verus_spec(v =>
    requires shape(b@, n + 1), reduced(b@, p@, n as int), c <= n, !pivot(p@, c as int)
    ensures generated(b@, p@, n as int, c as int, v@, p.len() as int)
))]
fn solution_row(b: &[Vec<u64>], p: &[usize], n: usize, c: usize) -> Vec<u64> {
    let words = word_count(n);
    let mut v = vec![0u64; words];
    #[cfg(verus_keep_ghost)]
    proof! { zero_bits(v@); }
    if c < n {
        mark(&mut v, c);
    }
    let mut r = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            r <= p.len(), shape(b@, n + 1), reduced(b@, p@, n as int), c <= n,
            generated(b@, p@, n as int, c as int, v@, r as int)
        decreases p.len() - r
    ))]
    while r < p.len() {
        if has_bit(b, r, c) {
            mark(&mut v, p[r]);
        }
        r += 1;
    }
    v
}

#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires shape(old(a)@, n + 1), n < usize::MAX
    ensures result_ok(old(a)@, n as int, out)
))]
pub(super) fn solve(a: &mut [Vec<u64>], n: usize) -> Option<(Vec<u8>, Vec<Vec<u64>>)> {
    let p = reduce(a, n + 1);
    // A pivot in the last column represents the equation 0 = 1.
    if !p.is_empty() && p[p.len() - 1] == n {
        #[cfg(verus_keep_ghost)]
        proof! { inconsistent(old(a)@, a@, n as int, p@); }
        return None;
    }
    let point = solution_row(a, &p, n, n);
    let dense = dense_range(&point, 0, n);
    let mut directions = Vec::new();
    let mut r = 0;
    let mut c = 0;
    #[cfg(verus_keep_ghost)]
    proof_decl! { let ghost mut free = Seq::<int>::empty(); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            c <= n, reduced(a@, p@, n as int), shape(a@, n + 1),
            partition(p@, free, c as int, r as int),
            directions.len() == free.len(),
            forall|i: int| 0 <= i < free.len() ==>
                generated(a@, p@, n as int, #[trigger] free[i], directions@[i]@, p.len() as int)
        decreases n - c
    ))]
    while c < n {
        #[cfg(verus_keep_ghost)]
        proof_decl! { let ghost prev = free; }
        if r < p.len() && p[r] == c {
            r += 1;
        } else {
            directions.push(solution_row(a, &p, n, c));
            #[cfg(verus_keep_ghost)]
            proof! { free = free.push(c as int); }
        }
        #[cfg(verus_keep_ghost)]
        proof! { cover(p@, prev, free, c as int, r as int); }
        c += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { affine_correct(old(a)@, a@, n as int, p@, free, point, dense, directions); }
    Some((dense, directions))
}
