// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Verify the production GF(2) reducer, right kernel and augmented-system solver.
//! Run `just verus` from the repository root.
//!
//! 1. Prove that row operations preserve the generated subspace and zero padding.
//! 2. Use pivot columns to recover the coefficients of any row combination.
//! 3. Apply this to [Aᵀ | I]. A vector [0 | v] is in its span exactly
//!    when A v = 0. After reduction, only right-block pivots contribute to
//!    such vectors. The kernel contract is `basis` below.
//! 4. For [A | b], prove inconsistency or extract a point and one direction
//!    per free variable. See affine_spec.rs for the solution contract.
#![feature(proc_macro_hygiene)]
#[path = "../src/pauli_sequence/affine.rs"]
mod affine;
mod affine_spec;
use affine_spec::*;
use vstd::prelude::*;
#[path = "../src/pauli_sequence/elimination.rs"]
mod elimination;
#[path = "../src/pauli_sequence/words.rs"]
mod words;

verus! {

type Rows = Seq<Vec<u64>>;

spec fn shape(a: Rows, w: int) -> bool {
    forall|i: int| 0 <= i < a.len() ==> #[trigger] a[i]@.len() == (w + 63) / 64
}

spec fn test_bit(r: Seq<u64>, c: int) -> bool {
    (r[c / 64] & (1u64 << (c % 64))) != 0
}

spec fn bit(a: Rows, i: int, j: int) -> bool {
    (a[i]@[j / 64] & (1u64 << (j % 64))) != 0
}

// The public matrix keeps unused bits zero. Equality and is_zero_row
// observe whole words, even when the logical width ends inside a word.
spec fn zero_padding(a: Rows, w: int) -> bool {
    forall|i: int, c: int| 0 <= i < a.len() && w <= c < 64 * a[i]@.len() ==> !bit(a, i, c)
}

spec fn row(a: Rows, i: int, w: int) -> Seq<bool> {
    Seq::new(w as nat, |j: int| bit(a, i, j))
}

spec fn sum(x: Seq<bool>, y: Seq<bool>) -> Seq<bool> {
    Seq::new(x.len(), |j: int| x[j] != y[j])
}

spec fn closed(p: spec_fn(Seq<bool>) -> bool, w: int) -> bool {
    forall|x: Seq<bool>, y: Seq<bool>| x.len() == w && y.len() == w && p(x) && p(y) ==> p(sum(x, y))
}

spec fn all(a: Rows, w: int, p: spec_fn(Seq<bool>) -> bool) -> bool {
    forall|i: int| 0 <= i < a.len() ==> p(#[trigger] row(a, i, w))
}

// Row operations preserve membership in every XOR-closed set.
// In particular, the generated subspaces are equal (including empty inputs).
spec fn equivalent(a: Rows, b: Rows, w: int) -> bool {
    forall|p: spec_fn(Seq<bool>) -> bool| #[trigger] closed(p, w) ==> (all(a, w, p) == all(b, w, p))
}

proof fn xor_bit(x: u64, y: u64, k: u64)
    ensures
        (((x ^ y) & (1u64 << k)) != 0) == (((x & (1u64 << k)) != 0) != ((y & (1u64 << k)) != 0)),
{
    assert((((x ^ y) & (1u64 << k)) != 0) == (((x & (1u64 << k)) != 0) != ((y & (1u64 << k)) != 0)))
        by (bit_vector);
}

proof fn xor_preserves(a: Rows, b: Rows, i: int, j: int, w: int)
    requires
        0 <= w,
        0 <= i < a.len(),
        0 <= j < a.len(),
        i != j,
        shape(a, w),
        b.len() == a.len(),
        b[i]@.len() == a[i]@.len(),
        forall|k: int| 0 <= k < a.len() && k != i ==> b[k] == a[k],
        forall|k: int| 0 <= k < a[i]@.len() ==> #[trigger] b[i]@[k] == a[i]@[k] ^ a[j]@[k],
    ensures
        shape(b, w),
        equivalent(a, b, w),
        zero_padding(a, w) ==> zero_padding(b, w),
        forall|k: int, c: int|
            0 <= k < a.len() && 0 <= c < w ==> bit(b, k, c) == (bit(a, k, c) != (k == i && bit(
                a,
                j,
                c,
            ))),
{
    assert forall|c: int| 0 <= c < 64 * a[i]@.len() implies bit(b, i, c) == (bit(a, i, c) != bit(
        a,
        j,
        c,
    )) by {
        xor_bit(a[i]@[c / 64], a[j]@[c / 64], (c % 64) as u64);
    }
    if zero_padding(a, w) {
        assert forall|r: int, c: int| 0 <= r < b.len() && w <= c < 64 * b[r]@.len() implies !bit(
            b,
            r,
            c,
        ) by {
            if r == i {
                assert(!bit(a, j, c));
            }
            assert(!bit(a, r, c));
        }
    }
    assert(row(b, i, w) =~= sum(row(a, i, w), row(a, j, w)));
    assert(row(a, i, w) =~= sum(row(b, i, w), row(b, j, w)));
    assert forall|p: spec_fn(Seq<bool>) -> bool| #[trigger] closed(p, w) implies all(a, w, p)
        == all(b, w, p) by {
        assert forall|k: int| 0 <= k < a.len() && k != i implies row(b, k, w) == row(a, k, w) by {
            assert(row(b, k, w) =~= row(a, k, w));
        }
        if all(a, w, p) {
            assert(p(row(b, i, w)));
        }
        if all(b, w, p) {
            assert(p(row(a, i, w)));
        }
    }
}

spec fn reduced(a: Rows, p: Seq<usize>, c: int) -> bool {
    &&& p.len() <= a.len()
    &&& forall|i: int| 0 <= i < p.len() ==> p[i] < c
    &&& forall|i: int, j: int| 0 <= i < j < p.len() ==> p[i] < p[j]
    &&& forall|i: int, j: int|
        0 <= i < p.len() && 0 <= j < a.len() ==> bit(a, j, p[i] as int) == (i == j)
    &&& forall|i: int, j: int|
        0 <= i < a.len() && 0 <= j < c && (i >= p.len() || j < p[i]) ==> !bit(a, i, j)
}

spec fn stage(a: Rows, b: Rows, w: int, p: Seq<usize>, c: int) -> bool {
    &&& shape(b, w)
    &&& a.len() == b.len()
    &&& equivalent(a, b, w)
    &&& (zero_padding(a, w) ==> zero_padding(b, w))
    &&& reduced(b, p, c)
}

proof fn swapped(a: Rows, b: Rows, i: int, j: int, w: int)
    requires
        0 <= i < a.len(),
        0 <= j < a.len(),
        shape(a, w),
        b == a.update(i, a[j]).update(j, a[i]),
    ensures
        shape(b, w),
        equivalent(a, b, w),
        zero_padding(a, w) ==> zero_padding(b, w),
        forall|k: int, c: int|
            0 <= k < a.len() && 0 <= c < w ==> bit(b, k, c) == bit(
                a,
                if k == i {
                    j
                } else if k == j {
                    i
                } else {
                    k
                },
                c,
            ),
{
    if zero_padding(a, w) {
        assert forall|r: int, c: int| 0 <= r < b.len() && w <= c < 64 * b[r]@.len() implies !bit(
            b,
            r,
            c,
        ) by {
            let src = if r == i {
                j
            } else if r == j {
                i
            } else {
                r
            };
            assert(b[r] == a[src]);
            assert(!bit(a, src, c));
        }
    }
    assert forall|k: int| 0 <= k < a.len() implies row(b, k, w) == row(
        a,
        if k == i {
            j
        } else if k == j {
            i
        } else {
            k
        },
        w,
    ) by {
        assert(row(b, k, w) =~= row(
            a,
            if k == i {
                j
            } else if k == j {
                i
            } else {
                k
            },
            w,
        ));
    }
    assert forall|p: spec_fn(Seq<bool>) -> bool| #[trigger] closed(p, w) implies all(a, w, p)
        == all(b, w, p) by {
        assert(row(b, i, w) == row(a, j, w));
        assert(row(b, j, w) == row(a, i, w));
        assert forall|k: int| 0 <= k < a.len() && k != i && k != j implies row(b, k, w) == row(
            a,
            k,
            w,
        ) by {
            assert(row(b, k, w) =~= row(a, k, w));
        }
        if all(a, w, p) {
            assert(p(row(a, i, w)));
            assert(p(row(a, j, w)));
        }
        if all(b, w, p) {
            assert(p(row(b, i, w)));
            assert(p(row(b, j, w)));
        }
        if all(a, w, p) {
            assert forall|k: int| 0 <= k < b.len() implies p(row(b, k, w)) by {
                assert(p(row(a, k, w)));
            }
        }
        if all(b, w, p) {
            assert forall|k: int| 0 <= k < a.len() implies p(row(a, k, w)) by {
                assert(p(row(b, k, w)));
            }
        }
    }
}

// XOR of the first k rows selected by the corresponding coordinates of x.
// The columns q are the identity block before reduction and the pivot
// columns afterwards. The result is evaluated one output column at a time.
spec fn mix(a: Rows, q: Seq<int>, x: Seq<bool>, j: int, k: nat) -> bool
    decreases k,
{
    k != 0 && (mix(a, q, x, j, (k - 1) as nat) != (x[q[k - 1]] && bit(a, k - 1, j)))
}

spec fn coordinates(a: Rows, q: Seq<int>, w: int) -> bool {
    &&& q.len() <= a.len()
    &&& forall|i: int| 0 <= i < q.len() ==> 0 <= #[trigger] q[i] < w
    &&& forall|i: int, r: int| 0 <= i < q.len() && 0 <= r < a.len() ==> bit(a, r, q[i]) == (i == r)
    &&& forall|r: int, j: int| q.len() <= r < a.len() && 0 <= j < w ==> !bit(a, r, j)
}

proof fn linear(a: Rows, q: Seq<int>, w: int, x: Seq<bool>, y: Seq<bool>, j: int, k: nat)
    requires
        coordinates(a, q, w),
        x.len() == w,
        y.len() == w,
        k <= q.len(),
    ensures
        mix(a, q, sum(x, y), j, k) == (mix(a, q, x, j, k) != mix(a, q, y, j, k)),
    decreases k,
{
    if k > 0 {
        linear(a, q, w, x, y, j, (k - 1) as nat);
    }
}

proof fn on_generator(a: Rows, q: Seq<int>, w: int, r: int, j: int, k: nat)
    requires
        coordinates(a, q, w),
        0 <= r < a.len(),
        0 <= j < w,
        k <= q.len(),
    ensures
        mix(a, q, row(a, r, w), j, k) == (r < k && bit(a, r, j)),
    decreases k,
{
    if k > 0 {
        on_generator(a, q, w, r, j, (k - 1) as nat);
        assert(bit(a, r, q[k - 1]) == (r == k - 1));
    }
}

proof fn combine(a: Rows, q: Seq<int>, w: int, x: Seq<bool>, p: spec_fn(Seq<bool>) -> bool, k: nat)
    requires
        coordinates(a, q, w),
        0 <= w,
        x.len() == w,
        k <= q.len(),
        closed(p, w),
        all(a, w, p),
        p(Seq::new(w as nat, |_: int| false)),
    ensures
        p(Seq::new(w as nat, |j: int| mix(a, q, x, j, k))),
    decreases k,
{
    let result = Seq::new(w as nat, |j: int| mix(a, q, x, j, k));
    if k == 0 {
        assert(result =~= Seq::new(w as nat, |_: int| false));
    } else {
        combine(a, q, w, x, p, (k - 1) as nat);
        let prev = Seq::new(w as nat, |j: int| mix(a, q, x, j, (k - 1) as nat));
        if x[q[k - 1]] {
            assert(result =~= sum(prev, row(a, k - 1, w)));
            assert(p(row(a, k - 1, w)));
        } else {
            assert(result =~= prev);
        }
    }
}

// Transfer a linear combination across elimination. No rank or full-row-rank
// assumption: a zero row has no coordinate and is skipped.
proof fn transfer(a: Rows, b: Rows, q: Seq<int>, s: Seq<int>, w: int, x: Seq<bool>, j: int)
    requires
        coordinates(a, q, w),
        coordinates(b, s, w),
        equivalent(a, b, w),
        x.len() == w,
        0 <= j < w,
        forall|c: int| 0 <= c < w ==> mix(a, q, x, c, q.len()) == #[trigger] x[c],
    ensures
        mix(b, s, x, j, s.len()) == x[j],
{
    let p = |y: Seq<bool>| mix(b, s, y, j, s.len()) == y[j];
    assert forall|y: Seq<bool>, z: Seq<bool>|
        y.len() == w && z.len() == w && p(y) && p(z) implies p(sum(y, z)) by {
        linear(b, s, w, y, z, j, s.len());
    }
    assert forall|r: int| 0 <= r < b.len() implies p(row(b, r, w)) by {
        on_generator(b, s, w, r, j, s.len());
    }
    let zero = Seq::new(w as nat, |_: int| false);
    linear(b, s, w, zero, zero, j, s.len());
    assert(sum(zero, zero) =~= zero);
    assert(closed(p, w));
    assert(all(b, w, p));
    combine(a, q, w, x, p, q.len());
    assert(Seq::new(w as nat, |c: int| mix(a, q, x, c, q.len())) =~= x);
}

spec fn augmented(a: Rows, n: int, t: Rows, k: int) -> bool {
    &&& t.len() == k
    &&& shape(t, a.len() + n)
    &&& forall|i: int, j: int|
        0 <= i < k && 0 <= j < a.len() + n ==> #[trigger] bit(t, i, j) == (if j < a.len() {
            bit(a, j, i)
        } else {
            i == j - a.len()
        })
}

proof fn zero_bits(r: Seq<u64>)
    requires
        forall|i: int| 0 <= i < r.len() ==> r[i] == 0,
    ensures
        forall|c: int| 0 <= c < r.len() * 64 ==> !test_bit(r, c),
{
    assert forall|c: int| 0 <= c < r.len() * 64 implies !test_bit(r, c) by {
        let mask = 1u64 << (c % 64);
        assert(0u64 & mask == 0u64) by (bit_vector);
    }
}

proof fn extend_augmented(a: Rows, n: int, prior: Rows, t: Rows, i: int)
    requires
        0 <= i < n,
        augmented(a, n, prior, i),
        t.len() == i + 1,
        t == prior.push(t[i]),
        t[i]@.len() == (a.len() + n + 63) / 64,
        forall|c: int|
            0 <= c < a.len() + n ==> #[trigger] test_bit(t[i]@, c) == (if c < a.len() {
                bit(a, c, i)
            } else {
                c == a.len() + i
            }),
    ensures
        augmented(a, n, t, i + 1),
{
    assert forall|r: int, c: int| 0 <= r <= i && 0 <= c < a.len() + n implies #[trigger] bit(
        t,
        r,
        c,
    ) == (if c < a.len() {
        bit(a, c, r)
    } else {
        r == c - a.len()
    }) by {
        if r < i {
            assert(bit(prior, r, c) == bit(t, r, c));
        } else {
            assert(bit(t, i, c) == test_bit(t[i]@, c));
        }
    }
}

proof fn set_bit(x: u64, i: u64, j: u64)
    requires
        i < 64,
        j < 64,
    ensures
        ((x | (1u64 << i)) & (1u64 << j) != 0) == (i == j || (x & (1u64 << j) != 0)),
{
    assert(i < 64 && j < 64 ==> (((x | (1u64 << i)) & (1u64 << j) != 0) == (i == j || (x & (1u64
        << j) != 0)))) by (bit_vector);
}

type Basis = Seq<Vec<u8>>;

spec fn extracted(b: Rows, p: Seq<usize>, m: int, n: int, start: int, out: Basis) -> bool {
    &&& 0 <= start <= p.len()
    &&& forall|i: int| 0 <= i < p.len() ==> (p[i] < m) == (i < start)
    &&& out.len() == p.len() - start
    &&& forall|i: int| 0 <= i < out.len() ==> #[trigger] out[i]@.len() == n
    &&& forall|i: int, j: int|
        0 <= i < out.len() && 0 <= j < n ==> out[i]@[j] == (if bit(b, start + i, m + j) {
            1u8
        } else {
            0u8
        })
}

// Public mathematical contract. dot is a GF(2) row-vector product. A
// reduced basis has ordered unit columns, so those entries of a vector
// uniquely determine its coefficients.
spec fn dot(a: Rows, r: int, v: Seq<bool>, k: nat) -> bool
    decreases k,
{
    k != 0 && (dot(a, r, v, (k - 1) as nat) != (v[k - 1] && bit(a, r, k - 1)))
}

spec fn rebuild(out: Basis, h: Seq<int>, v: Seq<bool>, j: int, k: nat) -> bool
    decreases k,
{
    k != 0 && (rebuild(out, h, v, j, (k - 1) as nat) != (v[h[k - 1]] && out[k - 1]@[j] == 1))
}

spec fn null_vector(a: Rows, v: Seq<bool>) -> bool {
    forall|r: int| 0 <= r < a.len() ==> !dot(a, r, v, v.len())
}

spec fn represented(out: Basis, h: Seq<int>, v: Seq<bool>) -> bool {
    forall|j: int| 0 <= j < v.len() ==> rebuild(out, h, v, j, out.len()) == #[trigger] v[j]
}

spec fn basis(a: Rows, n: int, out: Basis, h: Seq<int>) -> bool {
    &&& h.len() == out.len()
    &&& forall|i: int| 0 <= i < h.len() ==> 0 <= #[trigger] h[i] < n && out[i]@.len() == n
    &&& forall|i: int, j: int| 0 <= i < j < h.len() ==> h[i] < h[j]
    &&& forall|i: int, j: int|
        0 <= i < h.len() && 0 <= j < n ==> out[i]@[j] <= 1 && (j < h[i] ==> out[i]@[j] == 0)
    &&& forall|i: int, r: int|
        0 <= i < h.len() && 0 <= r < h.len() ==> (out[r]@[h[i]] == 1) == (r == i)
    &&& forall|v: Seq<bool>| #[trigger]
        v.len() == n ==> (null_vector(a, v) == represented(out, h, v))
}

spec fn padded(m: int, v: Seq<bool>) -> Seq<bool> {
    Seq::new((m + v.len()) as nat, |j: int| j >= m && v[j - m])
}

spec fn identity_cols(m: int, n: int) -> Seq<int> {
    Seq::new(n as nat, |i: int| m + i)
}

spec fn cols(p: Seq<usize>) -> Seq<int> {
    Seq::new(p.len(), |i: int| p[i] as int)
}

spec fn suffix(p: Seq<usize>, m: int, start: int) -> Seq<int> {
    Seq::new((p.len() - start) as nat, |i: int| p[start + i] - m)
}

proof fn initial_mix(a: Rows, t: Rows, v: Seq<bool>, j: int, k: nat)
    requires
        augmented(a, v.len() as int, t, v.len() as int),
        k <= v.len(),
        0 <= j < a.len() + v.len(),
    ensures
        mix(t, identity_cols(a.len() as int, v.len() as int), padded(a.len() as int, v), j, k) == (
        if j < a.len() {
            dot(a, j, v, k)
        } else {
            j < a.len() + k && v[j - a.len()]
        }),
    decreases k,
{
    if k > 0 {
        initial_mix(a, t, v, j, (k - 1) as nat);
        assert(bit(t, k - 1, j) == (if j < a.len() {
            bit(a, j, k - 1)
        } else {
            j == a.len() + k - 1
        }));
    }
}

proof fn final_mix(
    b: Rows,
    p: Seq<usize>,
    m: int,
    v: Seq<bool>,
    start: int,
    out: Basis,
    j: int,
    k: nat,
)
    requires
        0 <= m,
        extracted(b, p, m, v.len() as int, start, out),
        reduced(b, p, m + v.len()),
        k <= p.len(),
        0 <= j < m + v.len(),
    ensures
        mix(b, cols(p), padded(m, v), j, k) == (j >= m && k > start && rebuild(
            out,
            suffix(p, m, start),
            v,
            j - m,
            (k - start) as nat,
        )),
    decreases k,
{
    if k > 0 {
        final_mix(b, p, m, v, start, out, j, (k - 1) as nat);
        if k > start && j >= m {
            assert(out[k - 1 - start]@[j - m] == (if bit(b, k - 1, j) {
                1u8
            } else {
                0u8
            }));
            reveal_with_fuel(rebuild, 2);
        }
    }
}

proof fn kernel_correct(a: Rows, n: int, t: Rows, b: Rows, p: Seq<usize>, out: Basis)
    requires
        0 <= n,
        augmented(a, n, t, n),
        stage(t, b, a.len() + n, p, a.len() + n),
        extracted(b, p, a.len() as int, n, p.len() - out.len(), out),
    ensures
        basis(a, n, out, suffix(p, a.len() as int, p.len() - out.len())),
{
    let m = a.len() as int;
    let start = p.len() - out.len();
    let w = m + n;
    let q = identity_cols(m, n);
    let s = cols(p);
    let h = suffix(p, m, start);
    assert(coordinates(t, q, w));
    assert(coordinates(b, s, w));
    assert forall|i: int, r: int| 0 <= i < h.len() && 0 <= r < h.len() implies (out[r]@[h[i]] == 1)
        == (r == i) by {
        assert(bit(b, start + r, p[start + i] as int) == (r == i));
    }
    assert forall|v: Seq<bool>| #[trigger] v.len() == n implies (null_vector(a, v) == represented(
        out,
        h,
        v,
    )) by {
        let x = padded(m, v);
        assert forall|j: int| 0 <= j < w implies #[trigger] mix(t, q, x, j, q.len()) == (if j < m {
            dot(a, j, v, v.len())
        } else {
            v[j - m]
        }) by {
            initial_mix(a, t, v, j, v.len());
        }
        assert forall|j: int| 0 <= j < w implies mix(b, s, x, j, s.len()) == (j >= m && rebuild(
            out,
            h,
            v,
            j - m,
            out.len(),
        )) by {
            final_mix(b, p, m, v, start, out, j, p.len());
        }
        if null_vector(a, v) {
            assert forall|j: int| 0 <= j < n implies rebuild(out, h, v, j, out.len())
                == #[trigger] v[j] by {
                transfer(t, b, q, s, w, x, m + j);
            }
        }
        if represented(out, h, v) {
            assert forall|j: int| 0 <= j < m implies !dot(a, j, v, v.len()) by {
                transfer(b, t, s, q, w, x, j);
            }
        }
    }
}

} // verus!
