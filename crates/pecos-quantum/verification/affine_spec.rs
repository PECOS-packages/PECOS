// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Proofs for the packed augmented-system solver.
use super::*;
verus! {

pub(super) open spec fn pivot(p: Seq<usize>, c: int) -> bool {
    exists|r: int| 0 <= r < p.len() && p[r] == c
}

pub(super) open spec fn generated(
    b: Rows,
    p: Seq<usize>,
    n: int,
    c: int,
    v: Seq<u64>,
    k: int,
) -> bool {
    &&& v.len() == (n + 63) / 64
    &&& forall|j: int|
        0 <= j < v.len() * 64 ==> test_bit(v, j) == ((c < n && j == c) || exists|r: int|
            0 <= r < k && #[trigger] p[r] == j && bit(b, r, c))
}

// Columns before c are partitioned into r pivots and the free columns f.
pub(super) open spec fn partition(p: Seq<usize>, f: Seq<int>, c: int, r: int) -> bool {
    &&& 0 <= r <= p.len()
    &&& c == r + f.len()
    &&& forall|i: int| 0 <= i < p.len() ==> (p[i] < c) == (i < r)
    &&& forall|i: int| 0 <= i < f.len() ==> 0 <= #[trigger] f[i] < c && !pivot(p, f[i])
    &&& forall|i: int, j: int| 0 <= i < j < f.len() ==> f[i] < f[j]
    &&& forall|j: int| 0 <= j < c ==> pivot(p, j) || f.contains(j)
}

// Extending the scan by one variable keeps all earlier free coordinates.
pub(super) proof fn cover(p: Seq<usize>, prev: Seq<int>, free: Seq<int>, c: int, r: int)
    requires
        0 <= c,
        forall|j: int| 0 <= j < c ==> pivot(p, j) || prev.contains(j),
        (free == prev.push(c) || (free == prev && 0 < r <= p.len() && p[r - 1] == c)),
    ensures
        forall|j: int| 0 <= j < c + 1 ==> pivot(p, j) || free.contains(j),
{
    assert forall|j: int| 0 <= j < c + 1 implies pivot(p, j) || free.contains(j) by {
        if j < c && !pivot(p, j) {
            let i = choose|i: int| 0 <= i < prev.len() && prev[i] == j;
            assert(free[i] == j);
        } else if j == c && free.len() > prev.len() {
            assert(free[prev.len() as int] == j);
        }
    }
}

pub(super) open spec fn extracted_affine(
    a: Rows,
    b: Rows,
    n: int,
    p: Seq<usize>,
    f: Seq<int>,
    v: Seq<u64>,
    d: Rows,
) -> bool {
    &&& stage(a, b, n + 1, p, n + 1)
    &&& reduced(b, p, n)
    &&& partition(p, f, n, p.len() as int)
    &&& generated(b, p, n, n, v, p.len() as int)
    &&& d.len() == f.len()
    &&& forall|i: int| 0 <= i < f.len() ==> generated(b, p, n, #[trigger] f[i], d[i]@, p.len() as int)
}

// t = true represents A x = b, t = false represents A x = 0.
spec fn solves(a: Rows, x: Seq<bool>, t: bool) -> bool {
    forall|i: int|
        0 <= i < a.len() ==> #[trigger] dot(a, i, x, x.len()) == (t && bit(a, i, x.len() as int))
}

spec fn scalar(y: Seq<bool>, x: Seq<bool>, k: nat) -> bool
    decreases k,
{
    k > 0 && (scalar(y, x, (k - 1) as nat) != (y[k - 1] && x[k - 1]))
}

proof fn scalar_linear(y: Seq<bool>, z: Seq<bool>, x: Seq<bool>, k: nat)
    requires
        k <= x.len(),
        k <= y.len(),
        k <= z.len(),
        y.len() == z.len(),
    ensures
        scalar(sum(y, z), x, k) == (scalar(y, x, k) != scalar(z, x, k)),
    decreases k,
{
    if k > 0 {
        scalar_linear(y, z, x, (k - 1) as nat);
    }
}

proof fn scalar_row(a: Rows, i: int, x: Seq<bool>, k: nat)
    requires
        0 <= i < a.len(),
        k <= x.len(),
    ensures
        scalar(row(a, i, x.len() as int + 1), x, k) == dot(a, i, x, k),
    decreases k,
{
    if k > 0 {
        scalar_row(a, i, x, (k - 1) as nat);
    }
}

proof fn same_system(a: Rows, b: Rows, x: Seq<bool>, t: bool)
    requires
        equivalent(a, b, x.len() as int + 1),
    ensures
        solves(a, x, t) == solves(b, x, t),
{
    let n = x.len() as int;
    let pred = |y: Seq<bool>| scalar(y, x, x.len()) == (t && y[n]);
    assert forall|y: Seq<bool>, z: Seq<bool>|
        y.len() == n + 1 && z.len() == n + 1 && pred(y) && pred(z) implies pred(sum(y, z)) by {
        scalar_linear(y, z, x, x.len());
    }
    assert(closed(pred, n + 1));
    assert forall|a: Rows| all(a, n + 1, pred) == solves(a, x, t) by {
        if solves(a, x, t) {
            assert forall|i: int| 0 <= i < a.len() implies pred(#[trigger] row(a, i, n + 1)) by {
                scalar_row(a, i, x, x.len());
            }
        }
        assert(solves(a, x, t) ==> all(a, n + 1, pred));
        if all(a, n + 1, pred) {
            assert forall|i: int| 0 <= i < a.len() implies #[trigger] dot(a, i, x, x.len()) == (t
                && bit(a, i, n)) by {
                scalar_row(a, i, x, x.len());
                assert(pred(row(a, i, n + 1)));
            }
        }
    }
    assert(all(a, n + 1, pred) == all(b, n + 1, pred));
}

// At most two terms contribute in each reduced equation, the pivot and
// the selected free column. The latter is absent for the particular point.
proof fn sparse_dot(b: Rows, p: Seq<usize>, n: int, c: int, v: Seq<u64>, i: int, k: nat)
    requires
        0 <= n,
        reduced(b, p, n + 1),
        0 <= c <= n,
        !pivot(p, c),
        generated(b, p, n, c, v, p.len() as int),
        0 <= i < b.len(),
        k <= n,
    ensures
        dot(b, i, unpack(v, n), k) == ((i < p.len() && p[i] < k && bit(b, i, c)) != (c < k && bit(
            b,
            i,
            c,
        ))),
    decreases k,
{
    if k > 0 {
        sparse_dot(b, p, n, c, v, i, (k - 1) as nat);
        let j = k - 1;
        if pivot(p, j) {
            let r = choose|r: int| 0 <= r < p.len() && p[r] == j;
            assert(bit(b, i, j) == (i == r));
            assert(test_bit(v, j) == bit(b, r, c));
        }
    }
}

spec fn unpack(v: Seq<u64>, n: int) -> Seq<bool> {
    Seq::new(n as nat, |j: int| test_bit(v, j))
}

proof fn row_solves(b: Rows, p: Seq<usize>, n: int, c: int, v: Seq<u64>)
    requires
        0 <= n,
        reduced(b, p, n + 1),
        reduced(b, p, n),
        0 <= c <= n,
        !pivot(p, c),
        generated(b, p, n, c, v, p.len() as int),
    ensures
        solves(b, unpack(v, n), c == n),
{
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] dot(
        b,
        i,
        unpack(v, n),
        unpack(v, n).len(),
    ) == (c == n && bit(b, i, n)) by {
        sparse_dot(b, p, n, c, v, i, n as nat);
    }
}

// If two vectors agree at all free columns, only the pivot of row i
// can contribute to the difference of these dot products.
proof fn difference(b: Rows, p: Seq<usize>, n: int, i: int, x: Seq<bool>, y: Seq<bool>, k: nat)
    requires
        reduced(b, p, n + 1),
        x.len() == n,
        y.len() == n,
        k <= n,
        0 <= i < p.len(),
        forall|j: int| 0 <= j < n && !pivot(p, j) ==> x[j] == y[j],
    ensures
        (dot(b, i, x, k) != dot(b, i, y, k)) == (p[i] < k && x[p[i] as int] != y[p[i] as int]),
    decreases k,
{
    if k > 0 {
        difference(b, p, n, i, x, y, (k - 1) as nat);
        if pivot(p, k - 1) {
            let r = choose|r: int| 0 <= r < p.len() && p[r] == k - 1;
            assert(bit(b, i, k - 1) == (r == i));
        }
    }
}

pub(super) proof fn inconsistent(a: Rows, b: Rows, n: int, p: Seq<usize>)
    requires
        stage(a, b, n + 1, p, n + 1),
        pivot(p, n),
    ensures
        result_ok(a, n, None),
{
    let i = choose|i: int| 0 <= i < p.len() && p[i] == n;
    assert(bit(b, i, n));
    assert forall|x: Seq<bool>| #[trigger] x.len() == n implies !solves(a, x, true) by {
        same_system(a, b, x, true);
        zero_dot(b, i, x, x.len());
    }
}

proof fn zero_dot(a: Rows, i: int, x: Seq<bool>, k: nat)
    requires
        k <= x.len(),
        forall|j: int| 0 <= j < k ==> !bit(a, i, j) || !#[trigger] x[j],
    ensures
        !dot(a, i, x, k),
    decreases k,
{
    if k > 0 {
        zero_dot(a, i, x, (k - 1) as nat);
    }
}

proof fn add_dot(a: Rows, i: int, x: Seq<bool>, y: Seq<bool>, k: nat)
    requires
        k <= x.len(),
        x.len() == y.len(),
    ensures
        dot(a, i, sum(x, y), k) == (dot(a, i, x, k) != dot(a, i, y, k)),
    decreases k,
{
    if k > 0 {
        add_dot(a, i, x, y, (k - 1) as nat);
    }
}

proof fn add_solutions(a: Rows, x: Seq<bool>, y: Seq<bool>, t: bool)
    requires
        x.len() == y.len(),
        solves(a, x, t),
        solves(a, y, false),
    ensures
        solves(a, sum(x, y), t),
{
    assert forall|i: int| 0 <= i < a.len() implies #[trigger] dot(a, i, sum(x, y), sum(x, y).len())
        == (t && bit(a, i, x.len() as int)) by {
        add_dot(a, i, x, y, x.len());
    }
}

spec fn candidate(v: Seq<u64>, d: Rows, f: Seq<int>, x: Seq<bool>) -> Seq<bool> {
    sum(unpack(v, x.len() as int), Seq::new(x.len(), |j: int| mix(d, f, x, j, f.len())))
}

proof fn span_solution(a: Rows, n: int, v: Seq<u64>, d: Rows, f: Seq<int>, x: Seq<bool>)
    requires
        x.len() == n,
        coordinates(d, f, n),
        solves(a, unpack(v, n), true),
        forall|i: int| 0 <= i < d.len() ==> solves(a, #[trigger] row(d, i, n), false),
    ensures
        solves(a, candidate(v, d, f, x), true),
{
    let pred = |z: Seq<bool>| solves(a, z, false);
    assert forall|y: Seq<bool>, z: Seq<bool>|
        y.len() == n && z.len() == n && pred(y) && pred(z) implies pred(sum(y, z)) by {
        add_solutions(a, y, z, false);
    }
    let zero = Seq::new(n as nat, |_: int| false);
    assert forall|i: int| 0 <= i < a.len() implies !dot(a, i, zero, zero.len()) by {
        zero_dot(a, i, zero, zero.len());
    }
    combine(d, f, n, x, pred, f.len());
    add_solutions(a, unpack(v, n), Seq::new(x.len(), |j: int| mix(d, f, x, j, f.len())), true);
}

// Free columns form an identity minor. Reading them recovers the
// coefficient vector without solving another system.
proof fn recover(d: Rows, f: Seq<int>, x: Seq<bool>, i: int, k: nat)
    requires
        coordinates(d, f, x.len() as int),
        0 <= i < f.len(),
        k <= f.len(),
    ensures
        mix(d, f, x, f[i], k) == (i < k && x[f[i]]),
    decreases k,
{
    if k > 0 {
        recover(d, f, x, i, (k - 1) as nat);
        assert(bit(d, k - 1, f[i]) == (i == k - 1));
    }
}

// A candidate uses x at the free coordinates to choose direction rows.
// Every such candidate is a solution. Exactly the solutions are fixed
// points of this reconstruction, including the unique-solution case.
spec fn affine_space(a: Rows, n: int, v: Seq<u64>, d: Rows, f: Seq<int>) -> bool {
    &&& v.len() == (n + 63) / 64 && shape(d, n)
    &&& zero_padding(d, n)
    &&& f.len() == d.len() && coordinates(d, f, n)
    &&& forall|i: int, j: int| 0 <= i < j < f.len() ==> f[i] < f[j]
    // Each free column is the last set bit of the corresponding direction.
    &&& forall|i: int, j: int| 0 <= i < f.len() && f[i] < j < n ==> !bit(d, i, j)
    &&& solves(a, unpack(v, n), true)
    &&& forall|i: int|
        0 <= i < f.len() ==> !test_bit(v, f[i]) && solves(a, #[trigger] row(d, i, n), false)
    &&& forall|x: Seq<bool>| x.len() == n ==> solves(a, #[trigger] candidate(v, d, f, x), true)
    &&& forall|x: Seq<bool>|
        x.len() == n ==> (#[trigger] solves(a, x, true) == (candidate(v, d, f, x) == x))
}

pub(super) proof fn affine_correct(
    a: Rows,
    b: Rows,
    n: int,
    p: Seq<usize>,
    f: Seq<int>,
    point: Vec<u64>,
    dense: Vec<u8>,
    directions: Vec<Vec<u64>>,
)
    requires
        0 <= n,
        extracted_affine(a, b, n, p, f, point@, directions@),
        encodes(dense@, point@, n),
    ensures
        result_ok(a, n, Some((dense, directions))),
{
    let v = point@;
    let d = directions@;
    row_solves(b, p, n, n, v);
    same_system(a, b, unpack(v, n), true);
    assert forall|i: int| 0 <= i < f.len() implies !test_bit(v, f[i]) && solves(
        a,
        #[trigger] row(d, i, n),
        false,
    ) by {
        row_solves(b, p, n, f[i], d[i]@);
        assert(row(d, i, n) =~= unpack(d[i]@, n));
        same_system(a, b, row(d, i, n), false);
    }
    assert forall|i: int, r: int| 0 <= i < f.len() && 0 <= r < d.len() implies bit(d, r, f[i]) == (i
        == r) by {
        assert(test_bit(d[r]@, f[i]) == (f[i] == f[r]));
    }
    assert(coordinates(d, f, n));
    assert forall|i: int, j: int| 0 <= i < f.len() && f[i] < j < n implies !bit(d, i, j) by {
        assert(generated(b, p, n, f[i], d[i]@, p.len() as int));
        if test_bit(d[i]@, j) {
            let r = choose|r: int| 0 <= r < p.len() && #[trigger] p[r] == j && bit(b, r, f[i]);
            assert(f[i] < p[r]);
            assert(!bit(b, r, f[i]));
        }
    }
    assert forall|i: int| 0 <= i < d.len() implies #[trigger] d[i]@.len() == (n + 63) / 64 by {
        assert(generated(b, p, n, f[i], d[i]@, p.len() as int));
    }
    assert forall|i: int, j: int| 0 <= i < d.len() && n <= j < d[i]@.len() * 64 implies !bit(
        d,
        i,
        j,
    ) by {
        assert(generated(b, p, n, f[i], d[i]@, p.len() as int));
        assert(!test_bit(d[i]@, j));
    }
    assert forall|x: Seq<bool>| x.len() == n implies solves(
        a,
        #[trigger] candidate(v, d, f, x),
        true,
    ) by {
        span_solution(a, n, v, d, f, x);
    }
    assert forall|x: Seq<bool>| x.len() == n implies (#[trigger] solves(a, x, true) == (candidate(
        v,
        d,
        f,
        x,
    ) == x)) by {
        let y = candidate(v, d, f, x);
        if solves(a, x, true) {
            same_system(a, b, x, true);
            same_system(a, b, y, true);
            assert forall|j: int| 0 <= j < n && !pivot(p, j) implies x[j] == y[j] by {
                assert(f.contains(j));
                let i = choose|i: int| 0 <= i < f.len() && f[i] == j;
                recover(d, f, x, i, f.len());
            }
            assert forall|j: int| 0 <= j < n implies x[j] == y[j] by {
                if pivot(p, j) {
                    let i = choose|i: int| 0 <= i < p.len() && p[i] == j;
                    difference(b, p, n, i, x, y, x.len());
                }
            }
            assert(x =~= y);
        }
    }
    assert(affine_space(a, n, v, d, f));
    let out = Some((dense, directions));
    assert(encodes(out.unwrap().0@, v, n));
    assert(affine_space(a, n, v, out.unwrap().1@, f));
}

pub(super) open spec fn encodes(dense: Seq<u8>, v: Seq<u64>, n: int) -> bool {
    &&& dense.len() == n
    &&& forall|j: int| 0 <= j < n ==> #[trigger] dense[j] == (if test_bit(v, j) { 1u8 } else { 0u8 })
}

pub(super) closed spec fn result_ok(
    a: Rows,
    n: int,
    out: Option<(Vec<u8>, Vec<Vec<u64>>)>,
) -> bool {
    match out {
        None => forall|x: Seq<bool>| #[trigger] x.len() == n ==> !solves(a, x, true),
        Some((dense, d)) => exists|v: Seq<u64>, f: Seq<int>|
            encodes(dense@, v, n) && affine_space(a, n, v, d@, f),
    }
}

// Check that callers get the full result contract for every valid input.
// This also guards against accidentally dropping the solver postcondition.
fn check_solve(a: &mut [Vec<u64>], n: usize) -> (out: Option<(Vec<u8>, Vec<Vec<u64>>)>)
    requires
        shape(old(a)@, n + 1),
        n < usize::MAX,
    ensures
        result_ok(old(a)@, n as int, out),
{
    affine::solve(a, n)
}

} // verus!
