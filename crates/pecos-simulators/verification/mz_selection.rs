// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Paired-tableau contract for deterministic Z measurement.
//!
//! `selection` characterizes membership in the stabilizer span and the
//! unique packed mask. `check_dispatch` connects that result to the shared
//! scan on the supplied X planes. `check_fixed` derives a real phase and
//! checks both sign helpers for the selected mask. The caller supplies a
//! complete paired tableau with zero padding and Hermitian stabilizers.
use self::mz_rows::layouts::check_layouts;
use super::dense_views::transposed;
use super::set_bits::{bit, clear_lowest};
use super::{block, check_product, product, scalar, Action};
use vstd::prelude::*;

#[path = "mz_pivot.rs"]
mod mz_pivot;
#[path = "mz_rows.rs"]
mod mz_rows;
#[path = "../src/dense_stab_variants/mz_scan.rs"]
mod mz_scan;

verus! {

struct Tableau {
    n: int,
    sx: Seq<u64>,
    sz: Seq<u64>,
    dx: Seq<u64>,
    dz: Seq<u64>,
}

#[derive(Clone, Copy)]
struct Site {
    x: bool,
    z: bool,
}

type Label = Seq<Site>;

spec fn width(n: int) -> int {
    (n + 63) / 64
}

spec fn column(plane: Seq<u64>, n: int, q: int) -> Seq<u64> {
    let base = q * width(n);
    plane.subrange(base, base + width(n))
}

spec fn selected(m: Seq<u64>, i: int) -> bool {
    bit(m[i / 64], (i % 64) as u32)
}

// Read row i at the flat offsets used by the product kernel. Prove that
// projecting a column then selecting a bit gives the same coordinates.
spec fn entry(plane: Seq<u64>, n: int, q: int, i: int) -> bool {
    bit(plane[q * width(n) + i / 64], (i % 64) as u32)
}

proof fn column_bit(plane: Seq<u64>, n: int, q: int, i: int)
    requires
        0 <= i < 64 * width(n),
        0 <= q < n,
        plane.len() == n * width(n),
    ensures
        selected(column(plane, n, q), i) == entry(plane, n, q, i),
{
    let w = width(n);
    assert(0 <= q * w && q * w + w <= n * w) by (nonlinear_arith)
        requires
            0 <= q < n,
            w > 0,
    ;
    assert(0 <= i / 64 < w);
    assert(column(plane, n, q)[i / 64] == plane[q * w + i / 64]);
}

spec fn row(t: Tableau, i: int, dual: bool) -> Label {
    let x = if dual {
        t.dx
    } else {
        t.sx
    };
    let z = if dual {
        t.dz
    } else {
        t.sz
    };
    Seq::new(t.n as nat, |q: int| Site { x: entry(x, t.n, q, i), z: entry(z, t.n, q, i) })
}

spec fn target(n: int, q: int) -> Label {
    Seq::new(n as nat, |j: int| Site { x: false, z: j == q })
}

spec fn plus(a: Label, b: Label) -> Label {
    Seq::new(a.len(), |j: int| Site { x: a[j].x != b[j].x, z: a[j].z != b[j].z })
}

// The symplectic pairing is one exactly when two Paulis anticommute.
spec fn pair(a: Label, b: Label, k: int) -> bool
    decreases k,
{
    if k <= 0 {
        false
    } else {
        let j = k - 1;
        pair(a, b, j) != ((a[j].x && b[j].z) != (a[j].z && b[j].x))
    }
}

proof fn linear(a: Label, b: Label, c: Label, k: int)
    requires
        0 <= k <= a.len(),
        a.len() == b.len() == c.len(),
    ensures
        pair(plus(a, b), c, k) == (pair(a, c, k) != pair(b, c, k)),
    decreases k,
{
    if k > 0 {
        linear(a, b, c, k - 1);
        assert(plus(a, b)[k - 1].x == (a[k - 1].x != b[k - 1].x));
        assert(plus(a, b)[k - 1].z == (a[k - 1].z != b[k - 1].z));
    }
}

proof fn pair_z(n: int, q: int, b: Label, k: int)
    requires
        n == b.len(),
        0 <= k <= n,
        q >= 0,
    ensures
        pair(target(n, q), b, k) == (q < k && b[q].x),
    decreases k,
{
    if k > 0 {
        pair_z(n, q, b, k - 1);
        assert(target(n, q)[k - 1] == (Site { x: false, z: k - 1 == q }));
    }
}

// Stabilizers commute with every stabilizer. Each anticommutes with
// exactly its own destabilizer. No destabilizer signs are needed.
spec fn paired(t: Tableau) -> bool {
    forall|i: int, j: int, dual: bool|
        0 <= i < t.n && 0 <= j < t.n ==> #[trigger] pair(row(t, i, false), row(t, j, dual), t.n)
            == (dual && i == j)
}

// Completeness means that the commutators with all 2n rows distinguish
// any two different Pauli labels. Signs are deliberately absent here.
spec fn complete(t: Tableau) -> bool {
    forall|a: Label, b: Label|
        #![trigger signatures_match(t,a,b)]
        a.len() == t.n && b.len() == t.n && signatures_match(t, a, b) ==> a == b
}

spec fn signatures_match(t: Tableau, a: Label, b: Label) -> bool {
    forall|j: int, dual: bool|
        0 <= j < t.n ==> #[trigger] pair(a, row(t, j, dual), t.n) == pair(b, row(t, j, dual), t.n)
}

// The unsigned label of a product of the first k masked stabilizers.
spec fn support(t: Tableau, m: Seq<u64>, k: int) -> Label
    decreases k,
{
    // With q = n, no site in 0..n is marked, giving the identity.
    if k <= 0 {
        target(t.n, t.n)
    } else {
        let p = support(t, m, k - 1);
        if selected(m, k - 1) {
            plus(p, row(t, k - 1, false))
        } else {
            p
        }
    }
}

// Pairing a product with destabilizer j extracts coefficient j.
// Pairing it with any stabilizer gives zero.
proof fn coefficients(t: Tableau, m: Seq<u64>, k: int, j: int, dual: bool)
    requires
        paired(t),
        padded(m, t.n),
        0 <= k <= t.n,
        0 <= j < t.n,
    ensures
        support(t, m, k).len() == t.n,
        pair(support(t, m, k), row(t, j, dual), t.n) == (dual && j < k && selected(m, j)),
    decreases k,
{
    let b = row(t, j, dual);
    if k == 0 {
        pair_z(t.n, t.n, b, t.n);
    } else {
        coefficients(t, m, k - 1, j, dual);
        if selected(m, k - 1) {
            linear(support(t, m, k - 1), row(t, k - 1, false), b, t.n);
            assert(pair(row(t, k - 1, false), b, t.n) == (dual && k - 1 == j));
        }
    }
}

proof fn four_zero(a: u64, b: u64, c: u64, d: u64)
    ensures
        (a | b | c | d == 0) == (a == 0 && b == 0 && c == 0 && d == 0),
{
    assert((a | b | c | d == 0) == (a == 0 && b == 0 && c == 0 && d == 0)) by (bit_vector);
}

proof fn skip_four(s: Seq<u64>)
    requires
        s.len() >= 4,
        s[0] == s[1] == s[2] == s[3] == 0,
    ensures
        clear(s) == clear(s.subrange(4, s.len() as int)),
{
    let tail = s.subrange(4, s.len() as int);
    if clear(s) {
        assert forall|k: int| 0 <= k < tail.len() implies #[trigger] tail[k] == 0 by {
            assert(tail[k] == s[k + 4]);
        }
    } else if clear(tail) {
        assert forall|k: int| 0 <= k < s.len() implies #[trigger] s[k] == 0 by {
            if k >= 4 {
                assert(s[k] == tail[k - 4]);
            }
        }
    }
}

pub(crate) open spec fn clear(m: Seq<u64>) -> bool {
    forall|w: int| 0 <= w < m.len() ==> #[trigger] m[w] == 0
}

spec fn padded(m: Seq<u64>, n: int) -> bool {
    m.len() == width(n) && forall|i: int| n <= i < 64 * m.len() ==> !#[trigger] selected(m, i)
}

spec fn valid(t: Tableau, q: int) -> bool {
    &&& 0 <= q < t.n
    &&& t.sx.len() == t.sz.len() == t.dx.len() == t.dz.len() == t.n * width(t.n)
    &&& padded(column(t.sx, t.n, q), t.n)
    &&& padded(column(t.dx, t.n, q), t.n)
    &&& paired(t)
    &&& complete(t)
}

proof fn zero_at(m: Seq<u64>, i: int)
    requires
        clear(m),
        0 <= i < 64 * m.len(),
    ensures
        !selected(m, i),
{
    let lane = (i % 64) as u32;
    assert(m[i / 64] == 0);
    assert((0u64 >> lane) & 1 == 0) by (bit_vector)
        requires
            lane < 64,
    ;
}

proof fn zero_column(m: Seq<u64>, n: int)
    requires
        padded(m, n),
        0 <= n,
        forall|i: int| 0 <= i < n ==> !#[trigger] selected(m, i),
    ensures
        clear(m),
{
    assert forall|w: int| 0 <= w < m.len() implies #[trigger] m[w] == 0 by {
        if m[w] != 0 {
            let lane = m[w].trailing_zeros();
            let i = 64 * w + lane;
            assert(lane < 64 && (m[w] >> lane) & 1 == 1);
            assert(i / 64 == w && i % 64 == lane);
            assert(!selected(m, i));
        }
    }
}

// No hidden choices are possible in the padding bits.
proof fn same_mask(m: Seq<u64>, d: Seq<u64>, n: int)
    requires
        n >= 0,
        padded(m, n),
        padded(d, n),
        forall|i: int| 0 <= i < n ==> #[trigger] selected(m, i) == selected(d, i),
    ensures
        m == d,
{
    assert forall|w: int| 0 <= w < m.len() implies m[w] == d[w] by {
        let a = m[w];
        let b = d[w];
        if a != b {
            assert(a ^ b != 0) by (bit_vector)
                requires
                    a != b,
            ;
            let lane = (a ^ b).trailing_zeros();
            assert(lane < 64 && ((a ^ b) >> lane) & 1 == 1);
            assert(((a >> lane) & 1 != 0) != ((b >> lane) & 1 != 0)) by (bit_vector)
                requires
                    lane < 64,
                    ((a ^ b) >> lane) & 1 == 1,
            ;
            let i = 64 * w + lane;
            assert(i / 64 == w && i % 64 == lane);
            assert(selected(m, i) == selected(d, i));
        }
    }
    assert(m =~= d);
}

// Z(q) is in the stabilizer span exactly when the stabilizer X column
// is zero. The destabilizer X column is then the unique selection.
proof fn selection(t: Tableau, q: int, m: Seq<u64>)
    requires
        valid(t, q),
        padded(m, t.n),
    ensures
        (support(t, m, t.n) == target(t.n, q)) == (clear(column(t.sx, t.n, q)) && m == column(
            t.dx,
            t.n,
            q,
        )),
{
    let a = support(t, m, t.n);
    let b = target(t.n, q);
    let sx = column(t.sx, t.n, q);
    let dx = column(t.dx, t.n, q);
    if a == b {
        assert forall|j: int|
            #![trigger selected(m,j)]
            #![trigger selected(sx,j)]
            0 <= j < t.n implies !selected(sx, j) && selected(m, j) == selected(dx, j) by {
            column_bit(t.sx, t.n, q, j);
            column_bit(t.dx, t.n, q, j);
            coefficients(t, m, t.n, j, false);
            coefficients(t, m, t.n, j, true);
            pair_z(t.n, q, row(t, j, false), t.n);
            pair_z(t.n, q, row(t, j, true), t.n);
        }
        zero_column(sx, t.n);
        same_mask(m, dx, t.n);
    } else if clear(sx) && m == dx {
        coefficients(t, m, t.n, 0, false);  // Establish the support length.
        assert forall|j: int, dual: bool| 0 <= j < t.n implies #[trigger] pair(
            a,
            row(t, j, dual),
            t.n,
        ) == pair(b, row(t, j, dual), t.n) by {
            column_bit(t.sx, t.n, q, j);
            column_bit(t.dx, t.n, q, j);
            coefficients(t, m, t.n, j, dual);
            pair_z(t.n, q, row(t, j, dual), t.n);
            zero_at(sx, j);
        }
        assert(signatures_match(t, a, b));
        assert(a == b);
    }
}

// Link the production scan and slices to the selection theorem. In the
// random case no padded generator mask can represent Z on this site.
fn check_dispatch<'a>(
    Ghost(t): Ghost<Tableau>,
    q: usize,
    stride: usize,
    sx: &[u64],
    dx: &'a [u64],
) -> (result: Option<&'a [u64]>)
    requires
        valid(t, q as int),
        stride == width(t.n),
        sx@ == t.sx,
        dx@ == t.dx,
    ensures
        result.is_some() == clear(column(t.sx, t.n, q as int)),
        match result {
            Some(mask) => mask@ == column(t.dx, t.n, q as int) && support(t, mask@, t.n) == target(
                t.n,
                q as int,
            ),
            None => forall|m: Seq<u64>|
                padded(m, t.n) ==> #[trigger] support(t, m, t.n) != target(t.n, q as int),
        },
{
    proof {
        assert(q * stride + stride <= t.n * stride) by (nonlinear_arith)
            requires
                q < t.n,
                stride > 0,
        ;
    }
    let result = mz_scan::fixed_mask(sx, dx, stride, q);
    proof {
        match result {
            Some(mask) => selection(t, q as int, mask@),
            None => {
                assert forall|m: Seq<u64>| padded(m, t.n) implies #[trigger] support(t, m, t.n)
                    != target(t.n, q as int) by {
                    selection(t, q as int, m);
                }
            },
        }
    }
    result
}

// In X-before-Z order, i^p X^x Z^z is Hermitian iff p mod 2 = x.z mod 2.
spec fn overlap(a: Label, k: int) -> bool
    decreases k,
{
    k > 0 && (overlap(a, k - 1) != (a[k - 1].x && a[k - 1].z))
}

spec fn hermitian(t: Tableau, imag: Seq<u64>) -> bool {
    imag.len() == width(t.n) && forall|i: int|
        0 <= i < t.n ==> #[trigger] selected(imag, i) == overlap(row(t, i, false), t.n)
}

proof fn overlap_sum(a: Label, b: Label, k: int)
    requires
        0 <= k <= a.len(),
        a.len() == b.len(),
    ensures
        overlap(plus(a, b), k) == ((overlap(a, k) != overlap(b, k)) != pair(a, b, k)),
    decreases k,
{
    if k > 0 {
        overlap_sum(a, b, k - 1);
        assert(plus(a, b)[k - 1].x == (a[k - 1].x != b[k - 1].x));
        assert(plus(a, b)[k - 1].z == (a[k - 1].z != b[k - 1].z));
    }
}

proof fn diagonal(n: int, q: int, k: int)
    requires
        0 <= k <= n,
    ensures
        !overlap(target(n, q), k),
    decreases k,
{
    if k > 0 {
        diagonal(n, q, k - 1);
        assert(!target(n, q)[k - 1].x);
    }
}

// Appending a selected row changes overlap by exactly its stored i bit.
// The cross term vanishes because the prefix commutes with the row.
spec fn parity(t: Tableau, m: Seq<u64>, k: int) -> bool {
    overlap(
        support(
            t,
            m,
            if k <= t.n {
                k
            } else {
                t.n
            },
        ),
        t.n,
    )
}

proof fn append(t: Tableau, m: Seq<u64>, imag: Seq<u64>, k: int)
    requires
        paired(t),
        padded(m, t.n),
        hermitian(t, imag),
        0 <= k < 64 * m.len(),
    ensures
        parity(t, m, k + 1) == (parity(t, m, k) != (selected(m, k) && selected(imag, k))),
{
    if k >= t.n {
        assert(!selected(m, k));
    } else if selected(m, k) {
        coefficients(t, m, k, k, false);
        overlap_sum(support(t, m, k), row(t, k, false), t.n);
        assert(selected(imag, k) == overlap(row(t, k, false), t.n));
    }
}

spec fn suffix(word: u64, lane: int) -> u64 {
    if 0 <= lane < 64 {
        word >> (lane as u32)
    } else {
        0
    }
}

proof fn shift(word: u64, lane: int)
    requires
        0 <= lane < 64,
    ensures
        bit(suffix(word, lane), 0) == bit(word, lane as u32),
        suffix(word, lane) / 2 == suffix(word, lane + 1),
{
    let l = lane as u32;
    assert(((word >> l) >> 0) == word >> l) by (bit_vector);
    if l < 63 {
        assert((word >> l) / 2 == word >> (l + 1) as u32) by (bit_vector)
            requires
                l < 63,
        ;
    } else {
        assert((word >> 63) / 2 == 0) by (bit_vector);
    }
}

// Fold the remaining lanes of word w in the same order as scalar().
// Crossing signs and explicit minus signs cannot change this parity.
proof fn word_parity(t: Tableau, m: Seq<u64>, imag: Seq<u64>, w: int, lane: int, signs: u64)
    requires
        paired(t),
        padded(m, t.n),
        hermitian(t, imag),
        0 <= w < m.len(),
        0 <= lane <= 64,
    ensures
        parity(t, m, 64 * w + 64) == (parity(t, m, 64 * w + lane) != (scalar(
            suffix(m[w], lane),
            signs,
            suffix(imag[w], lane),
        ) % 2 == 1)),
    decreases 64 - lane,
{
    if lane < 64 {
        let k = 64 * w + lane;
        assert(k / 64 == w && k % 64 == lane);
        shift(m[w], lane);
        shift(imag[w], lane);
        append(t, m, imag, k);
        word_parity(t, m, imag, w, lane + 1, signs / 2);
        if suffix(m[w], lane) == 0 {
            assert(0u64 >> 0 == 0 && 0u64 & 1 == 0) by (bit_vector);
        }
    }
}

proof fn even_shift(phase: int, crossings: int)
    ensures
        (phase + 2 * crossings) % 4 % 2 == phase % 2,
{
}

// Z acting on the incoming basis contributes only whole minus signs.
proof fn crossings(x: Seq<u64>, z: Seq<u64>, width: int, w: int, mask: u64, a: Action)
    ensures
        block(x, z, width, w, mask, a).phase % 2 == a.phase % 2,
    decreases mask,
{
    if mask != 0 {
        let lane = mask.trailing_zeros();
        clear_lowest(mask, lane);
        even_shift(a.phase, super::dot(a.basis, z, width, w, lane, a.basis.len() as int));
        let next = super::act(x, z, width, w, lane, a);
        assert(next.phase % 2 == a.phase % 2);
        crossings(x, z, width, w, mask ^ (1u64 << lane), next);
    }
}

proof fn product_parity(t: Tableau, m: Seq<u64>, signs: Seq<u64>, imag: Seq<u64>, words: int)
    requires
        t.n > 0,
        paired(t),
        padded(m, t.n),
        hermitian(t, imag),
        signs.len() == m.len(),
        0 <= words <= m.len(),
    ensures
        (product(t.n, m, signs, imag, t.sx, t.sz, words).phase % 2 == 1) == parity(
            t,
            m,
            64 * words,
        ),
    decreases words,
{
    if words == 0 {
        diagonal(t.n, t.n, t.n);
    } else {
        let w = words - 1;
        product_parity(t, m, signs, imag, w);
        word_parity(t, m, imag, w, 0, signs[w]);
        let a = product(t.n, m, signs, imag, t.sx, t.sz, w);
        let turns = scalar(m[w], signs[w], imag[w]);
        crossings(
            t.sx,
            t.sz,
            m.len() as int,
            w,
            m[w],
            Action { basis: a.basis, phase: (a.phase + turns) % 4 },
        );
        let x = m[w];
        let y = imag[w];
        assert(x >> 0 == x && y >> 0 == y) by (bit_vector);
    }
}

// The same scalar and crossing rules cover the shortcut. With at most
// one factor, there is no incoming X support to contribute a minus.
proof fn one_bit(m: u64, plane: u64)
    requires
        m.count_ones() <= 1,
    ensures
        (m & plane).count_ones() <= 1,
        m != 0 ==> m & ((m - 1) as u64) == 0,
    decreases m,
{
    super::count_step(m);
    super::count_lane(m, plane);
    if m == 0 {
        assert(0u64 & plane == 0) by (bit_vector);
    } else {
        one_bit(m / 2, plane / 2);
        super::count_step(m / 2);
        if m % 2 == 1 {
            assert(m == 1);
            assert(1u64 & 0u64 == 0) by (bit_vector);
            assert(0u64 & (plane / 2) == 0) by (bit_vector);
        } else {
            assert((m >> 0) & 1 == 0) by (bit_vector)
                requires
                    m % 2 == 0,
            ;
            assert(m & ((m - 1) as u64) == 0) by (bit_vector)
                requires
                    m > 0,
                    m % 2 == 0,
                    (m / 2) & ((m / 2 - 1) as u64) == 0,
            ;
        }
    }
}

proof fn no_crossing(n: int, z: Seq<u64>, width: int, w: int, lane: u32, k: int)
    requires
        0 <= k <= n,
    ensures
        super::dot(Seq::new(n as nat, |q: int| false), z, width, w, lane, k) == 0,
    decreases k,
{
    if k > 0 {
        no_crossing(n, z, width, w, lane, k - 1);
        assert(!Seq::new(n as nat, |q: int| false)[k - 1]);
    }
}

proof fn shortcut(t: Tableau, m: Seq<u64>, s: Seq<u64>, i: Seq<u64>, k: int)
    requires
        0 <= k <= m.len(),
        m.len() == s.len() == i.len(),
        t.n > 0,
        super::weight(m, k) <= 1,
    ensures
        0 <= product(t.n, m, s, i, t.sx, t.sz, k).phase < 4,
        super::weight(m, k) == 0 ==> product(t.n, m, s, i, t.sx, t.sz, k) == (Action {
            basis: Seq::new(t.n as nat, |q: int| false),
            phase: 0,
        }),
        (product(t.n, m, s, i, t.sx, t.sz, k).phase >= 2) == super::negative(m, s, k),
    decreases k,
{
    if k > 0 {
        let w = k - 1;
        shortcut(t, m, s, i, w);
        let bits = m[w];
        super::nonempty(bits, s[w]);
        super::scalar_counts(bits, s[w], i[w]);
        if bits == 0 {
            assert(0u64 & i[w] == 0) by (bit_vector);
            super::count_step(0);
            let a = product(t.n, m, s, i, t.sx, t.sz, w);
            assert(0 <= a.phase < 4);
        } else {
            one_bit(bits, s[w]);
            one_bit(bits, i[w]);
            super::count_step(bits & s[w]);
            let lane = bits.trailing_zeros();
            clear_lowest(bits, lane);
            no_crossing(t.n, t.sz, m.len() as int, w, lane, t.n);
            reveal_with_fuel(block, 2);
        }
    }
}

// Shared by the column-only and dual-layout verification callers.
spec fn fixed_input(
    t: Tableau,
    q: int,
    n: int,
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
) -> bool {
    &&& valid(t, q)
    &&& t.n == n
    &&& t.sx == x
    &&& t.sz == z
    &&& clear(column(t.sx, t.n, q))
    &&& m == column(t.dx, t.n, q)
    &&& hermitian(t, imag)
    &&& signs.len() == m.len()
}

// Compose the membership theorem with the verified production helpers.
// The caller supplies the physical slices. No real-phase premise is needed.
fn check_fixed(
    Ghost(t): Ghost<Tableau>,
    q: usize,
    n: usize,
    m: &[u64],
    signs: &[u64],
    imag: &[u64],
    x: &[u64],
    z: &[u64],
) -> (result: bool)
    requires
        fixed_input(t, q as int, n as int, m@, signs@, imag@, x@, z@),
    ensures
        support(t, m@, t.n) == target(t.n, q as int),
        super::single(m@, signs@).is_some() ==> super::single(m@, signs@) == Some(result),
        product(t.n, m@, signs@, imag@, x@, z@, m@.len() as int).phase == if result {
            2int
        } else {
            0int
        },
{
    proof {
        selection(t, q as int, m@);
        product_parity(t, m@, signs@, imag@, m@.len() as int);
        diagonal(t.n, q as int, t.n);
        assert(64 * m@.len() >= t.n);
        assert(product(t.n, m@, signs@, imag@, x@, z@, m@.len() as int).phase % 2 == 0);
    }
    let full = check_product(n, m, signs, imag, x, z);
    if let Some(short) = super::check_single(m, signs) {
        proof {
            shortcut(t, m@, signs@, imag@, m@.len() as int);
            assert(short == full);
        }
        return short;
    }
    full
}

} // verus!
