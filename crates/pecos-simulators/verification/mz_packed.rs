// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Refinement of the packed column operations to the signed collapse rule.
use super::*;
use crate::{columns_updated, crossing_word, listed, support_updated, transferred};

#[path = "../src/dense_stab_variants/collapse.rs"]
mod production;
#[path = "mz_dual.rs"]
mod dual;

verus! {

fn snapshot(x: &[u64]) -> (s: Ghost<Seq<u64>>)
    ensures s@ == x@,
{
    Ghost(x@)
}

spec fn planes_of(x: Seq<u64>, z: Seq<u64>, minus: Seq<u64>, imag: Seq<u64>) -> Group {
    Group { x, z, minus, imag }
}

spec fn label(g: Group, n: int, i: int) -> Label {
    Seq::new(n as nat, |q: int| Site {
        x: entry(g.x, n, q, i),
        z: entry(g.z, n, q, i),
    })
}

spec fn turns(g: Group, i: int) -> int {
    exponent(phase(g, i).0, phase(g, i).1)
}

// copy_support returns the ordered positions of the old pivot. Relate
// membership and the packed crossing XOR to their per-site definitions.
proof fn member(s: Seq<u64>, n: int, p: int, q: usize, end: int)
    requires
        0 <= p < n <= usize::MAX,
        s.len() == n * width(n),
        0 <= end <= n,
    ensures ({
        let xs = positions(s, n, p, end);
        listed(xs, xs.len() as int, q) == (q < end && entry(s, n, q as int, p))
    }),
    decreases end,
{
    if end > 0 {
        member(s, n, p, q, end - 1);
        let xs = positions(s, n, p, end - 1);
        if entry(s, n, end - 1, p) {
            let ys = xs.push((end - 1) as usize);
            assert(listed(ys, ys.len() as int, q) == (listed(xs, xs.len() as int, q) || q == end - 1)) by {
                if listed(ys, ys.len() as int, q) {
                    let k = choose|k: int| 0 <= k < ys.len() && ys[k] == q;
                    if k < xs.len() { assert(xs[k] == q); }
                }
                if listed(xs, xs.len() as int, q) {
                    let k = choose|k: int| 0 <= k < xs.len() && xs[k] == q;
                    assert(ys[k] == q);
                }
                if q == end - 1 { assert(ys[xs.len() as int] == q); }
            }
        }
    }
}

proof fn crossing(s: Group, g: Group, n: int, p: int, i: int, end: int)
    requires
        packed(s, n), packed(g, n),
        0 <= p < n <= usize::MAX,
        0 <= i < n,
        0 <= end <= n,
    ensures ({
        let zs = positions(s.z, n, p, end);
        bit(crossing_word(g.x, zs, width(n), i / 64, zs.len() as int), (i % 64) as u32)
            == crosses(label(s, n, p), label(g, n, i), end)
    }),
    decreases end,
{
    let lane = (i % 64) as u32;
    if end == 0 {
        empty_mask();
    } else {
        crossing(s, g, n, p, i, end - 1);
        let q = end - 1;
        let zs = positions(s.z, n, p, q);
        assert(label(s, n, p)[q].z == entry(s.z, n, q, p));
        assert(label(g, n, i)[q].x == entry(g.x, n, q, i));
        if entry(s.z, n, q, p) {
            let next = zs.push(q as usize);
            let w = width(n);
            let a = crossing_word(g.x, zs, w, i / 64, zs.len() as int);
            let b = g.x[q * w + i / 64];
            crossing_prefix(g.x, zs, next, w, i / 64, zs.len() as int);
            assert(crossing_word(g.x, next, w, i / 64, next.len() as int) == (a ^ b));
            assert((((a ^ b) >> lane) & 1 != 0) == (((a >> lane) & 1 != 0) != ((b >> lane) & 1 != 0)))
                by (bit_vector);
        }
    }
}

proof fn crossing_prefix(x: Seq<u64>, a: Seq<usize>, b: Seq<usize>, w: int, j: int, end: int)
    requires
        0 <= end <= a.len() <= b.len(),
        forall|k: int| 0 <= k < end ==> #[trigger] a[k] == b[k],
    ensures
        crossing_word(x, a, w, j, end) == crossing_word(x, b, w, j, end),
    decreases end,
{
    if end > 0 {
        crossing_prefix(x, a, b, w, j, end - 1);
        assert(a[end - 1] == b[end - 1]);
    }
}

spec fn masked(g: Group, h: Group, n: int, q: int, p: int, m: Seq<u64>,
    xs: Seq<usize>, zs: Seq<usize>, f: (bool, bool)) -> bool {
    &&& m.len() == width(n)
    &&& forall|i: int| 0 <= i < 64 * width(n) ==>
        #[trigger] selected(m, i) == (i != p && entry(g.x, n, q, i))
    &&& if clear(m) {
        h == g
    } else {
        &&& support_updated(g.x, h.x, m, xs, xs.len() as int, 0)
        &&& support_updated(g.z, h.z, m, zs, zs.len() as int, 0)
        &&& columns_updated(g.minus, g.imag, h.minus, h.imag, m, g.x, zs, f, width(n))
    }
}

spec fn eliminated(g: Group, h: Group, s: Group, n: int, q: int, p: int) -> bool {
    &&& packed(h, n)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] label(h, n, i) == if i == p {
        label(g, n, i)
    } else {
        eliminate(label(g, n, i), label(s, n, p), q)
    }
    &&& forall|i: int| 0 <= i < n ==> #[trigger] turns(h, i) ==
        updated_phase(turns(g, i), phase(s, p), i != p && entry(g.x, n, q, i),
            crosses(label(s, n, p), label(g, n, i), n))
}

proof fn support_bit(x: Seq<u64>, y: Seq<u64>, s: Seq<u64>, m: Seq<u64>,
    n: int, p: int, q: int, i: int)
    requires
        0 <= p < n <= usize::MAX,
        0 <= q < n,
        0 <= i < 64 * width(n),
        m.len() == width(n),
        x.len() == s.len() == n * width(n),
        ({
            let sites = positions(s, n, p, n);
            if clear(m) { y == x } else { support_updated(x, y, m, sites, sites.len() as int, 0) }
        }),
    ensures
        entry(y, n, q, i) == (entry(x, n, q, i) != (selected(m, i) && entry(s, n, q, p))),
{
    if clear(m) {
        zero_at(m, i);
    } else {
        let w = width(n);
        let j = q * w + i / 64;
        assert(0 <= j < n * w) by (nonlinear_arith)
            requires 0 <= q < n, 0 <= i / 64 < w, j == q * w + i / 64;
        member(s, n, p, q as usize, n);
        let a = x[j];
        let b = m[i / 64];
        let k = (i % 64) as u32;
        assert(y[j] == if entry(s, n, q, p) { a ^ b } else { a });
        assert((((a ^ b) >> k) & 1 != 0) == (((a >> k) & 1 != 0) != ((b >> k) & 1 != 0)))
            by (bit_vector);
    }
}

proof fn product_phase(g: Group, h: Group, s: Group, n: int, q: int, p: int, m: Seq<u64>, i: int)
    requires
        packed(g, n), packed(s, n),
        0 <= q < n <= usize::MAX, 0 <= p < n,
        0 <= i < 64 * width(n),
        masked(g, h, n, q, p, m, positions(s.x, n, p, n), positions(s.z, n, p, n), phase(s, p)),
    ensures
        turns(h, i) == updated_phase(turns(g, i), phase(s, p), i != p && entry(g.x, n, q, i),
            crosses(label(s, n, p), label(g, n, i), n)),
{
    assert(selected(m, i) == (i != p && entry(g.x, n, q, i)));
    if clear(m) {
        zero_at(m, i);
    } else {
        let j = i / 64;
        let zs = positions(s.z, n, p, n);
        let c = crossing_word(g.x, zs, width(n), j, zs.len() as int);
        assert(crate::multiplied(g.minus[j], g.imag[j], h.minus[j], h.imag[j], m[j], c, phase(s, p)));
        if i < n {
            crossing(s, g, n, p, i, n);
        } else {
            assert(!entry(g.x, n, q, i));
        }
    }
}

proof fn products(g: Group, h: Group, s: Group, n: int, q: int, p: int, m: Seq<u64>)
    requires
        packed(g, n), packed(s, n),
        0 <= q < n <= usize::MAX, 0 <= p < n,
        masked(g, h, n, q, p, m, positions(s.x, n, p, n), positions(s.z, n, p, n), phase(s, p)),
    ensures
        eliminated(g, h, s, n, q, p),
{
    assert forall|i: int| 0 <= i < n implies #[trigger] label(h, n, i) == if i == p {
        label(g, n, i)
    } else {
        eliminate(label(g, n, i), label(s, n, p), q)
    } by {
        let dest = label(g, n, i);
        let r = label(s, n, p);
        let expected = if i == p { dest } else { eliminate(dest, r, q) };
        assert(dest[q].x == entry(g.x, n, q, i));
        assert(selected(m, i) == (i != p && dest[q].x));
        assert forall|j: int| 0 <= j < n implies #[trigger] label(h, n, i)[j] == expected[j] by {
            support_bit(g.x, h.x, s.x, m, n, p, j, i);
            support_bit(g.z, h.z, s.z, m, n, p, j, i);
            assert(dest[j].x == entry(g.x, n, j, i));
            assert(r[j].x == entry(s.x, n, j, p));
        }
        assert(label(h, n, i) =~= expected);
    }
    assert forall|i: int| 0 <= i < n implies #[trigger] turns(h, i) ==
        updated_phase(turns(g, i), phase(s, p), i != p && entry(g.x, n, q, i),
            crosses(label(s, n, p), label(g, n, i), n)) by {
        product_phase(g, h, s, n, q, p, m, i);
    }
    assert forall|j: int, i: int| 0 <= j < n && n <= i < 64 * width(n) implies
        !#[trigger] entry(h.x, n, j, i) by {
        support_bit(g.x, h.x, s.x, m, n, p, j, i);
        assert(!selected(m, i));
    }
    assert forall|j: int, i: int| 0 <= j < n && n <= i < 64 * width(n) implies
        !#[trigger] entry(h.z, n, j, i) by {
        support_bit(g.z, h.z, s.z, m, n, p, j, i);
        assert(!selected(m, i));
    }
    assert forall|i: int|
        #![trigger selected(h.minus, i)]
        #![trigger selected(h.imag, i)]
        n <= i < 64 * width(n) implies !selected(h.minus, i) && !selected(h.imag, i) by {
        product_phase(g, h, s, n, q, p, m, i);
        assert(turns(g, i) == 0);
    }
}

// One packed write changes only the selected row at the requested site.
pub(super) open spec fn written(x: Seq<u64>, y: Seq<u64>, n: int, p: int, q: int, value: bool) -> bool {
    &&& x.len() == y.len()
    &&& forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) ==>
        #[trigger] entry(y, n, j, i) == if i == p && j == q { value } else { entry(x, n, j, i) }
}

proof fn write_bit(x: Seq<u64>, n: int, p: int, q: int, value: bool, word: u64)
    requires
        0 <= p < n, 0 <= q < n,
        x.len() == n * width(n),
        ({
            let a = x[q * width(n) + p / 64];
            let mask = 1u64 << (p % 64) as u32;
            word == if value { a | mask } else { a & !mask }
        }),
    ensures
        written(x, x.update(q * width(n) + p / 64, word), n, p, q, value),
{
    let w = width(n);
    let idx = q * w + p / 64;
    let a = x[idx];
    let lane = (p % 64) as u32;
    let mask = 1u64 << lane;
    let y = x.update(idx, word);
    assert(0 <= idx < n * w) by (nonlinear_arith)
        requires 0 <= q < n, 0 <= p / 64 < w, idx == q * w + p / 64;
    assert forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * w implies
        #[trigger] entry(y, n, j, i) == if i == p && j == q { value } else { entry(x, n, j, i) } by {
        let k = j * w + i / 64;
        assert(0 <= k < n * w) by (nonlinear_arith)
            requires 0 <= j < n, 0 <= i / 64 < w, k == j * w + i / 64;
        if j < q {
            vstd::arithmetic::mul::lemma_mul_inequality(j + 1, q, w);
            assert((j + 1) * w == j * w + w) by (nonlinear_arith);
        } else if q < j {
            vstd::arithmetic::mul::lemma_mul_inequality(q + 1, j, w);
            assert((q + 1) * w == q * w + w) by (nonlinear_arith);
        }
        if k == idx {
            assert(j == q && i / 64 == p / 64);
            let b = (i % 64) as u32;
            assert((lane == b) == (p == i));
            assert(bit(word, b) == (if lane == b { value } else { bit(a, b) })) by (bit_vector)
                requires b < 64, lane < 64, mask == 1u64 << lane,
                    word == (if value { a | mask } else { a & !mask });
        }
    }
}

spec fn clearing(x: Seq<u64>, y: Seq<u64>, sites: Seq<usize>, n: int, p: int, k: int) -> bool {
    &&& x.len() == y.len()
    &&& forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) ==>
        #[trigger] entry(y, n, j, i) == (entry(x, n, j, i) && !(i == p && listed(sites, k, j as usize)))
}

proof fn clear_step(x: Seq<u64>, y: Seq<u64>, z: Seq<u64>, sites: Seq<usize>, n: int, p: int, k: int)
    requires
        0 <= k < sites.len(), n <= usize::MAX,
        clearing(x, y, sites, n, p, k),
        written(y, z, n, p, sites[k] as int, false),
    ensures
        clearing(x, z, sites, n, p, k + 1),
{
    assert forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) implies
        #[trigger] entry(z, n, j, i) == (entry(x, n, j, i) && !(i == p && listed(sites, k + 1, j as usize))) by {
        assert(listed(sites, k + 1, j as usize) == (listed(sites, k, j as usize) || sites[k] == j));
    }
}

// q = n denotes the empty X support. The Z plane has one site.
pub(super) open spec fn installed(x: Seq<u64>, y: Seq<u64>, n: int, p: int, q: int) -> bool {
    &&& x.len() == y.len()
    &&& forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) ==>
        #[trigger] entry(y, n, j, i) == (if i == p { j == q } else { entry(x, n, j, i) })
}

proof fn finish_clear(x: Seq<u64>, y: Seq<u64>, sites: Seq<usize>, n: int, p: int)
    requires
        n <= usize::MAX,
        clearing(x, y, sites, n, p, sites.len() as int),
        forall|j: int| 0 <= j < n ==>
            #[trigger] entry(x, n, j, p) == listed(sites, sites.len() as int, j as usize),
    ensures
        installed(x, y, n, p, n),
{
    assert forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) implies
        #[trigger] entry(y, n, j, i) == (if i == p { false } else { entry(x, n, j, i) }) by {
        if i == p { assert(entry(x, n, j, p) == listed(sites, sites.len() as int, j as usize)); }
    }
}

spec fn duplicate(a: State, d: Group, p: int) -> bool {
    &&& d.x.len() == d.z.len() == a.n * width(a.n)
    &&& d.minus == a.d.minus && d.imag == a.d.imag
    &&& copied(a.s.x, a.d.x, d.x, a.n, p, a.n)
    &&& copied(a.s.z, a.d.z, d.z, a.n, p, a.n)
}

proof fn copy_valid(a: State, d: Group, p: int)
    requires sound(a), 0 <= p < a.n, duplicate(a, d, p),
    ensures
        packed(d, a.n),
        forall|i: int| 0 <= i < a.n ==>
            #[trigger] label(d, a.n, i) == row(tableau(a), i, i != p),
{
    let n = a.n;
    assert forall|i: int| 0 <= i < n implies
        #[trigger] label(d, n, i) == row(tableau(a), i, i != p) by {
        assert(label(d, n, i) =~= row(tableau(a), i, i != p));
    }
}

proof fn pivot_sites(x: Seq<u64>, y: Seq<u64>, n: int, p: int, sites: Seq<usize>)
    requires
        0 <= p < n <= usize::MAX,
        x.len() == n * width(n),
        sites == positions(x, n, p, n),
        forall|j: int| 0 <= j < n ==> #[trigger] entry(y, n, j, p) == entry(x, n, j, p),
    ensures
        forall|j: int| 0 <= j < n ==> #[trigger] entry(y, n, j, p) == listed(sites, sites.len() as int, j as usize),
{
    assert forall|j: int| 0 <= j < n implies
        #[trigger] entry(y, n, j, p) == listed(sites, sites.len() as int, j as usize) by {
        member(x, n, p, j as usize, n);
    }
}

spec fn replaced_phases(h: State, b: State, p: int, outcome: bool) -> bool {
    &&& transferred(h.s.minus, b.s.minus, h.d.minus, b.d.minus, p / 64, (p % 64) as u32, outcome)
    &&& transferred(h.s.imag, b.s.imag, h.d.imag, b.d.imag, p / 64, (p % 64) as u32, false)
}

proof fn transfer_lane(x: Seq<u64>, y: Seq<u64>, u: Seq<u64>, v: Seq<u64>, p: int, i: int, value: bool)
    requires
        transferred(x, y, u, v, p / 64, (p % 64) as u32, value),
        0 <= i < 64 * x.len(), 0 <= p < 64 * x.len(),
    ensures
        selected(y, i) == (if i == p { value } else { selected(x, i) }),
        selected(v, i) == (if i == p { selected(x, p) } else { selected(u, i) }),
{
    if i / 64 == p / 64 {
        assert((i % 64 == p % 64) == (i == p));
        assert(((i % 64) as u32) < 64);
    }
}

proof fn transferred_phase(h: State, b: State, p: int, i: int, outcome: bool)
    requires
        packed(h.s, h.n), packed(h.d, h.n),
        0 <= p < h.n, 0 <= i < 64 * width(h.n),
        replaced_phases(h, b, p, outcome),
    ensures
        phase(b.s, i) == (if i == p { (outcome, false) } else { phase(h.s, i) }),
        phase(b.d, i) == (if i == p { phase(h.s, p) } else { phase(h.d, i) }),
{
    transfer_lane(h.s.minus, b.s.minus, h.d.minus, b.d.minus, p, i, outcome);
    transfer_lane(h.s.imag, b.s.imag, h.d.imag, b.d.imag, p, i, false);
}

spec fn finished(h: State, b: State, q: int, p: int, outcome: bool) -> bool {
    &&& b.n == h.n
    &&& installed(h.s.x, b.s.x, h.n, p, h.n)
    &&& installed(h.s.z, b.s.z, h.n, p, q)
    &&& b.d.x == h.d.x && b.d.z == h.d.z
    &&& replaced_phases(h, b, p, outcome)
}

proof fn padding(h: State, b: State, q: int, p: int, outcome: bool)
    requires
        packed(h.s, h.n), packed(h.d, h.n),
        0 <= p < h.n,
        finished(h, b, q, p, outcome),
    ensures
        packed(b.s, b.n), packed(b.d, b.n),
{
    assert forall|i: int|
        #![trigger selected(b.s.minus, i)]
        #![trigger selected(b.s.imag, i)]
        #![trigger selected(b.d.minus, i)]
        #![trigger selected(b.d.imag, i)]
        h.n <= i < 64 * width(h.n) implies !selected(b.s.minus, i) && !selected(b.s.imag, i) &&
        !selected(b.d.minus, i) && !selected(b.d.imag, i) by {
        transferred_phase(h, b, p, i, outcome);
    }
}

proof fn refine(a: State, d: Group, h: State, b: State, q: int, p: int, outcome: bool)
    requires
        sound(a), pivot(tableau(a), q, p),
        h.n == a.n,
        duplicate(a, d, p),
        eliminated(a.s, h.s, a.s, a.n, q, p),
        eliminated(d, h.d, a.s, a.n, q, p),
        finished(h, b, q, p, outcome),
    ensures
        collapsed(a, b, q, p, outcome),
{
    let n = a.n;
    copy_valid(a, d, p);
    padding(h, b, q, p, outcome);
    assert forall|i: int, dual: bool| 0 <= i < n implies
        #[trigger] row(tableau(b), i, dual) == next_row(tableau(a), q, p, i, dual) by {
        let g = if dual { d } else { a.s };
        let r = group(h, dual);
        assert(label(a.s, n, p) == row(tableau(a), p, false));
        assert(label(g, n, i) == row(tableau(a), i, dual && i != p));
        assert(label(r, n, i) == if i == p { label(g, n, i) } else {
            eliminate(label(g, n, i), label(a.s, n, p), q)
        });
        if !dual && i == p {
            assert(row(tableau(b), i, dual) =~= target(n, q));
        } else {
            assert(row(tableau(b), i, dual) =~= label(r, n, i));
        }
    }
    assert forall|i: int, dual: bool| 0 <= i < n implies
        exponent(#[trigger] phase(group(b, dual), i).0, phase(group(b, dual), i).1)
        == next_phase(a, q, p, outcome, i, dual) by {
        transferred_phase(h, b, p, i, outcome);
        if i == p {
            assert(turns(h.s, p) == turns(a.s, p));
        } else {
            let g = if dual { d } else { a.s };
            let r = group(h, dual);
            assert(label(a.s, n, p) == row(tableau(a), p, false));
            assert(label(g, n, i) == row(tableau(a), i, dual));
            assert(entry(g.x, n, q, i) == label(g, n, i)[q].x);
            assert(turns(r, i) == updated_phase(turns(g, i), phase(a.s, p), entry(g.x, n, q, i),
                crosses(label(a.s, n, p), label(g, n, i), n)));
        }
    }
}

fn snapshot_group(x: &[u64], z: &[u64], m: &[u64], i: &[u64]) -> (s: Ghost<Group>)
    ensures s@ == planes_of(x@, z@, m@, i@),
{
    Ghost(planes_of(x@, z@, m@, i@))
}

spec fn state(n: int, s: Group, d: Group) -> State {
    State { n, s, d }
}

spec fn result(a: State, b: State, q: int, p: int, outcome: bool) -> bool {
    &&& chosen(a.n, q, a.s.x, a.s.z, p)
    &&& collapsed(a, b, q, p, outcome)
    &&& sound(b)
    &&& valid(tableau(b), q)
    &&& hermitian(tableau(b), b.s.imag)
    &&& repeatable(b, q, p, outcome)
}

proof fn after_product(s: Group, h: Group, n: int, q: int, p: int,
    xs: Seq<usize>, zs: Seq<usize>)
    requires
        packed(s, n), 0 <= p < n <= usize::MAX,
        eliminated(s, h, s, n, q, p),
        xs == positions(s.x, n, p, n),
        zs == positions(s.z, n, p, n),
    ensures
        forall|j: int| 0 <= j < n ==> #[trigger] entry(h.x, n, j, p) == listed(xs, xs.len() as int, j as usize),
        forall|j: int| 0 <= j < n ==> #[trigger] entry(h.z, n, j, p) == listed(zs, zs.len() as int, j as usize),
{
    assert(label(h, n, p) == label(s, n, p));
    assert forall|j: int| 0 <= j < n implies
        #[trigger] entry(h.x, n, j, p) == entry(s.x, n, j, p) by {
        assert(label(h, n, p)[j] == label(s, n, p)[j]);
    }
    assert forall|j: int| 0 <= j < n implies
        #[trigger] entry(h.z, n, j, p) == entry(s.z, n, j, p) by {
        assert(label(h, n, p)[j] == label(s, n, p)[j]);
    }
    pivot_sites(s.x, h.x, n, p, xs);
    pivot_sites(s.z, h.z, n, p, zs);
}

proof fn install_z(x: Seq<u64>, y: Seq<u64>, z: Seq<u64>, n: int, q: int, p: int)
    requires
        0 <= q < n, 0 <= p < n,
        installed(x, y, n, p, n),
        written(y, z, n, p, q, true),
    ensures
        installed(x, z, n, p, q),
{
    assert forall|j: int, i: int| 0 <= j < n && 0 <= i < 64 * width(n) implies
        #[trigger] entry(z, n, j, i) == (if i == p { j == q } else { entry(x, n, j, i) }) by {
        assert(entry(y, n, j, i) == (i != p && entry(x, n, j, i)));
    }
}

// A one-hot mask forces the production singleton path, including when
// the unique bit lies outside the first word or at the last live lane.
proof fn one_hot(k: u32)
    requires k < 64,
    ensures (1u64 << k).count_ones() == 1,
    decreases k,
{
    crate::count_step(1u64 << k);
    if k > 0 {
        assert((1u64 << k) / 2 == 1u64 << (k - 1) as u32 && (1u64 << k) % 2 == 0)
            by (bit_vector) requires 0 < k < 64;
        one_hot((k - 1) as u32);
    } else {
        assert((1u64 << 0u32) == 1u64) by (bit_vector);
        crate::count_step(0);
    }
}

proof fn singleton(m: Seq<u64>, signs: Seq<u64>, p: int, words: int)
    requires
        0 <= words <= m.len() == signs.len(),
        0 <= p < 64 * m.len(),
        forall|i: int| 0 <= i < 64 * m.len() ==> #[trigger] selected(m, i) == (i == p),
    ensures
        crate::weight(m, words) == (p < 64 * words) as int,
        crate::negative(m, signs, words) == (p < 64 * words && selected(signs, p)),
    decreases words,
{
    if words > 0 {
        let w = words - 1;
        singleton(m, signs, p, w);
        let lane = (p % 64) as u32;
        let expected = if p / 64 == w { 1u64 << lane } else { 0u64 };
        let bits = m[w];
        if bits != expected {
            assert(bits ^ expected != 0) by (bit_vector) requires bits != expected;
            let k = (bits ^ expected).trailing_zeros();
            assert(k < 64 && ((bits ^ expected) >> k) & 1 == 1);
            let i = 64 * w + k;
            assert(i / 64 == w && i % 64 == k);
            assert(selected(m, i) == (i == p));
            assert(bit(expected, k) == (i == p)) by {
                if p / 64 == w {
                    assert(bit(1u64 << lane, k) == (k == lane)) by (bit_vector)
                        requires k < 64, lane < 64;
                } else { empty_mask(); }
            }
            assert(bit(bits, k) != bit(expected, k)) by (bit_vector)
                requires k < 64, ((bits ^ expected) >> k) & 1 == 1;
        }
        crate::nonempty(bits, signs[w]);
        if p / 64 == w {
            one_hot(lane);
            read(signs[w], lane);
            let s = signs[w];
            assert(bits & s == s & bits) by (bit_vector);
        }
    }
}

pub(super) proof fn repeat_sign(b: State, q: int, p: int, outcome: bool)
    requires
        sound(b), repeatable(b, q, p, outcome),
        0 <= p < b.n, 0 <= q < b.n,
    ensures
        crate::single(column(b.d.x, b.n, q), b.s.minus) == Some(outcome),
{
    packed_column(b.d.x, b.n, q);
    let m = column(b.d.x, b.n, q);
    assert forall|i: int| 0 <= i < 64 * m.len() implies #[trigger] selected(m, i) == (i == p) by {}
    singleton(m, b.s.minus, p, m.len() as int);
}

// Check the contract at a caller. Reuse both deterministic sign paths
// on the output tableau, independently of the random branch's result.
fn check_collapse_and_repeat(
    n: usize, w: usize, q: usize, outcome: bool,
    sx: &mut [u64], sz: &mut [u64], sm: &mut [u64], si: &mut [u64],
    dx: &mut [u64], dz: &mut [u64], dm: &mut [u64], di: &mut [u64],
    xs: &mut Vec<usize>, zs: &mut Vec<usize>, mask: &mut [u64],
) -> (repeat: bool)
    requires
        q < n, w == (n + 63) / 64, old(mask)@.len() == w,
        sound(state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
            planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@))),
        !clear(column(old(sx)@, n as int, q as int)),
    ensures
        repeat == outcome,
        sound(state(n as int, planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
            planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@))),
        clear(column(final(sx)@, n as int, q as int)),
        final(mask)@.len() == w,
        ({
            let a = state(n as int, planes_of(old(sx)@, old(sz)@, old(sm)@, old(si)@),
                planes_of(old(dx)@, old(dz)@, old(dm)@, old(di)@));
            let b = state(n as int, planes_of(final(sx)@, final(sz)@, final(sm)@, final(si)@),
                planes_of(final(dx)@, final(dz)@, final(dm)@, final(di)@));
            exists|p: int| chosen(a.n, q as int, a.s.x, a.s.z, p) &&
                #[trigger] collapsed(a, b, q as int, p, outcome)
        }),
{
    let p = production::apply(n, w, q, outcome, sx, sz, sm, si, dx, dz, dm, di, xs, zs, mask);
    let ghost b = state(n as int, planes_of(sx@, sz@, sm@, si@), planes_of(dx@, dz@, dm@, di@));
    proof {
        repeat_sign(b, q as int, p as int, outcome);
        layout(n, w, q, dx.len());
    }
    let base = q * w;
    let m = &dx[base..base + w];
    check_fixed(Ghost(tableau(b)), q, n, m, sm, si, sx, sz)
}

// A concrete caller with no tableau preconditions. The +X stabilizer
// and +Z destabilizer of |+> admit both branches of a random Z readout.
fn check_plus(outcome: bool) -> (repeat: bool)
    ensures repeat == outcome,
{
    let mut sx = [1u64];
    let mut sz = [0u64];
    let mut dx = [0u64];
    let mut dz = [1u64];
    let mut sm = [0u64];
    let mut si = [0u64];
    let mut dm = [0u64];
    let mut di = [0u64];
    let mut xs = Vec::new();
    let mut zs = Vec::new();
    let mut mask = [0u64];
    proof {
        let s = planes_of(sx@, sz@, sm@, si@);
        let d = planes_of(dx@, dz@, dm@, di@);
        let a = state(1, s, d);
        let t = tableau(a);
        empty_mask();
        assert forall|k: u32| k < 64 implies #[trigger] bit(1u64, k) == (k == 0) by {
            assert(((1u64 >> k) & 1 != 0) == (k == 0)) by (bit_vector) requires k < 64;
        }
        assert(packed(s, 1) && packed(d, 1));
        assert(row(t, 0, false)[0] == (Site { x: true, z: false }));
        assert(row(t, 0, true)[0] == (Site { x: false, z: true }));
        reveal_with_fuel(pair, 2);
        reveal_with_fuel(overlap, 2);
        assert(canonical(t));
        assert forall|x: Label, y: Label| x.len() == 1 && y.len() == 1 &&
            #[trigger] signatures_match(t, x, y) implies x == y by {
            assert(pair(x, row(t, 0, false), 1) == pair(y, row(t, 0, false), 1));
            assert(pair(x, row(t, 0, true), 1) == pair(y, row(t, 0, true), 1));
            assert(x =~= y);
        }
        assert(sound(a));
        assert(column(s.x, 1, 0)[0] == 1);
    }
    // The same one-qubit input also admits a dual row view.
    dual::check_one(sx, sz, dx, dz, outcome);
    check_collapse_and_repeat(1, 1, 0, outcome,
        &mut sx, &mut sz, &mut sm, &mut si, &mut dx, &mut dz, &mut dm, &mut di,
        &mut xs, &mut zs, &mut mask)
}

} // verus!
