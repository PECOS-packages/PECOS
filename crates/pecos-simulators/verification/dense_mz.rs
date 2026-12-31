// Copyright 2026 The PECOS Developers
//
// Licensed under the Apache License, Version 2.0
//! Shared driver for dense initialization, Clifford gates, deterministic Z
//! readout, signed random collapse and repeat measurement. Run through
//! verify_circuit.py (just verus) to include the public circuit bodies.
#![feature(proc_macro_hygiene)]
use vstd::prelude::*;

#[path = "../src/dense_stab_variants/mz.rs"]
mod mz;
mod mz_selection;
#[path = "../src/dense_stab/pivot.rs"]
mod pivot;
mod dense_cx;
mod dense_views;
mod set_bits;
use set_bits::{bit, clear_lowest};

verus! {

// Transfer exactly one lane. Quantify over the entire allocated word,
// including any padding above the last generator.
spec fn transferred(
    s: Seq<u64>,
    next_s: Seq<u64>,
    d: Seq<u64>,
    next_d: Seq<u64>,
    w: int,
    lane: u32,
    value: bool,
) -> bool {
    &&& 0 <= w < s.len() == d.len()
    &&& lane < 64
    &&& next_s == s.update(w, next_s[w])
    &&& next_d == d.update(w, next_d[w])
    &&& replaced(s[w], next_s[w], lane, value)
    &&& replaced(d[w], next_d[w], lane, bit(s[w], lane))
}

spec fn replaced(before: u64, after: u64, lane: u32, value: bool) -> bool {
    forall|k: u32|
        k < 64 ==> #[trigger] bit(after, k) == (if k == lane {
            value
        } else {
            bit(before, k)
        })
}

proof fn transfer_bits(s: u64, d: u64, lane: u32, value: bool, a: u64, b: u64)
    requires
        lane < 64,
        a == (s & !(1u64 << lane)) | (if value {
            1u64 << lane
        } else {
            0u64
        }),
        b == (d & !(1u64 << lane)) | (s & (1u64 << lane)),
    ensures
        replaced(s, a, lane, value),
        replaced(d, b, lane, bit(s, lane)),
{
    let mask = 1u64 << lane;
    assert forall|k: u32| k < 64 implies #[trigger] bit(a, k) == (if k == lane {
        value
    } else {
        bit(s, k)
    }) by {
        assert(((a >> k) & 1 != 0) == (if k == lane {
            value
        } else {
            (s >> k) & 1 != 0
        })) by (bit_vector)
            requires
                k < 64,
                lane < 64,
                mask == 1u64 << lane,
                a == (s & !mask) | if value {
                    mask
                } else {
                    0u64
                },
        ;
    }
    copy_bits(s, d, lane, b);
}

proof fn copy_bits(s: u64, d: u64, lane: u32, b: u64)
    requires
        lane < 64,
        b == (d & !(1u64 << lane)) | (s & (1u64 << lane)),
    ensures
        replaced(d, b, lane, bit(s, lane)),
{
    let mask = 1u64 << lane;
    assert forall|k: u32| k < 64 implies #[trigger] bit(b, k) == (if k == lane {
        bit(s, lane)
    } else {
        bit(d, k)
    }) by {
        assert(((b >> k) & 1 != 0) == (if k == lane {
            (s >> lane) & 1 != 0
        } else {
            (d >> k) & 1 != 0
        })) by (bit_vector)
            requires
                k < 64,
                lane < 64,
                mask == 1u64 << lane,
                b == (d & !mask) | (s & mask),
        ;
    }
}

// Phase exponent of a row, in quarter turns, before interpreting XZ as Y.
spec fn exponent(m: bool, i: bool) -> int {
    2 * (m as int) + (i as int)
}

spec fn updated_phase(old: int, phase: (bool, bool), selected: bool, crossed: bool) -> int {
    if selected {
        (old + exponent(phase.0, phase.1) + 2 * (crossed as int)) % 4
    } else {
        old
    }
}

spec fn row_product(
    m: u64,
    i: u64,
    a: u64,
    b: u64,
    lane: u32,
    crossed: bool,
    phase: (bool, bool),
) -> bool {
    forall|k: u32|
        k < 64 ==> exponent(#[trigger] bit(a, k), bit(b, k)) == updated_phase(
            exponent(bit(m, k), bit(i, k)),
            phase,
            k == lane,
            crossed,
        )
}

spec fn multiplied(
    m: u64,
    i: u64,
    a: u64,
    b: u64,
    selected: u64,
    crossings: u64,
    phase: (bool, bool),
) -> bool {
    forall|k: u32|
        k < 64 ==> exponent(#[trigger] bit(a, k), bit(b, k)) == updated_phase(
            exponent(bit(m, k), bit(i, k)),
            phase,
            bit(selected, k),
            bit(crossings, k),
        )
}

proof fn single_product(
    m: u64,
    i: u64,
    a: u64,
    b: u64,
    lane: u32,
    crossed: bool,
    phase: (bool, bool),
)
    requires
        lane < 64,
        multiplied(
            m,
            i,
            a,
            b,
            1u64 << lane,
            if crossed {
                1u64 << lane
            } else {
                0u64
            },
            phase,
        ),
    ensures
        row_product(m, i, a, b, lane, crossed, phase),
{
    assert forall|k: u32| k < 64 implies exponent(#[trigger] bit(a, k), bit(b, k)) == updated_phase(
        exponent(bit(m, k), bit(i, k)),
        phase,
        k == lane,
        crossed,
    ) by {
        assert((((1u64 << lane) >> k) & 1 != 0) == (k == lane)) by (bit_vector)
            requires
                lane < 64,
                k < 64,
        ;
        assert((0u64 >> k) & 1 == 0) by (bit_vector)
            requires
                k < 64,
        ;
    }
}

proof fn product_bits(
    m: u64,
    i: u64,
    a: u64,
    b: u64,
    selected: u64,
    crossings: u64,
    phase: (bool, bool),
)
    requires
        a == m ^ (selected & ((if phase.0 {
            !crossings
        } else {
            crossings
        }) ^ (if phase.1 {
            i
        } else {
            0u64
        }))),
        b == (if phase.1 {
            i ^ selected
        } else {
            i
        }),
    ensures
        multiplied(m, i, a, b, selected, crossings, phase),
{
    let neg = phase.0;
    let im = phase.1;
    assert forall|k: u32| k < 64 implies exponent(#[trigger] bit(a, k), bit(b, k)) == updated_phase(
        exponent(bit(m, k), bit(i, k)),
        phase,
        bit(selected, k),
        bit(crossings, k),
    ) by {
        assert(((a >> k) & 1 != 0) == (((m >> k) & 1 != 0) != (((selected >> k) & 1 != 0) && ((neg
            != ((crossings >> k) & 1 != 0)) != (im && (i >> k) & 1 != 0))))) by (bit_vector)
            requires
                k < 64,
                a == m ^ (selected & ((if neg {
                    !crossings
                } else {
                    crossings
                }) ^ (if im {
                    i
                } else {
                    0u64
                }))),
        ;
        assert(((b >> k) & 1 != 0) == (((i >> k) & 1 != 0) != (im && (selected >> k) & 1 != 0)))
            by (bit_vector)
            requires
                k < 64,
                b == (if im {
                    i ^ selected
                } else {
                    i
                }),
        ;
    }
}

spec fn valid_sites(x: Seq<u64>, sites: Seq<usize>, width: int) -> bool {
    forall|j: int| 0 <= j < sites.len() ==> #[trigger] sites[j] * width + width <= x.len()
}

// For each word, the processed prefix includes the current site only
// once that word has been written. At completion this is membership in
// the full list, independent of the order in which sites were visited.
spec fn listed(sites: Seq<usize>, end: int, q: usize) -> bool {
    exists|k: int| 0 <= k < end && sites[k] == q
}

spec fn support_updated(
    old_plane: Seq<u64>,
    plane: Seq<u64>,
    mask: Seq<u64>,
    sites: Seq<usize>,
    j: int,
    end: int,
) -> bool {
    &&& old_plane.len() == plane.len()
    &&& forall|q: usize, w: int|
        0 <= w < mask.len() && q * mask.len() + w < plane.len() ==> #[trigger] plane[q * mask.len()
            + w] == if listed(sites, j + (w < end) as int, q) {
            old_plane[q * mask.len() + w] ^ mask[w]
        } else {
            old_plane[q * mask.len() + w]
        }
}

// DenseStab includes the pivot in both column masks. At an arbitrary
// site the stabilizer bit cancels itself, while the cleared paired bit
// receives the original support. The caller supplies the site list and
// clears the old paired support before applying the second mask.
fn check_pivot_support(
    stab: &mut [u64],
    dual: &mut [u64],
    sm: &[u64],
    dm: &[u64],
    sites: &[usize],
    q: usize,
    w: usize,
    lane: u32,
)
    requires
        old(stab)@.len() == old(dual)@.len(),
        w < sm.len() == dm.len(),
        lane < 64,
        bit(sm@[w as int], lane),
        bit(dm@[w as int], lane),
        sites@.no_duplicates(),
        valid_sites(old(stab)@, sites@, sm@.len() as int),
        q * sm.len() + w < old(stab)@.len(),
        bit(old(stab)@[q * sm.len() + w], lane) == listed(sites@, sites@.len() as int, q),
        !bit(old(dual)@[q * sm.len() + w], lane),
    ensures
        !bit(final(stab)@[q * sm.len() + w], lane),
        bit(final(dual)@[q * sm.len() + w], lane) == bit(old(stab)@[q * sm.len() + w], lane),
{
    pivot::xor_support(stab, sm, sites);
    pivot::xor_support(dual, dm, sites);
    proof {
        let i = q * sm.len() + w;
        let s = old(stab)@[i];
        let d = old(dual)@[i];
        let a = sm@[w as int];
        let b = dm@[w as int];
        if listed(sites@, sites@.len() as int, q) {
            assert(stab@[i] == s ^ a);
            assert(dual@[i] == d ^ b);
            assert(!bit(s ^ a, lane) && bit(d ^ b, lane)) by (bit_vector)
                requires
                    lane < 64,
                    bit(s, lane),
                    !bit(d, lane),
                    bit(a, lane),
                    bit(b, lane),
            ;
        } else {
            assert(stab@[i] == s);
            assert(dual@[i] == d);
        }
    }
}

proof fn support_step(
    orig: Seq<u64>,
    plane: Seq<u64>,
    mask: Seq<u64>,
    sites: Seq<usize>,
    j: int,
    w: int,
)
    requires
        0 <= j < sites.len(),
        0 <= w < mask.len(),
        sites.no_duplicates(),
        valid_sites(orig, sites, mask.len() as int),
        support_updated(orig, plane, mask, sites, j, w),
    ensures
        ({
            let i = sites[j] * mask.len() + w;
            support_updated(orig, plane.update(i, plane[i] ^ mask[w]), mask, sites, j, w + 1)
        }),
{
    let width = mask.len() as int;
    let i = sites[j] * width + w;
    let next = plane.update(i, plane[i] ^ mask[w]);
    assert forall|q: usize, k: int|
        0 <= k < width && q * width + k < plane.len() implies #[trigger] next[q * width + k]
        == if listed(sites, j + (k < w + 1) as int, q) {
        orig[q * width + k] ^ mask[k]
    } else {
        orig[q * width + k]
    } by {
        let idx = q * width + k;
        // Different sites occupy disjoint ranges of width words.
        if q < sites[j] {
            vstd::arithmetic::mul::lemma_mul_inequality(q + 1, sites[j] as int, width);
            assert((q + 1) * width == q * width + width) by (nonlinear_arith);
            assert(idx < i);
        } else if sites[j] < q {
            vstd::arithmetic::mul::lemma_mul_inequality(sites[j] + 1, q as int, width);
            assert((sites[j] + 1) * width == sites[j] * width + width) by (nonlinear_arith);
            assert(i < idx);
        }
        assert((idx == i) == (q == sites[j] && k == w));
        assert(plane[idx] == if listed(sites, j + (k < w) as int, q) {
            orig[idx] ^ mask[k]
        } else {
            orig[idx]
        });
        if k == w {
            assert(listed(sites, j + 1, q) == (listed(sites, j, q) || sites[j] == q));
            if q == sites[j] {
                assert(!listed(sites, j, q));
            }
        }
    }
}

spec fn crossing_word(x: Seq<u64>, sites: Seq<usize>, width: int, w: int, end: int) -> u64
    decreases end,
{
    if end <= 0 {
        0
    } else {
        crossing_word(x, sites, width, w, end - 1) ^ x[sites[end - 1] * width + w]
    }
}

spec fn columns_updated(
    m: Seq<u64>,
    i: Seq<u64>,
    a: Seq<u64>,
    b: Seq<u64>,
    selected: Seq<u64>,
    x: Seq<u64>,
    sites: Seq<usize>,
    phase: (bool, bool),
    end: int,
) -> bool {
    &&& m.len() == i.len() == a.len() == b.len() == selected.len()
    &&& forall|w: int|
        0 <= w < m.len() ==> (if w < end {
            multiplied(
                m[w],
                i[w],
                #[trigger] a[w],
                #[trigger] b[w],
                selected[w],
                crossing_word(x, sites, m.len() as int, w, sites.len() as int),
                phase,
            )
        } else {
            a[w] == m[w] && b[w] == i[w]
        })
}

proof fn unchanged_product(m: u64, i: u64, selected: u64, crossings: u64, phase: (bool, bool))
    requires
        selected == 0 || (crossings == 0 && phase == (false, false)),
    ensures
        multiplied(m, i, m, i, selected, crossings, phase),
{
    assert forall|k: u32| k < 64 implies exponent(#[trigger] bit(m, k), bit(i, k)) == updated_phase(
        exponent(bit(m, k), bit(i, k)),
        phase,
        bit(selected, k),
        bit(crossings, k),
    ) by {
        assert((0u64 >> k) & 1 == 0) by (bit_vector)
            requires
                k < 64,
        ;
    }
}

proof fn x_only(m: Seq<u64>, i: Seq<u64>, selected: Seq<u64>, x: Seq<u64>, sites: Seq<usize>)
    requires
        m.len() == i.len() == selected.len(),
        sites.len() == 0,
    ensures
        columns_updated(m, i, m, i, selected, x, sites, (false, false), m.len() as int),
{
    assert forall|w: int| 0 <= w < m.len() implies multiplied(
        #[trigger] m[w],
        i[w],
        m[w],
        i[w],
        selected[w],
        crossing_word(x, sites, m.len() as int, w, sites.len() as int),
        (false, false),
    ) by {
        unchanged_product(m[w], i[w], selected[w], 0, (false, false));
    }
}

spec fn weight(m: Seq<u64>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        weight(m, n - 1) + m[n - 1].count_ones() as nat
    }
}

spec fn negative(m: Seq<u64>, signs: Seq<u64>, n: int) -> bool
    decreases n,
{
    n > 0 && (negative(m, signs, n - 1) || (m[n - 1] & signs[n - 1]) != 0)
}

spec fn single(m: Seq<u64>, signs: Seq<u64>) -> Option<bool> {
    if weight(m, m.len() as int) == 1 {
        Some(negative(m, signs, m.len() as int))
    } else {
        None
    }
}

proof fn monotone(m: Seq<u64>, i: int, j: int)
    requires
        0 <= i <= j <= m.len(),
    ensures
        weight(m, i) <= weight(m, j),
    decreases j - i,
{
    if i < j {
        monotone(m, i, j - 1);
    }
}

// Show that the mathematical count fits before using the u32 count.
proof fn count_step(word: u64)
    ensures
        vstd::bits::nat_count_ones(word as nat) == word.count_ones(),
        (word != 0) == (word.count_ones() > 0),
        word.count_ones() == (word / 2).count_ones() + word % 2,
    decreases word,
{
    reveal_with_fuel(vstd::bits::nat_count_ones, 2);
    if word >= 2 {
        count_step(word / 2);
        assert((word / 2).count_ones() <= 64);
    }
}

proof fn nonempty(bits: u64, sign: u64)
    ensures
        (bits != 0) == (bits.count_ones() > 0),
        bits == 0 ==> (bits & sign) == 0,
{
    count_step(bits);
    assert(0u64 & sign == 0) by (bit_vector);
}

fn check_single(m: &[u64], signs: &[u64]) -> (result: Option<bool>)
    requires
        m@.len() == signs@.len(),
    ensures
        result == single(m@, signs@),
{
    mz::single_sign(m, signs)
}

// Apply the selected stabilizers to |0...0>. In X-before-Z order, each
// generator acts on the incoming basis label b by a sign (-1)^(z.b),
// followed by b -> b XOR x. Phase is in quarter turns, modulo four.
struct Action {
    basis: Seq<bool>,
    phase: int,
}

spec fn dot(b: Seq<bool>, z: Seq<u64>, width: int, w: int, lane: u32, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        dot(b, z, width, w, lane, n - 1) + if b[n - 1] && bit(z[(n - 1) * width + w], lane) {
            1int
        } else {
            0int
        }
    }
}

spec fn flip(b: Seq<bool>, x: Seq<u64>, width: int, w: int, lane: u32) -> Seq<bool> {
    Seq::new(b.len(), |q: int| b[q] != bit(x[q * width + w], lane))
}

spec fn act(x: Seq<u64>, z: Seq<u64>, width: int, w: int, lane: u32, a: Action) -> Action {
    Action {
        basis: flip(a.basis, x, width, w, lane),
        phase: (a.phase + 2 * dot(a.basis, z, width, w, lane, a.basis.len() as int)) % 4,
    }
}

// Each set lane acts once, in ascending order. The Rust loop uses
// mask & (mask - 1) instead of toggling the selected lane explicitly.
spec fn block(x: Seq<u64>, z: Seq<u64>, width: int, w: int, mask: u64, a: Action) -> Action
    decreases mask,
    via block_progress
{
    if mask == 0 {
        a
    } else {
        let lane = mask.trailing_zeros();
        block(x, z, width, w, mask ^ (1u64 << lane), act(x, z, width, w, lane, a))
    }
}

#[verifier::decreases_by]
proof fn block_progress(x: Seq<u64>, z: Seq<u64>, width: int, w: int, mask: u64, a: Action) {
    if mask != 0 {
        clear_lowest(mask, mask.trailing_zeros());
    }
}

// Scalar phases commute with every factor. Read one generator at a time,
// from the low lane up. A selected -1 adds two quarter turns and i adds one.
spec fn scalar(m: u64, signs: u64, imag: u64) -> int
    decreases m,
{
    if m == 0 {
        0
    } else {
        let turns = if bit(m, 0) {
            2 * (bit(signs, 0) as int) + (bit(imag, 0) as int)
        } else {
            0int
        };
        turns + scalar(m / 2, signs / 2, imag / 2)
    }
}

// Split a masked population count into the low lane and the remaining lanes.
proof fn count_lane(m: u64, plane: u64)
    ensures
        ({
            let low = bit(m, 0) && bit(plane, 0);
            (m & plane).count_ones() == ((m / 2) & (plane / 2)).count_ones() + low as int
        }),
{
    assert((m & plane) / 2 == ((m / 2) & (plane / 2))) by (bit_vector);
    assert(((m & plane) % 2 == 1) == (((m >> 0) & 1 != 0) && ((plane >> 0) & 1 != 0)))
        by (bit_vector);
    count_step(m & plane);
}

proof fn scalar_counts(m: u64, signs: u64, imag: u64)
    ensures
        scalar(m, signs, imag) == 2 * (m & signs).count_ones() + (m & imag).count_ones() as int,
    decreases m,
{
    if m == 0 {
        assert(0u64 & signs == 0 && 0u64 & imag == 0) by (bit_vector);
        count_step(0);
    } else {
        count_lane(m, signs);
        count_lane(m, imag);
        scalar_counts(m / 2, signs / 2, imag / 2);
    }
}

spec fn product(
    n: int,
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
    words: int,
) -> Action
    decreases words,
{
    if words <= 0 {
        Action { basis: Seq::new(n as nat, |q: int| false), phase: 0 }
    } else {
        let w = words - 1;
        let a = product(n, m, signs, imag, x, z, w);
        let turns = scalar(m[w], signs[w], imag[w]);
        block(
            x,
            z,
            m.len() as int,
            w,
            m[w],
            Action { basis: a.basis, phase: (a.phase + turns) % 4 },
        )
    }
}

// The implementation stores a minus parity and a count of i factors.
spec fn phase(minus: bool, num_i: int) -> int {
    ((if minus {
        2int
    } else {
        0int
    }) + num_i) % 4
}

spec fn packed(basis: Seq<bool>, minus: bool, num_i: usize) -> Action {
    Action { basis, phase: phase(minus, num_i as int) }
}

proof fn access(q: usize, n: int, width: usize, w: usize)
    requires
        q < n,
        w < width,
        n * width <= usize::MAX,
    ensures
        q * width + w < n * width,
{
    assert(q * width + w < n * width) by (nonlinear_arith)
        requires
            q < n,
            w < width,
    ;
}

proof fn read(word: u64, lane: u32)
    requires
        lane < 64,
    ensures
        (word & (1u64 << lane) != 0) == bit(word, lane),
{
    assert((word & (1u64 << lane) != 0) == ((word >> lane) & 1 != 0)) by (bit_vector)
        requires
            lane < 64,
    ;
}

spec fn shape(
    n: usize,
    m: Seq<u64>,
    signs: Seq<u64>,
    imag: Seq<u64>,
    x: Seq<u64>,
    z: Seq<u64>,
) -> bool {
    &&& signs.len() == m.len() && imag.len() == m.len()
    &&& x.len() == n * m.len() && z.len() == x.len()
    &&& 64 * m.len() <= usize::MAX
}

proof fn add_signs(m: u64, signs: u64, imag: u64, minus: bool, count: usize)
    ensures
        (m & imag).count_ones() <= 64,
        phase(minus != ((m & signs).count_ones() & 1 != 0), count + (m & imag).count_ones()) == (
        phase(minus, count as int) + scalar(m, signs, imag)) % 4,
{
    scalar_counts(m, signs, imag);
    let k = (m & signs).count_ones();
    assert((k & 1 != 0) == (k % 2 == 1)) by (bit_vector);
}

proof fn finish(minus: bool, count: usize)
    ensures
        (minus != (count & 2 != 0)) == (phase(minus, count as int) >= 2),
{
    assert((count & 2 != 0) == (count % 4 >= 2)) by (bit_vector);
}

// The caller supplies the allocated column planes and a selection whose
// product is signed Z. Only the reality of its phase on |0> is needed
// to turn the high phase bit into the exact exponent.
fn check_product(n: usize, m: &[u64], signs: &[u64], imag: &[u64], x: &[u64], z: &[u64]) -> (result:
    bool)
    requires
        m@.len() == (n + 63) / 64,
        signs@.len() == m@.len(),
        imag@.len() == m@.len(),
        x@.len() == n * m@.len(),
        z@.len() == x@.len(),
        product(n as int, m@, signs@, imag@, x@, z@, m@.len() as int).phase % 2 == 0,
    ensures
        product(n as int, m@, signs@, imag@, x@, z@, m@.len() as int).phase == if result {
            2int
        } else {
            0int
        },
{
    proof {
        if n >= 64 {
            assert(64 * m@.len() <= n * m@.len()) by (nonlinear_arith)
                requires
                    n >= 64,
            ;
            assert(x@.len() == x.len());
        }
    }
    mz::product_sign(n, m, signs, imag, x, z)
}

} // verus!
