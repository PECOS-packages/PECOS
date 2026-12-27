// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Equivalence of the packed-row and column actions on the same generators.
use super::{act, block, crossings, fixed, product, State};
use crate::mz_selection::{
    check_dispatch, check_fixed, column, complete, entry, fixed_input, overlap, padded, pair,
    paired, row, selected, signatures_match, support, target, width, Label, Tableau,
};
use crate::set_bits::{bit, clear_lowest};
use crate::{count_step, dot, scalar, Action};
use vstd::prelude::*;

verus! {

// A row word stores 64 adjacent sites of one generator. The column
// model stops at n, so the unused high lanes of each row must be zero.
spec fn transpose(n: int, rows: Seq<u64>, cols: Seq<u64>) -> bool {
    let w = width(n);
    &&& rows.len() == cols.len() == n * w
    &&& forall|i: int, j: int, k: u32|
        0 <= i < n && 0 <= j < w && k < 64 ==> #[trigger] bit(rows[i * w + j], k) == (64 * j + k < n
            && entry(cols, n, 64 * j + k, i))
}

struct Views {
    n: int,
    rx: Seq<u64>,
    rz: Seq<u64>,
    cx: Seq<u64>,
    cz: Seq<u64>,
}

spec fn aligned(v: Views) -> bool {
    &&& 0 <= v.n
    &&& transpose(v.n, v.rx, v.cx)
    &&& transpose(v.n, v.rz, v.cz)
}

spec fn agrees(n: int, s: State, a: Action) -> bool {
    &&& s.phase == a.phase
    &&& s.basis.len() == width(n)
    &&& a.basis.len() == n
    &&& forall|j: int, k: u32|
        0 <= j < width(n) && k < 64 ==> #[trigger] bit(s.basis[j], k) == (64 * j + k < n
            && a.basis[64 * j + k])
}

spec fn crossing(b: Seq<bool>, z: Seq<u64>, w: int, lane: u32, q: int) -> bool {
    b[q] && bit(z[q * width(b.len() as int) + w], lane)
}

// Peel the low crossing bit and advance the start of the scalar interval.
// A partial final word contributes exactly its live sites.
proof fn word_dot(b: Seq<bool>, z: Seq<u64>, w: int, lane: u32, lo: int, hi: int, bits: u64)
    requires
        0 <= lo <= hi <= b.len(),
        hi <= lo + 64,
        forall|k: u32|
            k < 64 ==> #[trigger] bit(bits, k) == (lo + k < hi && crossing(b, z, w, lane, lo + k)),
    ensures
        ({
            let stride = width(b.len() as int);
            dot(b, z, stride, w, lane, hi) == dot(b, z, stride, w, lane, lo) + bits.count_ones()
        }),
    decreases hi - lo,
{
    count_step(bits);
    if lo == hi {
        if bits != 0 {
            let k = bits.trailing_zeros();
            assert(k < 64 && bit(bits, k));
        }
    } else {
        assert(bit(bits, 0) == (bits % 2 == 1)) by (bit_vector);
        assert forall|k: u32| k < 64 implies #[trigger] bit(bits / 2, k) == (lo + 1 + k < hi
            && crossing(b, z, w, lane, lo + 1 + k)) by {
            assert(bit(bits / 2, k) == (k < 63 && bit(bits, (k + 1) as u32))) by (bit_vector)
                requires
                    k < 64,
            ;
        }
        word_dot(b, z, w, lane, lo + 1, hi, bits / 2);
        assert(bit(bits, 0) == crossing(b, z, w, lane, lo));
    }
}

spec fn sites(n: int, words: int) -> int {
    if 64 * words < n {
        64 * words
    } else {
        n
    }
}

proof fn count_crossings(v: Views, s: State, a: Action, i: int, words: int)
    requires
        aligned(v),
        agrees(v.n, s, a),
        0 <= i < v.n,
        0 <= words <= width(v.n),
    ensures
        crossings(v.rz, i * width(v.n), s.basis, words) == dot(
            a.basis,
            v.cz,
            width(v.n),
            i / 64,
            (i % 64) as u32,
            sites(v.n, words),
        ),
    decreases words,
{
    if words > 0 {
        let j = words - 1;
        count_crossings(v, s, a, i, j);
        let z = v.rz[i * width(v.n) + j];
        let b = s.basis[j];
        let bits = z & b;
        let lane = (i % 64) as u32;
        let end = sites(v.n, words);
        assert forall|k: u32| k < 64 implies #[trigger] bit(bits, k) == (64 * j + k < end
            && crossing(a.basis, v.cz, i / 64, lane, 64 * j + k)) by {
            assert(bit(bits, k) == (bit(z, k) && bit(b, k))) by (bit_vector)
                requires
                    bits == z & b,
                    k < 64,
            ;
            assert(bit(z, k) == (64 * j + k < v.n && entry(v.cz, v.n, 64 * j + k, i)));
            assert(bit(b, k) == (64 * j + k < v.n && a.basis[64 * j + k]));
        }
        word_dot(a.basis, v.cz, i / 64, lane, 64 * j, end, bits);
    }
}

proof fn same_action(v: Views, s: State, a: Action, i: int)
    requires
        aligned(v),
        agrees(v.n, s, a),
        0 <= i < v.n,
    ensures
        agrees(
            v.n,
            act(v.rx, v.rz, i * width(v.n), s),
            crate::act(v.cx, v.cz, width(v.n), i / 64, (i % 64) as u32, a),
        ),
{
    let w = width(v.n);
    count_crossings(v, s, a, i, w);
    let packed_x = act(v.rx, v.rz, i * w, s).basis;
    let scalar_x = crate::act(v.cx, v.cz, w, i / 64, (i % 64) as u32, a).basis;
    assert forall|j: int, k: u32| 0 <= j < w && k < 64 implies #[trigger] bit(packed_x[j], k) == (64
        * j + k < v.n && scalar_x[64 * j + k]) by {
        let x = v.rx[i * w + j];
        let b = s.basis[j];
        assert(packed_x[j] == b ^ x);
        assert(bit(b ^ x, k) == (bit(b, k) != bit(x, k))) by (bit_vector)
            requires
                k < 64,
        ;
        assert(bit(x, k) == (64 * j + k < v.n && entry(v.cx, v.n, 64 * j + k, i)));
        assert(bit(b, k) == (64 * j + k < v.n && a.basis[64 * j + k]));
        let q = 64 * j + k;
        if q < v.n {
            assert(scalar_x[q] == (a.basis[q] != entry(v.cx, v.n, q, i)));
        }
    }
}

// Only live generator indices can be selected, including after removing
// any prefix of the set bits in the current word.
spec fn live(n: int, w: int, mask: u64) -> bool {
    forall|k: u32| k < 64 && #[trigger] bit(mask, k) ==> 64 * w + k < n
}

proof fn same_block(v: Views, s: State, a: Action, w: int, mask: u64)
    requires
        aligned(v),
        agrees(v.n, s, a),
        0 <= w < width(v.n),
        live(v.n, w, mask),
    ensures
        agrees(
            v.n,
            block(v.rx, v.rz, w, mask, s),
            crate::block(v.cx, v.cz, width(v.n), w, mask, a),
        ),
    decreases mask,
{
    if mask != 0 {
        let lane = mask.trailing_zeros();
        clear_lowest(mask, lane);
        let i = 64 * w + lane;
        same_action(v, s, a, i);
        let next = mask ^ (1u64 << lane);
        same_block(
            v,
            act(v.rx, v.rz, i * width(v.n), s),
            crate::act(v.cx, v.cz, width(v.n), w, lane, a),
            w,
            next,
        );
    }
}

// Every prefix has the same phase modulo four and the same basis bits.
// Neither commutation nor a real final phase is needed for this step.
proof fn same_product(v: Views, m: Seq<u64>, signs: Seq<u64>, imag: Seq<u64>, words: int)
    requires
        aligned(v),
        padded(m, v.n),
        m.len() == signs.len() == imag.len(),
        0 <= words <= m.len(),
    ensures
        agrees(
            v.n,
            product(m, signs, imag, v.rx, v.rz, words),
            crate::product(v.n, m, signs, imag, v.cx, v.cz, words),
        ),
    decreases words,
{
    if words > 0 {
        let w = words - 1;
        same_product(v, m, signs, imag, w);
        let s = product(m, signs, imag, v.rx, v.rz, w);
        let a = crate::product(v.n, m, signs, imag, v.cx, v.cz, w);
        let turns = scalar(m[w], signs[w], imag[w]);
        assert forall|k: u32| k < 64 && #[trigger] bit(m[w], k) implies 64 * w + k < v.n by {
            assert(selected(m, 64 * w + k));
        }
        same_block(
            v,
            State { basis: s.basis, phase: (s.phase + turns) % 4 },
            Action { basis: a.basis, phase: (a.phase + turns) % 4 },
            w,
            m[w],
        );
    } else {
        let s = product(m, signs, imag, v.rx, v.rz, 0);
        let a = crate::product(v.n, m, signs, imag, v.cx, v.cz, 0);
        assert forall|j: int, k: u32| 0 <= j < width(v.n) && k < 64 implies #[trigger] bit(
            s.basis[j],
            k,
        ) == (64 * j + k < v.n && a.basis[64 * j + k]) by {
            assert(s.basis[j] == 0);
            assert((0u64 >> k) & 1 == 0) by (bit_vector);
        }
    }
}

// Verification-only caller. Tie the production row kernel to the same
// signed-Z conclusion as the column kernel and shared singleton shortcut.
fn check_layouts(
    Ghost(t): Ghost<Tableau>,
    q: usize,
    n: usize,
    m: &[u64],
    signs: &[u64],
    imag: &[u64],
    cx: &[u64],
    cz: &[u64],
    rx: &[u64],
    rz: &[u64],
    scratch: &mut [u64],
) -> (result: bool)
    requires
        fixed_input(t, q as int, n as int, m@, signs@, imag@, cx@, cz@),
        transpose(t.n, rx@, cx@),
        transpose(t.n, rz@, cz@),
        old(scratch)@ == Seq::new(m@.len(), |j: int| 0u64),
    ensures
        support(t, m@, t.n) == target(t.n, q as int),
        crate::single(m@, signs@).is_some() ==> crate::single(m@, signs@) == Some(result),
        crate::product(t.n, m@, signs@, imag@, cx@, cz@, m@.len() as int).phase == if result {
            2int
        } else {
            0int
        },
        product(m@, signs@, imag@, rx@, rz@, m@.len() as int).phase == if result {
            2int
        } else {
            0int
        },
{
    let col = check_fixed(Ghost(t), q, n, m, signs, imag, cx, cz);
    proof {
        let v = Views { n: t.n, rx: rx@, rz: rz@, cx: cx@, cz: cz@ };
        same_product(v, m@, signs@, imag@, m@.len() as int);
        let len = m@.len() as int;
        // The allocated row plane bounds both the phase counter and the
        // end of every selected row. No extra size premise is needed.
        assert(rx@.len() == rx.len());
        if n >= 64 {
            assert(64 * len <= n * len) by (nonlinear_arith)
                requires
                    n >= 64,
                    len >= 0,
            ;
        }
        assert forall|w: int, k: u32| 0 <= w < len && k < 64 && #[trigger] bit(m@[w], k) implies (64
            * w + k) * len + len <= rx@.len() by {
            let i = 64 * w + k;
            assert(selected(m@, i));
            assert(i * len + len <= n * len) by (nonlinear_arith)
                requires
                    i < n,
                    len >= 0,
            ;
        }
    }
    let row = fixed::product_sign(m, signs, imag, rx, rz, scratch);
    assert(row == col);
    row
}

// Keep this caller free of preconditions so that restricting fixed_input
// to singleton measurements breaks verification. The stabilizers YI and
// ±YZ multiply to ±IZ. Their paired destabilizers XX and IX both have X
// on site 1, so measuring it selects both rows.
fn check_two_factor_measurement(negative: bool) {
    let cx = [3u64, 0];
    let cz = [3u64, 2];
    let rx = [1u64, 1];
    let rz = [1u64, 3];
    let dx = [1u64, 3];
    let signs = [2 * (negative as u64)];
    let imag = [3u64];
    let mut scratch = [0u64];
    let ghost t = Tableau { n: 2, sx: cx@, sz: cz@, dx: dx@, dz: seq![0u64, 0u64] };
    proof {
        assert(forall|k: u32|
            k < 64 ==> {
                &&& !bit(0u64, k)
                &&& bit(1u64, k) == (k == 0)
                &&& bit(2u64, k) == (k == 1)
                &&& bit(3u64, k) == (k < 2)
            }) by (bit_vector);
        reveal_with_fuel(pair, 3);
        reveal_with_fuel(overlap, 3);
        assert(paired(t));

        // Matching all four commutation bits forces the two labels to agree.
        assert forall|a: Label, b: Label|
            a.len() == 2 && b.len() == 2 && #[trigger] signatures_match(t, a, b) implies a == b by {
            assert(pair(a, row(t, 0, true), 2) == pair(b, row(t, 0, true), 2));
            assert(pair(a, row(t, 1, true), 2) == pair(b, row(t, 1, true), 2));
            assert(pair(a, row(t, 0, false), 2) == pair(b, row(t, 0, false), 2));
            assert(pair(a, row(t, 1, false), 2) == pair(b, row(t, 1, false), 2));
            assert(a =~= b);
        }
        assert(complete(t));
        assert(column(t.dx, 2, 0) =~= seq![1u64]);
        assert(column(t.sx, 2, 0) =~= seq![3u64]);
        assert(column(t.sx, 2, 0)[0] != 0);
        assert(column(t.dx, 2, 1) =~= seq![3u64]);
        assert(column(t.sx, 2, 1) =~= seq![0u64]);
        assert(scratch@ =~= Seq::new(1, |j: int| 0u64));
    }
    // Site 0 has a singleton destabilizer mask but an anticommuting
    // stabilizer. Only site 1 can enter either product kernel.
    let random = check_dispatch(Ghost(t), 0, 1, &cx, &dx);
    assert(random.is_none());
    let mask = check_dispatch(Ghost(t), 1, 1, &cx, &dx).unwrap();
    proof {
        count_step(3);
        count_step(1);
        count_step(0);
        reveal_with_fuel(crate::weight, 2);
        assert(crate::weight(mask@, 1) == 2);
        assert(crate::single(mask@, signs@).is_none());
    }
    let outcome = check_layouts(
        Ghost(t),
        1,
        2,
        mask,
        &signs,
        &imag,
        &cx,
        &cz,
        &rx,
        &rz,
        &mut scratch,
    );
    proof {
        // The two factors of i cancel the crossing on site 0.
        reveal_with_fuel(product, 2);
        reveal_with_fuel(scalar, 3);
        reveal_with_fuel(block, 3);
        reveal_with_fuel(crossings, 2);
        assert(3u64.trailing_zeros() == 0 && 2u64.trailing_zeros() == 1);
        assert((3u64 ^ (1u64 << 0)) == 2 && (2u64 ^ (1u64 << 1)) == 0) by (bit_vector);
        assert((0u64 ^ 1) == 1 && (1u64 & 0) == 0 && (3u64 & 1) == 1) by (bit_vector);
        assert(scalar(3, signs@[0], 3) == 2 + 2 * (negative as int));
        assert(outcome == negative);
    }
}

} // verus!
