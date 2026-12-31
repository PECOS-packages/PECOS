// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Refinement of packed Pauli, phase and controlled-Z updates.
use super::*;

#[path = "../src/dense_stab/phase.rs"]
mod phase_kernel;
use phase_kernel::Kind;

#[path = "dense_circuit.rs"]
mod circuit;

verus! {

spec fn gate(op: Kind, q: int, t: int) -> Gate {
    match op {
        Kind::X => Gate::Pauli(q, true, false),
        Kind::Y => Gate::Pauli(q, true, true),
        Kind::Z => Gate::Pauli(q, false, true),
        Kind::S => Gate::S(q, false),
        Kind::Sdg => Gate::S(q, true),
        Kind::Cz => Gate::Cz(q, t),
    }
}

spec fn operands(op: Kind, q: int, t: int, n: int) -> bool {
    0 <= q < n && 0 <= t < n && ((q != t) == (op is Cz))
}

spec fn masks(op: Kind, x: u64, z: u64, y: u64, f: u64) -> (u64, u64) {
    match op {
        Kind::X => (z, 0),
        Kind::Y => (x ^ z, 0),
        Kind::Z => (x, 0),
        Kind::S => (x & f, x),
        Kind::Sdg => (x & !f, x),
        Kind::Cz => (x & y, 0),
    }
}

proof fn mask_bit(op: Kind, x: u64, z: u64, y: u64, f: u64, k: u32)
    requires k < 64,
    ensures
        bit(masks(op, x, z, y, f).0, k) == match op {
            Kind::X => bit(z, k), Kind::Y => bit(x, k) != bit(z, k), Kind::Z => bit(x, k),
            Kind::S => bit(x, k) && bit(f, k), Kind::Sdg => bit(x, k) && !bit(f, k),
            Kind::Cz => bit(x, k) && bit(y, k),
        },
        bit(masks(op, x, z, y, f).1, k) == ((op is S || op is Sdg) && bit(x, k)),
{
    crate::dense_cx::xor_bit(x, z, k);
    assert(!bit(0, k) && bit(x & f, k) == (bit(x, k) && bit(f, k)) &&
        bit(x & !f, k) == (bit(x, k) && !bit(f, k)) &&
        bit(x & y, k) == (bit(x, k) && bit(y, k))) by (bit_vector) requires k < 64;
}

spec fn phase_prefix(a: Group, m: Seq<u64>, f: Seq<u64>, g: Gate, n: int, j: int) -> bool {
    &&& m.len() == f.len() == width(n)
    &&& forall|i: int| 0 <= i < 64 * width(n) ==>
        (#[trigger] selected(m, i), selected(f, i)) ==
        if i < 64 * j { signed(g, label(a, n, i), phase(a, i)) } else { phase(a, i) }
}

proof fn sign_step(a: Group, m: Seq<u64>, f: Seq<u64>, b: Seq<u64>, d: Seq<u64>,
    n: int, j: int, q: int, t: int, op: Kind)
    requires
        packed(a, n), q * width(n) + width(n) <= a.x.len(), t * width(n) + width(n) <= a.x.len(),
        operands(op, q, t, n), 0 <= j < width(n), phase_prefix(a, m, f, gate(op, q, t), n, j),
        ({
            let l = masks(op, a.x[q * width(n) + j], a.z[q * width(n) + j], a.x[t * width(n) + j], f[j]);
            b == m.update(j, m[j] ^ l.0) && d == f.update(j, f[j] ^ l.1)
        }),
    ensures phase_prefix(a, b, d, gate(op, q, t), n, j + 1),
{
    let w = width(n);
    let g = gate(op, q, t);
    assert forall|i: int| 0 <= i < 64 * w implies
        (#[trigger] selected(b, i), selected(d, i)) ==
        if i < 64 * (j + 1) { signed(g, label(a, n, i), phase(a, i)) } else { phase(a, i) } by {
        if i / 64 == j {
            let x = a.x[q * w + j];
            let z = a.z[q * w + j];
            let y = a.x[t * w + j];
            let k = (i % 64) as u32;
            let l = masks(op, x, z, y, f[j]);
            mask_bit(op, x, z, y, f[j], k);
            crate::dense_cx::xor_bit(m[j], l.0, k);
            crate::dense_cx::xor_bit(f[j], l.1, k);
            assert(phase(a, i) == (selected(m, i), selected(f, i)));
            assert(label(a, n, i)[q] == (Site { x: bit(x, k), z: bit(z, k) }));
            assert(label(a, n, i)[t].x == bit(y, k));
            assert(selected(b, i) == (selected(m, i) != bit(l.0, k)));
            assert(selected(d, i) == (selected(f, i) != bit(l.1, k)));
            assert((selected(b, i), selected(d, i)) == signed(g, label(a, n, i), phase(a, i)));
        } else {
            assert(selected(b, i) == selected(m, i));
            assert(selected(d, i) == selected(f, i));
        }
    }
}

// A shear adds one X column to one Z column. S uses the same site,
// CZ uses two opposite shears, both reading the unchanged X plane.
spec fn columns(x: Seq<u64>, z: Seq<u64>, b: Seq<u64>, n: int, c: int, t: int, end: int) -> bool {
    &&& b.len() == z.len() == x.len() == n * width(n)
    &&& forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * width(n) ==>
        #[trigger] entry(b, n, q, i) == (entry(z, n, q, i) != (i < end && q == t && entry(x, n, c, i)))
}

spec fn row_prefix(x: Seq<u64>, z: Seq<u64>, b: Seq<u64>, n: int, c: int, t: int, end: int) -> bool {
    &&& b.len() == z.len() == x.len() == n * width(n)
    &&& forall|i: int, q: int| 0 <= i < n && 0 <= q < 64 * width(n) ==>
        #[trigger] entry(b, n, i, q) == (entry(z, n, i, q) != (i < end && (q == t && entry(x, n, i, c) || q == c && entry(x, n, i, t))))
}

proof fn column_step(x: Seq<u64>, z: Seq<u64>, a: Seq<u64>, b: Seq<u64>, n: int, c: int, t: int, j: int)
    requires
        0 <= c < n, 0 <= t < n, 0 <= j < width(n), columns(x, z, a, n, c, t, 64 * j),
        b == a.update(t * width(n) + j, a[t * width(n) + j] ^ x[c * width(n) + j]),
    ensures columns(x, z, b, n, c, t, 64 * (j + 1)),
{
    let w = width(n);
    offset(t, j, n, w, t);
    assert forall|q: int, i: int| 0 <= q < n && 0 <= i < 64 * w implies
        #[trigger] entry(b, n, q, i) == (entry(z, n, q, i) != (i < 64 * (j + 1) && q == t && entry(x, n, c, i))) by {
        offset(q, i / 64, n, w, t);
        if q == t && i / 64 == j {
            crate::dense_cx::xor_bit(a[t * w + j], x[c * w + j], (i % 64) as u32);
        }
        assert(entry(a, n, q, i) == (entry(z, n, q, i) != (i < 64 * j && q == t && entry(x, n, c, i))));
    }
}

proof fn move_bit(x: u64, u: u32, v: u32, k: u32)
    requires u < 64, v < 64, k < 64,
    ensures bit(((x >> u) & 1) << v, k) == (v == k && bit(x, u)),
{
    assert(bit(((x >> u) & 1) << v, k) == (v == k && bit(x, u))) by (bit_vector)
        requires u < 64, v < 64, k < 64;
}

spec fn moved(x: Seq<u64>, a: Seq<u64>, b: Seq<u64>, n: int, c: int, t: int, g: int) -> bool {
    let pos = g * width(n) + t / 64;
    let src = x[g * width(n) + c / 64];
    b == a.update(pos, a[pos] ^ (((src >> (c % 64) as u32) & 1) << (t % 64) as u32))
}

proof fn one_bit(x: Seq<u64>, a: Seq<u64>, b: Seq<u64>, n: int, c: int, t: int, g: int)
    requires
        0 <= c < n, 0 <= t < n, 0 <= g < n, x.len() == a.len() == n * width(n),
        moved(x, a, b, n, c, t, g),
    ensures b.len() == a.len(), forall|i: int, q: int| 0 <= i < n && 0 <= q < 64 * width(n) ==>
        #[trigger] entry(b, n, i, q) == (entry(a, n, i, q) != (i == g && q == t && entry(x, n, i, c))),
{
    let w = width(n);
    offset(g, t / 64, n, w, g);
    assert forall|i: int, q: int| 0 <= i < n && 0 <= q < 64 * w implies
        #[trigger] entry(b, n, i, q) == (entry(a, n, i, q) != (i == g && q == t && entry(x, n, i, c))) by {
        offset(i, q / 64, n, w, g);
        if i == g && q / 64 == t / 64 {
            let src = x[g * w + c / 64];
            let u = (c % 64) as u32;
            let v = (t % 64) as u32;
            let k = (q % 64) as u32;
            move_bit(src, u, v, k);
            crate::dense_cx::xor_bit(a[g * w + t / 64], ((src >> u) & 1) << v, k);
        }
    }
}

// A CZ updates both sites before moving to the next row. The second
// write reads the intermediate word even when both sites share it.
proof fn row_step(x: Seq<u64>, z: Seq<u64>, a: Seq<u64>, mid: Seq<u64>, b: Seq<u64>,
    n: int, c: int, t: int, g: int)
    requires
        0 <= c < n, 0 <= t < n, 0 <= g < n, row_prefix(x, z, a, n, c, t, g),
        moved(x, a, mid, n, c, t, g),
        if c != t { moved(x, mid, b, n, t, c, g) } else { b == mid },
    ensures row_prefix(x, z, b, n, c, t, g + 1),
{
    one_bit(x, a, mid, n, c, t, g);
    if c != t { one_bit(x, mid, b, n, t, c, g); }
    assert forall|i: int, q: int| 0 <= i < n && 0 <= q < 64 * width(n) implies
        #[trigger] entry(b, n, i, q) == (entry(z, n, i, q) != (i <= g &&
            (q == t && entry(x, n, i, c) || q == c && entry(x, n, i, t)))) by {
        assert(entry(mid, n, i, q) == (entry(a, n, i, q) != (i == g && q == t && entry(x, n, i, c))));
    }
}

proof fn finish(x: Seq<u64>, z: Seq<u64>, mid: Seq<u64>, b: Seq<u64>, rx: Seq<u64>, rz: Seq<u64>, rb: Seq<u64>,
    n: int, c: int, t: int)
    requires
        0 <= c < n, 0 <= t < n, clean(x, n), clean(z, n),
        transposed(n, rx, x), transposed(n, rz, z),
        columns(x, z, mid, n, c, t, 64 * width(n)),
        if c != t { columns(x, mid, b, n, t, c, 64 * width(n)) } else { mid == b },
        row_prefix(rx, rz, rb, n, c, t, n),
    ensures transposed(n, rb, b), clean(b, n),
{
    let w = width(n);
    assert forall|i: int, j: int, k: u32| 0 <= i < n && 0 <= j < w && k < 64 implies
        #[trigger] bit(rb[i * w + j], k) == (64 * j + k < n &&
            bit(b[(64 * j + k) * w + i / 64], (i % 64) as u32)) by {
        let q = 64 * j + k;
        assert(entry(rb, n, i, q) == (entry(rz, n, i, q) != (q == t && entry(rx, n, i, c) || q == c && entry(rx, n, i, t))));
        assert(64 * (c / 64) + c % 64 == c);
        assert(entry(rx, n, i, c) == entry(x, n, c, i));
        assert(64 * (t / 64) + t % 64 == t);
        assert(entry(rx, n, i, t) == entry(x, n, t, i));
        if q < n {
            assert(entry(mid, n, q, i) == (entry(z, n, q, i) != (q == t && entry(x, n, c, i))));
            assert(entry(b, n, q, i) == (entry(z, n, q, i) != (q == t && entry(x, n, c, i) || q == c && entry(x, n, t, i))));
        }
    }
}

proof fn combine(a: Group, b: Group, r: Rows, n: int, op: Kind, q: int, t: int, mid: Seq<u64>)
    requires
        packed(a, n), operands(op, q, t, n), a.x == b.x,
        phase_prefix(a, b.minus, b.imag, gate(op, q, t), n, width(n)),
        clean(b.z, n), transposed(n, r.x, b.x), transposed(n, r.z, b.z),
        match op {
            Kind::Cz => columns(a.x, a.z, mid, n, q, t, 64 * width(n)) &&
                columns(a.x, mid, b.z, n, t, q, 64 * width(n)),
            Kind::S | Kind::Sdg => columns(a.x, a.z, b.z, n, q, q, 64 * width(n)),
            _ => b.z == a.z,
        },
    ensures applied(gate(op, q, t), a, b, r, n),
{
    let g = gate(op, q, t);
    assert forall|i: int| 0 <= i < n implies #[trigger] label(b, n, i) == act(g, label(a, n, i)) by {
        assert forall|j: int| 0 <= j < n implies #[trigger] label(b, n, i)[j] == act(g, label(a, n, i))[j] by {
            if op is Cz {
                assert(entry(mid, n, j, i) == (entry(a.z, n, j, i) != (j == t && entry(a.x, n, q, i))));
            }
        }
        assert(label(b, n, i) =~= act(g, label(a, n, i)));
    }
    assert forall|i: int| 0 <= i < 64 * width(n) implies
        #[trigger] phase(b, i) == signed(g, label(a, n, i), phase(a, i)) &&
        (i >= n ==> phase(b, i) == (false, false)) by {
        assert((selected(b.minus, i), selected(b.imag, i)) == signed(g, label(a, n, i), phase(a, i)));
        if i >= n {
            assert(label(a, n, i)[q] == (Site { x: false, z: false }));
            assert(label(a, n, i)[t] == (Site { x: false, z: false }));
            assert(phase(a, i) == (false, false));
        }
    }
    assert forall|i: int| n <= i < 64 * width(n) implies !#[trigger] selected(b.minus, i) by {
        assert(phase(b, i) == (false, false));
    }
    assert forall|i: int| n <= i < 64 * width(n) implies !#[trigger] selected(b.imag, i) by {
        assert(phase(b, i) == (false, false));
    }
}

proof fn bit_mask(x: u64, k: u32, j: u32)
    requires k < 64, j < 64,
    ensures
        x & (1u64 << k) == (((x >> k) & 1) << k),
        (((x >> k) & 1) << j) == if x & (1u64 << k) != 0 { 1u64 << j } else { 0u64 },
{
    assert(x & (1u64 << k) == (((x >> k) & 1) << k)) by (bit_vector) requires k < 64;
    assert((((x >> k) & 1) << j) == if x & (1u64 << k) != 0 { 1u64 << j } else { 0u64 })
        by (bit_vector) requires k < 64, j < 64;
}

proof fn no_change(z: Seq<u64>, pos: int)
    requires 0 <= pos < z.len(),
    ensures z.update(pos, z[pos] ^ 0u64) == z,
{
    let a = z[pos];
    assert(a ^ 0u64 == a) by (bit_vector);
    assert(z.update(pos, a) =~= z);
}
} // verus!
