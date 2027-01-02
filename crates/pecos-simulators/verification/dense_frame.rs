// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Pauli frame in paired generator coordinates. Only the minus planes
//! change. Both imaginary planes, both support layouts and padding survive.
use super::*;
include!(env!("PECOS_PAULI_FRAME"));
include!(env!("PECOS_FRAME_READ"));

#[path = "dense_frame_decode.rs"]
mod decode;
#[path = "dense_product.rs"]
mod product;
#[path = "dense_frame_read.rs"]
mod relabel;
#[path = "dense_frame_collapse.rs"]
mod rebase;
#[path = "../src/dense_stab/frame/read.rs"]
mod read;
use crate::mz_selection::mz_pivot::collapse::packed_steps::dual::xor as rows;
use relabel::intersections;
use rebase::{eliminated_mask, rebased, replaced_lane};

verus! {

pub(super) type Mask = (Seq<u64>, Seq<u64>);

impl Pending {
    pub(super) closed spec fn clean_frame(&self) -> bool { !self.dirty }

    pub(super) closed spec fn mask(&self) -> Mask { (self.stab@, self.destab@) }

    pub(super) proof fn size(&self, n: int)
        requires self.ready(n),
        ensures fits(self.mask(), n),
    {}

    pub(super) closed spec fn ready(&self, n: int) -> bool {
        fits(self.mask(), n) && (!self.dirty ==> clear(self.stab@) && clear(self.destab@))
    }
}

pub(super) open spec fn fits(m: Mask, n: int) -> bool {
    padded(m.0, n) && padded(m.1, n)
}

spec fn xor(a: Seq<u64>, b: Seq<u64>) -> Seq<u64> {
    Seq::new(a.len(), |i: int| a[i] ^ b[i])
}

pub(super) closed spec fn flip(g: Group, b: Seq<u64>) -> Group {
    Group { minus: xor(g.minus, b), ..g }
}

pub(super) open spec fn corrected(a: State, m: Mask) -> State {
    State { n: a.n, s: flip(a.s, m.0), d: flip(a.d, m.1) }
}

proof fn toggle_bit(a: Seq<u64>, b: Seq<u64>, i: int)
    requires 0 <= i < 64*a.len(), a.len() == b.len(),
    ensures selected(xor(a, b), i) == (selected(a, i) != selected(b, i)),
{
    crate::dense_cx::xor_bit(a[i/64], b[i/64], (i%64) as u32);
}

proof fn pad(a: Seq<u64>, b: Seq<u64>, n: int)
    requires 0 < n, padded(a, n), padded(b, n),
    ensures padded(xor(a, b), n),
{
    assert forall|i:int| n <= i < 64 * width(n) implies !#[trigger] selected(xor(a, b), i) by {
        toggle_bit(a, b, i);
    }
}

pub(super) closed spec fn adjust(f: (bool, bool), b: bool) -> (bool, bool) { (f.0 != b, f.1) }

pub(super) proof fn coherent(a: State, r: Rows, d: Rows, m: Mask)
    requires valid_dual(a, r, d), fits(m, a.n),
    ensures
        valid_dual(corrected(a, m), r, d), tableau(corrected(a, m)) == tableau(a),
        forall|i: int, u: bool| 0 <= i < a.n ==> #[trigger] phase(group(corrected(a, m), u), i)
            == adjust(phase(group(a, u), i), selected(if u { m.1 } else { m.0 }, i)),
{
    let b = corrected(a, m);
    pad(a.s.minus, m.0, a.n);
    pad(a.d.minus, m.1, a.n);
    assert forall|i: int, u: bool| 0 <= i < a.n implies #[trigger] phase(group(b, u), i)
        == adjust(phase(group(a, u), i), selected(if u { m.1 } else { m.0 }, i)) by {
        toggle_bit(group(a, u).minus, if u { m.1 } else { m.0 }, i);
    }
    assert forall|i:int, u: bool| 0 <= i < a.n implies
        #[trigger] phase(group(b, u), i).1 == overlap(row(tableau(b), i, u), a.n) by {
        assert(phase(group(a, u), i).1 == overlap(row(tableau(a), i, u), a.n));
    }
}

// Moving a correction past any primitive does not require a sweep over
// the frame. Signs enter every conjugation formula by XOR only.
pub(super) proof fn commute(a: Frame, b: Frame, m: Mask)
    requires
        valid_dual(a.a, a.r, a.d), fits(m, a.a.n), transition(a.a, b), unit(b.effect),
    ensures
        valid_dual(corrected(a.a, m), a.r, a.d),
        transition(corrected(a.a, m), Frame { a: corrected(b.a, m), ..b }),
{
    coherent(a.a, a.r, a.d, m);
    coherent(b.a, b.r, b.d, m);
    let x = corrected(a.a, m);
    let y = corrected(b.a, m);
    match b.effect {
        Effect::Unitary(g) => {
            assert forall|i: int, u: bool| 0 <= i < x.n implies #[trigger] phase(group(y, u), i)
                == signed(g, row(tableau(x), i, u), phase(group(x, u), i)) by {
                assert(phase(group(b.a, u), i) ==
                    signed(g, row(tableau(a.a), i, u), phase(group(a.a, u), i)));
            }
        },
        Effect::Cx(ps) => {
            assert forall|i: int, u: bool| 0 <= i < x.n implies #[trigger] phase(group(y, u), i)
                == phase(group(x, u), i) by {
                assert(phase(group(b.a, u), i) == phase(group(a.a, u), i));
            }
        },
        _ => {},
    }
}


pub(super) open spec fn pauli(t: GateType) -> bool {
    matches!(t, GateType::X | GateType::Y | GateType::Z)
}

spec fn op(t: GateType) -> Kind {
    match t {
        GateType::X => Kind::X,
        GateType::Y => Kind::Y,
        _ => Kind::Z,
    }
}

spec fn delta(t: GateType, x: u64, z: u64) -> u64 {
    masks(op(t), x, z, 0, 0).0
}

spec fn updated(a: Seq<u64>, x: Seq<u64>, z: Seq<u64>, q: int, t: GateType) -> Seq<u64> {
    Seq::new(a.len(), |j:int| a[j] ^ delta(t, x[q*a.len()+j], z[q*a.len()+j]))
}

proof fn updated_bit(g: Group, n: int, a: Seq<u64>, q: int, t: GateType, i: int)
    requires
        0 <= q < n, 0 <= i < 64*width(n), packed(g, n), padded(a, n), pauli(t),
    ensures
        selected(updated(a, g.x, g.z, q, t), i) == (selected(a, i) !=
            ((!(t is Z) && entry(g.z, n, q, i)) != (!(t is X) && entry(g.x, n, q, i)))),
{
    let j = i/64;
    let k = (i%64) as u32;
    let x = g.x[q*width(n)+j];
    let z = g.z[q*width(n)+j];
    mask_bit(op(t), x, z, 0, 0, k);
    crate::dense_cx::xor_bit(a[j], delta(t, x, z), k);
}

proof fn toggled(g: Group, n: int, a: Seq<u64>, b: Seq<u64>, q: int, t: GateType)
    requires
        0 <= q < n, packed(g, n), padded(a, n), pauli(t), b == updated(a, g.x, g.z, q, t),
    ensures
        padded(b, n),
        forall|i:int| 0 <= i < n ==> #[trigger] phase(flip(g, b), i) ==
            signed(gate(op(t), q, q), label(g, n, i), phase(flip(g, a), i)),
{
    assert forall|i:int| n <= i < 64*width(n) implies !#[trigger] selected(b, i) by {
        updated_bit(g, n, a, q, t, i);
        assert(!entry(g.x, n, q, i) && !entry(g.z, n, q, i));
    }
    assert forall|i:int| 0 <= i < n implies #[trigger] phase(flip(g, b), i) ==
        signed(gate(op(t), q, q), label(g, n, i), phase(flip(g, a), i)) by {
        updated_bit(g, n, a, q, t, i);
        toggle_bit(g.minus, a, i);
        toggle_bit(g.minus, b, i);
        assert(label(g, n, i)[q].x == entry(g.x, n, q, i));
    }
}

proof fn queue(a: Frame, m: Mask, b: Mask, q: int, t: GateType, f: Ket)
    requires
        valid_dual(a.a, a.r, a.d), fits(m, a.a.n), represents(corrected(a.a, m), f),
        0 <= q < a.a.n, pauli(t),
        b.0 == updated(m.0, a.a.s.x, a.a.s.z, q, t),
        b.1 == updated(m.1, a.a.d.x, a.a.d.z, q, t),
    ensures ({
        let g = gate(op(t), q, q);
        &&& fits(b, a.a.n)
        &&& result(g, corrected(a.a, m), corrected(a.a, b), a.r, a.d)
        &&& represents(corrected(a.a, b), apply(f, g))
        &&& norm(apply(f, g), a.a.n) == norm(f, a.a.n)
    }),
{
    let n = a.a.n;
    let g = gate(op(t), q, q);
    let x = corrected(a.a, m);
    let y = corrected(a.a, b);
    toggled(a.a.s, n, m.0, b.0, q, t);
    toggled(a.a.d, n, m.1, b.1, q, t);
    coherent(a.a, a.r, a.d, m);
    coherent(a.a, a.r, a.d, b);
    assert forall|i:int, u:bool| 0 <= i < n implies #[trigger] row(tableau(y), i, u)
        == act(g, row(tableau(x), i, u)) by {
        assert(row(tableau(x), i, u) =~= act(g, row(tableau(x), i, u)));
    }
    assert forall|i:int, u:bool| 0 <= i < n implies #[trigger] phase(group(y, u), i)
        == signed(g, row(tableau(x), i, u), phase(group(x, u), i)) by {
        if u {
            assert(phase(flip(a.a.d, b.1), i) == signed(g, label(a.a.d, n, i), phase(flip(a.a.d, m.1), i)));
        } else {
            assert(phase(flip(a.a.s, b.0), i) == signed(g, label(a.a.s, n, i), phase(flip(a.a.s, m.0), i)));
        }
    }
    gates::gate_step(x, Frame { a: y, effect: Effect::Unitary(g), ..a }, f);
}

proof fn clear_plane(a: Seq<u64>, b: Seq<u64>, n: int)
    requires n > 0, a.len() == b.len() == width(n), clear(b),
    ensures padded(b, n), xor(a, b) == a,
{
    assert forall|i:int| n <= i < 64*b.len() implies !#[trigger] selected(b, i) by {
        zero_at(b, i);
    }
    assert forall|j:int| 0 <= j < a.len() implies #[trigger] xor(a,b)[j] == a[j] by {
        assert(b[j] == 0);
        let x = a[j];
        assert(x ^ 0u64 == x) by (bit_vector);
    }
    assert(xor(a,b) =~= a);
}

pub(super) proof fn identity(a: State, m: Mask)
    requires sound(a), m.0.len() == m.1.len() == width(a.n), clear(m.0), clear(m.1),
    ensures corrected(a, m) == a, fits(m, a.n),
{
    clear_plane(a.s.minus, m.0, a.n);
    clear_plane(a.d.minus, m.1, a.n);
}

pub(super) open spec fn queued(a: State, m: Mask, t: GateType, q: Sites, f: Ket) -> bool {
    let w = commands::expansion(t, q, plan::pairs(q), seq![]).unwrap();
    let g = evolve(f, w, w.len() as int);
    represents(corrected(a, m), g) && norm(g, a.n) == norm(f, a.n)
}

// Both measurements, including their post-states. A random draw is
// logical. The kernel receives the other branch exactly when P flips Z.
pub(super) closed spec fn framed_read(a: State, b: State, m: Mask, h: Mask, q: int,
    r: MeasurementResult) -> bool {
    let p = decode::decode(tableau(a), m);
    &&& p == decode::decode(tableau(b), h)
    &&& read(a, b, q, MeasurementResult { outcome: r.outcome != p[q].x, ..r })
    &&& read(corrected(a,m), corrected(b,h), q, r)
}

pub(super) proof fn logical_read(a: State, b: State, m: Mask, h: Mask, q: int, r: MeasurementResult)
    requires framed_read(a,b,m,h,q,r),
    ensures read(corrected(a,m),corrected(b,h),q,r),
{}
} // verus!
