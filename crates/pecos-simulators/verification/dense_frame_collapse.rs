// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Carry the commutation bits through every row operation of random collapse.
use super::*;

verus! {

pub(super) open spec fn rebased(m: Mask, b: Mask, sx: Seq<u64>, dx: Seq<u64>, p: int, flip: bool) -> bool {
    &&& b.0.len() == b.1.len() == m.0.len()
    &&& forall|i:int| 0 <= i < 64*m.0.len() ==> #[trigger] selected(b.0, i) ==
        if i == p { flip } else { selected(m.0, i) != (selected(m.0, p) && selected(sx, i)) }
    &&& forall|i:int| 0 <= i < 64*m.0.len() ==> #[trigger] selected(b.1, i) ==
        if i == p { selected(m.0, p) } else { selected(m.1, i) != (selected(m.0, p) && selected(dx, i)) }
}

pub(super) proof fn replaced_lane(a: Seq<u64>, b: Seq<u64>, p: int, value: bool)
    requires 0 <= p < 64*a.len(), ({
        let bit = 1u64 << (p%64) as u32;
        let word = a[p/64];
        b == a.update(p/64, if value { word | bit } else { word & !bit })
    }),
    ensures forall|i:int| 0 <= i < 64*a.len() ==> #[trigger] selected(b, i)
        == if i == p { value } else { selected(a, i) },
{
    let w = a[p/64];
    let j = (p%64) as u32;
    assert forall|i:int| 0 <= i < 64*a.len() implies #[trigger] selected(b, i)
        == if i == p { value } else { selected(a, i) } by {
        if p/64 == i/64 {
            let k = (i%64) as u32;
            assert((i == p) == (j == k));
            assert(bit(if value { w | (1u64 << j) } else { w & !(1u64 << j) }, k)
                == if j == k { value } else { bit(w, k) }) by (bit_vector)
                requires k < 64, j < 64;
        }
    }
}

pub(super) proof fn eliminated_mask(a: Seq<u64>, b: Seq<u64>, c: Seq<u64>, pivot: bool)
    requires a.len() == c.len(), if pivot { xor_prefix(a, b, c, c.len() as int) } else { b == a },
    ensures forall|i:int| 0 <= i < 64*a.len() ==> #[trigger] selected(b, i)
        == (selected(a, i) != (pivot && selected(c, i))),
{
    if pivot {
        assert(b =~= xor(a, c));
        assert forall|i:int| 0 <= i < 64*a.len() implies #[trigger] selected(b, i)
            == (selected(a, i) != selected(c, i)) by {
            toggle_bit(a, c, i);
        }
    }
}


spec fn changed(a: State, m: Mask, b: Mask, q: int, p: int, flip: bool) -> bool {
    rebased(m, b, column(a.s.x, a.n, q), column(a.d.x, a.n, q), p, flip)
}

spec fn family(m: Mask, u: bool) -> Seq<u64> { if u { m.1 } else { m.0 } }

proof fn coordinate(a: State, m: Mask, b: Mask, q: int, p: int, flip: bool, i: int, u: bool)
    requires
        sound(a), fits(m, a.n), 0 <= q < a.n, 0 <= p < a.n,
        changed(a,m,b,q,p,flip), 0 <= i < a.n,
    ensures selected(family(b, u), i) == if i == p {
        if u { selected(m.0,p) } else { flip }
    } else {
        selected(family(m,u),i) != (selected(m.0,p) && row(tableau(a),i,u)[q].x)
    },
{
    column_bit(group(a,u).x, a.n, q, i);
    assert(row(tableau(a),i,u)[q].x == entry(group(a,u).x, a.n, q, i));
}

proof fn padding(a: State, m: Mask, b: Mask, q: int, p: int, flip: bool)
    requires sound(a), fits(m, a.n), 0 <= q < a.n, 0 <= p < a.n, changed(a,m,b,q,p,flip),
    ensures fits(b, a.n),
{
    packed_column(a.s.x, a.n, q);
    packed_column(a.d.x, a.n, q);
    assert forall|i:int| a.n <= i < 64 * width(a.n) implies !#[trigger] selected(b.0, i) by {
        assert(!selected(column(a.s.x, a.n, q), i));
    }
    assert forall|i:int| a.n <= i < 64 * width(a.n) implies !#[trigger] selected(b.1, i) by {
        assert(!selected(column(a.d.x, a.n, q), i));
    }
}

// The new coordinates describe exactly the old tensor product, even
// though the pivot and its partner now represent different generators.
proof fn same_pauli(a: State, b: State, m: Mask, h: Mask, q: int, p: int, v: bool)
    requires
        sound(a), sound(b), fits(m,a.n), fits(h,b.n), 0 <= q < a.n, 0 <= p < a.n,
        collapsed(a,b,q,p,v), changed(a,m,h,q,p,relabel::offset(a,m,q)),
    ensures decode::decode(tableau(a),m) == decode::decode(tableau(b),h),
{
    let t = tableau(a);
    let n = a.n;
    let r = row(t,p,false);
    let f = decode::decode(t,m);
    decode::reconstruct(t,m);
    decode::reconstruct(tableau(b),h);
    relabel::label_bit(a,m,q);
    assert forall|i:int,u:bool| 0 <= i < n implies #[trigger] pair(f,row(tableau(b),i,u),n)
        == selected(family(h,u),i) by {
        coordinate(a,m,h,q,p,relabel::offset(a,m,q),i,u);
        assert(row(tableau(b),i,u) == next_row(t,q,p,i,u));
        assert(pair(f,r,n) == selected(m.0,p));
        if i == p {
            crate::mz_selection::pair_z(n,q,f,n);
            symmetric(f,target(n,q),n);
        } else {
            let old_row = row(t,i,u);
            assert(pair(f,old_row,n) == selected(family(m,u),i));
            right_linear(f,old_row,r,n);
        }
    }
    assert(decode::encodes(tableau(b),h,f));
}

// Separate arithmetic modulo four from tableau projection and padding.
proof fn multiply_sign(a: Phase, r: Phase, b: Phase, x: bool, cross: bool, da: bool, dr: bool)
    requires exponent(b.0,b.1) == updated_phase(exponent(a.0,a.1),r,x,cross),
    ensures exponent(b.0 != (da != (x && dr)), b.1)
        == updated_phase(exponent(a.0 != da,a.1), (r.0 != dr,r.1), x,cross),
{
    if x {
        assert((exponent(a.0 != da,a.1)-exponent(a.0,a.1))%4 == 2*(da as int));
        assert((exponent(r.0 != dr,r.1)-exponent(r.0,r.1))%4 == 2*(dr as int));
    }
}

proof fn sign_change(a: State, b: State, m: Mask, h: Mask, q: int, p: int, v: bool, i: int, u: bool)
    requires
        sound(a), sound(b), fits(m,a.n), fits(h,b.n), 0 <= q < a.n, 0 <= p < a.n, 0 <= i < a.n,
        collapsed(a,b,q,p,v), changed(a,m,h,q,p,relabel::offset(a,m,q)),
    ensures ({
        let r = phase(group(corrected(b,h),u), i);
        exponent(r.0,r.1) == next_phase(corrected(a,m), q,p,v != relabel::offset(a,m,q),i,u)
    }),
{
    let flip = relabel::offset(a,m,q);
    coordinate(a,m,h,q,p,flip,i,u);
    let r = phase(group(b,u),i);
    assert(exponent(r.0,r.1) == next_phase(a,q,p,v,i,u));
    toggle_bit(group(b,u).minus, family(h,u), i);
    toggle_bit(group(a,u).minus, family(m,u), i);
    toggle_bit(a.s.minus,m.0,p);
    assert(tableau(corrected(a,m)) == tableau(a));
    if i != p {
        let g = row(tableau(a),i,u);
        multiply_sign(phase(group(a,u),i), phase(a.s,p), r, g[q].x,
            crosses(row(tableau(a),p,false),g,a.n), selected(family(m,u),i), selected(m.0,p));
    }
}

pub(super) proof fn random(a: State, b: State, m: Mask, h: Mask, q: int, p: int, v: bool)
    requires
        sound(a), sound(b), fits(m,a.n), 0 <= q < a.n, !clear(column(a.s.x,a.n,q)),
        chosen(a.n,q,a.s.x,a.s.z,p), collapsed(a,b,q,p,v),
        rebased(m,h,column(a.s.x,a.n,q),column(a.d.x,a.n,q),p,relabel::offset(a,m,q)),
    ensures
        fits(h,b.n), decode::decode(tableau(a),m) == decode::decode(tableau(b),h),
        read(corrected(a,m), corrected(b,h), q,
            MeasurementResult { outcome: v != relabel::offset(a,m,q), is_deterministic: false }),
{
    let f = relabel::offset(a,m,q);
    let x = corrected(a,m);
    let y = corrected(b,h);
    padding(a,m,h,q,p,f);
    same_pauli(a,b,m,h,q,p,v);
    pad(b.s.minus, h.0, b.n);
    pad(b.d.minus, h.1, b.n);
    assert forall|i:int,u:bool| 0 <= i < a.n implies {
        let r = #[trigger] phase(group(y,u),i);
        exponent(r.0,r.1) == next_phase(x,q,p,v != f,i,u)
    } by {
        sign_change(a,b,m,h,q,p,v,i,u);
    }
    assert(collapsed(x,y,q,p,v != f));
}
} // verus!
