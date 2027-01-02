// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Decode any pair of masks to a unique Pauli modulo scalar phase.
//! This conversion is mathematical only. DenseStab never needs to form it.
use super::*;
use crate::mz_selection::{coefficients, linear, plus};

verus! {

pub(super) open spec fn swap(t: Tableau) -> Tableau {
    Tableau { n: t.n, sx: t.dx, sz: t.dz, dx: t.sx, dz: t.sz }
}

// A sign on a stabilizer selects its paired destabilizer and vice versa.
pub(super) open spec fn decode(t: Tableau, m: Mask) -> Label {
    plus(support(t, m.1, t.n), support(swap(t), m.0, t.n))
}

pub(super) open spec fn encodes(t: Tableau, m: Mask, p: Label) -> bool {
    &&& p.len() == t.n
    &&& forall|i:int, u:bool| 0 <= i < t.n ==> #[trigger] pair(p, row(t, i, u), t.n)
        == selected(if u { m.1 } else { m.0 }, i)
}

pub(super) proof fn reconstruct(t: Tableau, m: Mask)
    requires 0 < t.n, canonical(t), complete(t), fits(m, t.n),
    ensures
        encodes(t, m, decode(t, m)),
        forall|p: Label| #[trigger] encodes(t, m, p) ==> p == decode(t, m),
{
    let v = swap(t);
    let n = t.n;
    assert forall|i:int, j:int, u:bool| 0 <= i < n && 0 <= j < n implies
        #[trigger] pair(row(v, i, false), row(v, j, u), n) == (i == j && u) by {
        assert(row(v, j, u) == row(t, j, !u));
        assert(pair(row(t, i, true), row(t, j, !u), n) == (i == j && u));
    }
    assert(paired(t) && paired(v));
    coefficients(t, m.1, n, 0, false);
    let a = support(t, m.1, n);
    let b = support(v, m.0, n);
    let p = decode(t, m);
    assert forall|i:int, u:bool| 0 <= i < n implies #[trigger] pair(p, row(t, i, u), n)
        == selected(if u { m.1 } else { m.0 }, i) by {
        coefficients(t, m.1, n, i, u);
        coefficients(v, m.0, n, i, !u);
        assert(row(v, i, !u) == row(t, i, u));
        linear(a, b, row(t, i, u), n);
    }
    assert forall|q: Label| #[trigger] encodes(t, m, q) implies q == p by {
        assert(signatures_match(t, q, p));
    }
}

spec fn physical(f: Ket, p: Label, k: int) -> Ket
    decreases k,
{
    if k <= 0 { f } else {
        let q = k-1;
        apply(physical(f, p, q), Gate::Pauli(q, p[q].x, p[q].z))
    }
}

proof fn factors(f: Ket, p: Label, g: Signed, k: int)
    requires fixes(f, g), 0 <= k <= p.len() == g.0.len(),
    ensures
        fixes(physical(f, p, k), (g.0, adjust(g.1, pair(p, g.0, k)))),
        norm(physical(f, p, k), p.len() as int) == norm(f, p.len() as int),
    decreases k,
{
    if k > 0 {
        let q = k-1;
        factors(f, p, g, q);
        let a = Gate::Pauli(q, p[q].x, p[q].z);
        let r = (g.0, adjust(g.1, pair(p, g.0, q)));
        mono::transfer(physical(f, p, q), a, r);
        mono::preserve(physical(f, p, q), p.len() as int, a);
        assert(act(a, g.0) =~= g.0);
    }
}

// This also covers arbitrary valid masks that were not constructed by
// the executor. Materialization has the full tensor product's action.
proof fn materialize(a: Frame, m: Mask, f: Ket)
    requires valid_dual(a.a, a.r, a.d), fits(m, a.a.n), represents(a.a, f),
    ensures ({
        let n = a.a.n;
        let p = decode(tableau(a.a), m);
        &&& represents(corrected(a.a, m), physical(f, p, n))
        &&& norm(physical(f, p, n), n) == norm(f, n)
    }),
{
    let t = tableau(a.a);
    let n = t.n;
    let p = decode(t, m);
    reconstruct(t, m);
    coherent(a.a, a.r, a.d, m);
    factors(f, p, generator(a.a, 0, false), n);
    assert forall|i:int| 0 <= i < n implies
        #[trigger] fixes(physical(f, p, n), generator(corrected(a.a, m), i, false)) by {
        factors(f, p, generator(a.a, i, false), n);
        assert(pair(p, row(t, i, false), n) == selected(m.0, i));
    }
}


// Bind the tensor product directly to the extracted dirty test and
// writes. The quantifier ranges over every representative of the state.
fn physical_flush(sim: &mut Machine, mask: &mut Pending)
    requires old(sim).ready(), old(mask).ready(old(sim).model().n),
    ensures ({
        let a = old(sim).model();
        let p = decode(tableau(a), old(mask).mask());
        &&& final(sim).ready() && final(sim).choices@ == old(sim).choices@
        &&& forall|f: Ket| #[trigger] represents(a, f) ==>
            represents(final(sim).model(), physical(f, p, a.n))
    }),
{
    sim.flush_frame(mask);
    proof {
        let a = old(sim).model();
        let p = decode(tableau(a), old(mask).mask());
        assert forall|f: Ket| #[trigger] represents(a, f) implies
            represents(sim.model(), physical(f, p, a.n)) by {
            materialize(old(sim).history@.last(), old(mask).mask(), f);
        }
    }
}

pub(super) proof fn empty(t: Tableau, m: Mask)
    requires 0 < t.n, canonical(t), complete(t), fits(m,t.n), clear(m.0), clear(m.1),
    ensures decode(t,m) == target(t.n,t.n),
{
    let n = t.n;
    reconstruct(t,m);
    assert forall|i:int,u:bool| 0 <= i < n implies #[trigger] pair(target(n,n),row(t,i,u),n)
        == selected(if u { m.1 } else { m.0 },i) by {
        crate::mz_selection::pair_z(n,n,row(t,i,u),n);
        zero_at(if u { m.1 } else { m.0 },i);
    }
    assert(encodes(t,m,target(n,n)));
}

// Commute the projector backwards through the first k tensor factors.
// This equality holds amplitude by amplitude, including on entangled
// spectators. No stabilizer assumption or normalization is needed.
proof fn projector(f: Ket, p: Label, q: int, v: bool, k: int, x: Bits)
    requires 0 <= k <= p.len() == x.len(), 0 <= q < p.len(),
    ensures project(physical(f,p,k),q,v != (q < k && p[q].x))(x)
        == physical(project(f,q,v),p,k)(x),
    decreases k,
{
    if k > 0 {
        let j = k-1;
        let g = Gate::Pauli(j,p[j].x,p[j].z);
        let y = perm(g,x);
        assert(y[q] == (x[q] != (q == j && p[j].x)));
        projector(f,p,q,v,j,y);
        assert(turn(coeff(g,y),zero()) == zero());
    }
}

// Bind a call of the actual framed measurement to both Born laws.
// The raw state is projected on the branch corresponding to the
// reported logical result. The original Pauli still maps one to the other.
fn observed(sim: &mut Machine, mask: &mut Pending, q: usize, Ghost(f): Ghost<Ket>)
    -> (r: MeasurementResult)
    requires
        old(sim).ready(), old(mask).ready(old(sim).model().n), q < old(sim).num_qubits,
        represents(old(sim).model(),f),
    ensures ({
        let a = old(sim).model();
        let p = decode(tableau(a),old(mask).mask());
        let g = physical(f,p,a.n);
        let raw = r.outcome != p[q as int].x;
        let b = final(sim).model();
        &&& p == decode(tableau(b),final(mask).mask())
        &&& represents(b,project(f,q as int,raw))
        &&& represents(corrected(b,final(mask).mask()),project(g,q as int,r.outcome))
        &&& forall|v:bool| #[trigger] born(g,a.n,q as int,v) == probability(r,v)
            && born(g,a.n,q as int,v) == born(f,a.n,q as int,v != p[q as int].x)
        &&& forall|x:Bits| x.len() == a.n ==>
            #[trigger] project(g,q as int,r.outcome)(x) == physical(project(f,q as int,raw),p,a.n)(x)
    }),
{
    let r = sim.measure_framed(mask,q);
    proof {
        let a = old(sim).model();
        let m = old(mask).mask();
        let b = sim.model();
        let j = q as int;
        let p = decode(tableau(a),m);
        let g = physical(f,p,a.n);
        let raw = MeasurementResult { outcome: r.outcome != p[j].x, ..r };
        materialize(old(sim).history@.last(),m,f);
        coherent(a,old(sim).stabs(),old(sim).duals(),m);
        reconstruct(tableau(a),m);
        measurement(a,b,j,raw,f);
        measurement(corrected(a,m),corrected(b,mask.mask()),j,r,g);
        assert forall|v:bool| #[trigger] born(g,a.n,j,v) == probability(r,v)
            && born(g,a.n,j,v) == born(f,a.n,j,v != p[j].x) by {
            assert(born(f,a.n,j,v != p[j].x) == probability(raw,v != p[j].x));
        }
        assert forall|x:Bits| x.len() == a.n implies
            #[trigger] project(g,j,r.outcome)(x) == physical(project(f,j,raw.outcome),p,a.n)(x) by {
            projector(f,p,j,raw.outcome,a.n,x);
        }
    }
    r
}
} // verus!
