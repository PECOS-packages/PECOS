// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Expected primitive sequences, independent of the extracted Rust bodies.
//! Plans extend an existing trace in execution order. A different but
//! equivalent decomposition requires updating this specification.
use super::*;

verus! {

type Sites = Seq<QubitId>;
type Pairs = Seq<Pair>;
type Trace = Seq<Effect>;

pub(super) open spec fn actions(h: Seq<Frame>) -> Trace {
    Seq::new(h.len(), |i: int| h[i].effect)
}

pub(super) proof fn push(h: Seq<Frame>, f: Frame)
    ensures actions(h.push(f)) == actions(h).push(f.effect),
{
    assert(actions(h.push(f)) =~= actions(h).push(f.effect));
}

pub(super) open spec fn half(p: Pairs, right: bool) -> Sites {
    Seq::new(p.len(), |i: int| if right { p[i].1 } else { p[i].0 })
}

pub(super) open spec fn reversed(p: Pairs) -> Pairs {
    Seq::new(p.len(), |i: int| (p[i].1, p[i].0))
}

pub(super) open spec fn pairs(q: Sites) -> Pairs {
    Seq::new(q.len() / 2, |i: int| (q[2*i], q[2*i+1]))
}

pub(super) open spec fn single(t: Trace, q: Sites, op: Kind) -> Trace {
    t + Seq::new(q.len(), |i: int| Effect::Unitary(gate(op, q[i].0 as int, q[i].0 as int)))
}

pub(super) open spec fn cz(t: Trace, p: Pairs) -> Trace {
    t + Seq::new(p.len(), |i: int| Effect::Unitary(Gate::Cz(p[i].0.0 as int, p[i].1.0 as int)))
}

pub(super) open spec fn h(t: Trace, q: Sites) -> Trace { t.push(Effect::Unitary(Gate::H(q))) }
pub(super) open spec fn cx(t: Trace, p: Pairs) -> Trace { t.push(Effect::Cx(p)) }
pub(super) open spec fn identity(t: Trace, q: Sites) -> Trace { t }
pub(super) open spec fn x(t: Trace, q: Sites) -> Trace { single(t, q, Kind::X) }
pub(super) open spec fn y(t: Trace, q: Sites) -> Trace { single(t, q, Kind::Y) }
pub(super) open spec fn z(t: Trace, q: Sites) -> Trace { single(t, q, Kind::Z) }
pub(super) open spec fn sz(t: Trace, q: Sites) -> Trace { single(t, q, Kind::S) }
pub(super) open spec fn szdg(t: Trace, q: Sites) -> Trace { single(t, q, Kind::Sdg) }
pub(super) open spec fn sx(t: Trace, q: Sites) -> Trace { h(sz(h(t, q), q), q) }
pub(super) open spec fn sxdg(t: Trace, q: Sites) -> Trace { h(szdg(h(t, q), q), q) }
pub(super) open spec fn sy(t: Trace, q: Sites) -> Trace { h(z(t, q), q) }
pub(super) open spec fn sydg(t: Trace, q: Sites) -> Trace { z(h(t, q), q) }
pub(super) open spec fn f(t: Trace, q: Sites) -> Trace { sz(sx(t, q), q) }
pub(super) open spec fn fdg(t: Trace, q: Sites) -> Trace { sxdg(szdg(t, q), q) }

pub(super) open spec fn cy(t: Trace, p: Pairs) -> Trace {
    let b = half(p, true);
    sz(cx(szdg(t, b), p), b)
}

pub(super) open spec fn swap(t: Trace, p: Pairs) -> Trace {
    cx(cx(cx(t, p), reversed(p)), p)
}

pub(super) open spec fn sxx(t: Trace, p: Pairs) -> Trace {
    let a = half(p, false);
    let b = half(p, true);
    let roots = sx(sx(t, a), b);
    sy(cx(sydg(roots, a), p), a)
}

pub(super) open spec fn syy(t: Trace, p: Pairs) -> Trace {
    let a = half(p, false);
    let b = half(p, true);
    sz(sz(sxx(szdg(szdg(t, a), b), p), a), b)
}

pub(super) open spec fn szz(t: Trace, p: Pairs) -> Trace {
    let a = half(p, false);
    let b = half(p, true);
    h(h(sxx(h(h(t, a), b), p), a), b)
}

pub(super) open spec fn sxxdg(t: Trace, p: Pairs) -> Trace {
    sxx(x(x(t, half(p, false)), half(p, true)), p)
}

pub(super) open spec fn syydg(t: Trace, p: Pairs) -> Trace {
    syy(y(y(t, half(p, false)), half(p, true)), p)
}

pub(super) open spec fn szzdg(t: Trace, p: Pairs) -> Trace {
    szz(z(z(t, half(p, false)), half(p, true)), p)
}

pub(super) open spec fn h2(t: Trace, q: Sites) -> Trace { z(sy(t, q), q) }
pub(super) open spec fn h3(t: Trace, q: Sites) -> Trace { y(sz(t, q), q) }
pub(super) open spec fn h4(t: Trace, q: Sites) -> Trace { x(sz(t, q), q) }
pub(super) open spec fn h5(t: Trace, q: Sites) -> Trace { z(sx(t, q), q) }
pub(super) open spec fn h6(t: Trace, q: Sites) -> Trace { y(sx(t, q), q) }
pub(super) open spec fn f2(t: Trace, q: Sites) -> Trace { sy(sxdg(t, q), q) }
pub(super) open spec fn f2dg(t: Trace, q: Sites) -> Trace { sx(sydg(t, q), q) }
pub(super) open spec fn f3(t: Trace, q: Sites) -> Trace { sz(sxdg(t, q), q) }
pub(super) open spec fn f3dg(t: Trace, q: Sites) -> Trace { sx(szdg(t, q), q) }
pub(super) open spec fn f4(t: Trace, q: Sites) -> Trace { sx(sz(t, q), q) }
pub(super) open spec fn f4dg(t: Trace, q: Sites) -> Trace { szdg(sxdg(t, q), q) }

pub(super) open spec fn iswap(t: Trace, p: Pairs) -> Trace {
    let a = half(p, false);
    let b = half(p, true);
    h(cx(cx(h(sz(sz(t, a), b), a), p), reversed(p)), b)
}

pub(super) open spec fn iswapdg(t: Trace, p: Pairs) -> Trace {
    let a = half(p, false);
    let b = half(p, true);
    szdg(szdg(h(cx(cx(h(t, b), reversed(p)), p), a), b), a)
}

pub(super) open spec fn g(t: Trace, p: Pairs) -> Trace {
    cz(h(h(cz(t, p), half(p, false)), half(p, true)), p)
}

pub(super) open spec fn gdg(t: Trace, p: Pairs) -> Trace { g(t, p) }

// Trait defaults shadowed by direct DenseStab implementations.
// Use only the required generators H, SZ and CX for these alternatives.
pub(super) open spec fn default_z(t: Trace, q: Sites) -> Trace { sz(sz(t, q), q) }
pub(super) open spec fn default_x(t: Trace, q: Sites) -> Trace { h(default_z(h(t, q), q), q) }
pub(super) open spec fn default_y(t: Trace, q: Sites) -> Trace { default_x(default_z(t, q), q) }
pub(super) open spec fn default_szdg(t: Trace, q: Sites) -> Trace { sz(default_z(t, q), q) }

pub(super) open spec fn default_cz(t: Trace, p: Pairs) -> Trace {
    let b = half(p, true);
    h(cx(h(t, b), p), b)
}

pub(super) open spec fn mz(t: Trace, q: Sites, m: Seq<MeasurementResult>) -> Trace {
    t + Seq::new(q.len(), |i: int| Effect::Read(q[i].0 as int, m[i]))
}

pub(super) open spec fn mx(t: Trace, q: Sites, m: Seq<MeasurementResult>) -> Trace {
    h(mz(h(t, q), q, m), q)
}

pub(super) open spec fn my(t: Trace, q: Sites, m: Seq<MeasurementResult>) -> Trace {
    sxdg(mz(sx(t, q), q, m), q)
}

pub(super) open spec fn mpz(t: Trace, q: Sites, m: Seq<MeasurementResult>) -> Trace {
    x(mz(t, q, m), corrections(q, m, q.len() as int))
}

// A preparation consumes its reads internally. The trace still records
// every outcome and therefore constrains the correction targets.
pub(super) open spec fn prepared(t: Trace, q: Sites, u: Trace, plus: bool) -> bool {
    exists|m: Seq<MeasurementResult>| {
        let reset = #[trigger] mpz(t, q, m);
        m.len() == q.len() && u == if plus { h(reset, q) } else { reset }
    }
}

pub(super) proof fn plus(t: Trace, q: Sites, u: Trace)
    requires prepared(t, q, u, false),
    ensures prepared(t, q, h(u, q), true),
{
    let m = choose|m: Seq<MeasurementResult>| m.len() == q.len() && u == #[trigger] mpz(t, q, m);
    assert(h(u, q) == h(mpz(t, q, m), q));
}

} // verus!
