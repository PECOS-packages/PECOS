// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! The two spectral projectors of P on arbitrary complex vectors.
//! Compare amplitudes only on the physical register of length n.
use super::*;

verus! {

pub(super) open spec fn combine(a: C, b: C, v: bool) -> C {
    half(add(a, turn((v, false), b)))
}

// (I + (-1)^v P)/2, with the full signed X-before-Z action of P.
pub(super) open spec fn projected(p: Signed, f: Ket, v: bool) -> Ket {
    |x: Bits| combine(f(x), exist::apply(p, f)(x), v)
}

pub(super) open spec fn law(a: State, b: State, p: Signed, r: MeasurementResult) -> bool {
    forall|f: Ket| #[trigger] represents(a, f) ==> {
        &&& represents(b, projected(p, f, r.outcome))
        &&& forall|v: bool| #[trigger] norm(projected(p, f, v), a.n)/norm(f, a.n) == probability(r, v)
    }
}

pub(super) open spec fn equal(f: Ket, h: Ket, n: int) -> bool {
    forall|x: Bits| x.len() == n ==> #[trigger] f(x) == h(x)
}

pub(super) proof fn sum_equal(f: Ket, h: Ket, n: int, x: Bits)
    requires equal(f, h, n), x.len() <= n,
    ensures sum(f, n, x) == sum(h, n, x),
    decreases n-x.len(),
{
    if x.len() < n {
        sum_equal(f, h, n, x.push(false));
        sum_equal(f, h, n, x.push(true));
    }
}

pub(super) proof fn replace(a: State, f: Ket, h: Ket)
    requires a.n >= 0, equal(f, h, a.n), sound(a),
    ensures norm(f, a.n) == norm(h, a.n), represents(a, f) ==> represents(a, h),
{
    sum_equal(f, h, a.n, seq![]);
    if represents(a, f) {
        assert forall|i: int| 0 <= i < a.n implies #[trigger] fixes(h, generator(a, i, false)) by {
            let p = generator(a, i, false);
            assert(fixes(f, p));
            assert forall|x: Bits| x.len() == a.n implies #[trigger] eigen(h, p, x) by {
                assert(eigen(f, p, x));
                assert(f(basis_flip(p, x)) == h(basis_flip(p, x)));
            }
        }
    }
}

pub(super) proof fn center(a: State, b: State, q: int, r: MeasurementResult)
    requires sound(a), read(a, b, q, r), 0 <= q < a.n,
    ensures law(a, b, z_at(a.n, q, false), r),
{
    let n = a.n;
    let p = z_at(n, q, false);
    assert forall|f: Ket| #[trigger] represents(a, f) implies {
        &&& represents(b, projected(p, f, r.outcome))
        &&& forall|v: bool| #[trigger] norm(projected(p, f, v), n)/norm(f, n) == probability(r, v)
    } by {
        measurement(a, b, q, r, f);
        assert forall|v: bool| #[trigger] norm(projected(p, f, v), n)/norm(f, n) == probability(r, v)
            && (v == r.outcome ==> represents(b, projected(p, f, v))) by {
            assert forall|x: Bits| x.len() == n implies #[trigger] project(f, q, v)(x) == projected(p, f, v)(x) by {
                ket::diagonal(n, q, false, x, n);
            }
            replace(b, project(f, q, v), projected(p, f, v));
            assert(born(f, n, q, v) == probability(r, v));
        }
    }
}

proof fn linear(x: bool, a: C, b: C, c: C, d: C, v: bool)
    ensures row_value(Op::H(false), x, combine(a, c, v), combine(b, d, v)) ==
        combine(row_value(Op::H(false), x, a, b), row_value(Op::H(false), x, c, d), v),
{
    hide(row_value);
    let u = Op::H(false);
    let e = turn((v, false), c);
    let g = turn((v, false), d);
    local::phase_linear(u, x, c, d, (v, false));
    local::additive(u, x, a, e, b, g);
    local::half_linear(u, x, add(a, e), add(b, g));
}

proof fn h_column(f: Ket, p: Signed, q: QubitId, x: Bits)
    requires q.0 < p.0.len() == x.len(),
    ensures ({
        let u = Pulse::H(q);
        let g = primitive(u, false);
        apply(exist::apply(p, f), g)(x) == exist::apply(moved(u, p), apply(f, g))(x)
    }),
{
    let u = Pulse::H(q);
    let r = moved(u, p);
    let y = basis_flip(r, x);
    let v = toggle(y, q.0 as int);
    let h = exist::apply(p, f);
    reveal_with_fuel(layer, 2);
    assert(seq![q].drop_last() =~= Seq::<QubitId>::empty());
    exist::permute(r, f, x);
    exist::permute(p, f, y);
    local::twice(y, q.0 as int);
    exist::permute(p, f, v);
    basis_rows::intertwine(f, h, p, q, Op::H(false), y);
}

proof fn monomial(f: Ket, p: Signed, g: Gate, x: Bits)
    requires !(g is H), legal(g, p.0.len() as int), p.0.len() == x.len(),
    ensures apply(exist::apply(p, f), g)(x) == exist::apply(mono::moved(g, p), apply(f, g))(x),
{
    let t = mono::moved(g, p);
    let y = basis_flip(t, x);
    let z = perm(g, y);
    exist::permute(t, f, x);
    mono::inverse_at(g, y);
    mono::column(g, p, z);
    mono::inverse_at(g, basis_flip(p, z));
    exist::permute(p, f, z);
    ket::turns(coeff(g, basis_flip(p, z)), factor(p, z), f(z));
    ket::turns(factor(t, y), coeff(g, z), f(z));
}

proof fn commute(f: Ket, p: Signed, u: Pulse, v: bool)
    requires legal(primitive(u, false), p.0.len() as int),
    ensures ({
        let g = primitive(u, false);
        equal(projected(moved(u, p), apply(f, g), v), apply(projected(p, f, v), g), p.0.len() as int)
    }),
{
    let g = primitive(u, false);
    let h = exist::apply(p, f);
    assert forall|x: Bits| x.len() == p.0.len() implies
        #[trigger] projected(moved(u, p), apply(f, g), v)(x) == apply(projected(p, f, v), g)(x) by {
        if let Pulse::H(q) = u {
            reveal_with_fuel(layer, 2);
            assert(seq![q].drop_last() =~= Seq::<QubitId>::empty());
            let y = toggle(x, q.0 as int);
            h_column(f, p, q, x);
            linear(x[q.0 as int], f(x), f(y), h(x), h(y), v);
        } else {
            monomial(f, p, g, x);
            let y = perm(g, x);
            let z = coeff(g, y);
            assert(turn(z, combine(f(y), h(y), v)) == combine(turn(z, f(y)), turn(z, h(y)), v));
        }
    }
}

// Use the conjugate choice of global phase for the returning Hadamard.
pub(super) proof fn inverse(a: State, b: Frame, u: Pulse, f: Ket)
    requires sound(a), transition(a, b), b.effect == Effect::Unitary(primitive(u, true)),
        represents(a, apply(f, primitive(u, false))),
    ensures represents(b.a, f),
{
    let n = a.n;
    let g = primitive(u, false);
    let h = apply(f, g);
    if let Pulse::H(id) = u {
        let q = id.0 as int;
        let s = seq![id];
        reveal_with_fuel(layer, 2);
        assert(s.drop_last() =~= Seq::<QubitId>::empty());
        local::undo(f, q, Op::H(false));
        isometry::preserve(f, n, q, Op::H(false));
        assert forall|i: int| 0 <= i < n implies #[trigger] fixes(f, generator(b.a, i, false)) by {
            let p = generator(a, i, false);
            assert(fixes(h, p));
            history::h_row(h, p, s, true);
            assert(row(tableau(b.a), i, false) == act(g, p.0));
            assert(phase(group(b.a, false), i) == signed(g, p.0, p.1));
        }
    } else {
        gates::gate_step(a, b, h);
        let z = apply(h, primitive(u, true));
        assert forall|x: Bits| x.len() == n implies #[trigger] z(x) == f(x) by {
            mono::inverse_at(g, x);
            if let Pulse::Phase(id) = u { if x[id.0 as int] {} }
        }
        replace(b.a, z, f);
    }
}

proof fn branch(a: State, x: Frame, y: State, b: Frame, u: Pulse, p: Signed,
    f: Ket, r: MeasurementResult, v: bool)
    requires
        sound(a), transition(a, x), sound(y), transition(y, b), p.0.len() == a.n == y.n,
        x.effect == Effect::Unitary(primitive(u, false)), b.effect == Effect::Unitary(primitive(u, true)),
        law(x.a, y, moved(u, p), r), represents(a, f),
    ensures
        norm(projected(p, f, v), a.n)/norm(f, a.n) == probability(r, v),
        r.outcome == v ==> represents(b.a, projected(p, f, v)),
{
    let n = a.n;
    let g = primitive(u, false);
    let h = apply(f, g);
    let z = projected(p, f, v);
    let w = projected(moved(u, p), h, v);
    gates::gate_step(a, x, f);
    assert(norm(w, n)/norm(h, n) == probability(r, v));
    commute(f, p, u, v);
    replace(y, w, apply(z, g));
    if let Pulse::H(id) = u {
        layers::norm_layer(z, seq![id], n, Op::H(false));
    } else {
        mono::preserve(z, n, g);
    }
    if v == r.outcome { inverse(y, b, u, z); }
}

pub(super) proof fn wrap(a: State, x: Frame, y: State, b: Frame, u: Pulse, p: Signed, r: MeasurementResult)
    requires
        sound(a), transition(a, x), sound(y), transition(y, b), p.0.len() == a.n == y.n,
        x.effect == Effect::Unitary(primitive(u, false)), b.effect == Effect::Unitary(primitive(u, true)),
        law(x.a, y, moved(u, p), r),
    ensures law(a, b.a, p, r),
{
    assert forall|f: Ket| #[trigger] represents(a, f) implies {
        &&& represents(b.a, projected(p, f, r.outcome))
        &&& forall|v: bool| #[trigger] norm(projected(p, f, v), a.n)/norm(f, a.n) == probability(r, v)
    } by {
        branch(a, x, y, b, u, p, f, r, true);
        branch(a, x, y, b, u, p, f, r, false);
    }
}

pub(super) proof fn trivial(a: State)
    requires sound(a),
    ensures law(a, a, z_at(a.n, a.n, false), MeasurementResult {outcome: false, is_deterministic: true}),
{
    let n = a.n;
    let p = z_at(n, n, false);
    assert forall|f: Ket| #[trigger] represents(a, f) implies {
        &&& represents(a, projected(p, f, false))
        &&& forall|v: bool| #[trigger] norm(projected(p, f, v), n)/norm(f, n) == if v {0real} else {1real}
    } by {
        assert forall|v: bool| #[trigger] norm(projected(p, f, v), n)/norm(f, n) == (if v {0real} else {1real})
            && (!v ==> represents(a, projected(p, f, v))) by {
            let h = if v { |_: Bits| zero() } else { f };
            assert forall|x: Bits| x.len() == n implies #[trigger] h(x) == projected(p, f, v)(x) by {
                ket::diagonal(n, n, false, x, n);
            }
            replace(a, h, projected(p, f, v));
            if v { empty_norm(n, seq![]); }
            ratio(norm(h, n), norm(f, n));
        }
        assert(norm(projected(p, f, false), n)/norm(f, n) == 1real);
        assert(norm(projected(p, f, true), n)/norm(f, n) == 0real);
        assert(represents(a, projected(p, f, false)));
    }
}

proof fn empty_norm(n: int, x: Bits)
    requires x.len() <= n,
    ensures sum(|_: Bits| zero(), n, x) == 0real,
    decreases n-x.len(),
{
    if x.len() < n {
        empty_norm(n, x.push(false));
        empty_norm(n, x.push(true));
    } else { assert(0real*0real == 0real) by (nonlinear_arith); }
}

// A minus sign interchanges eigenspaces without changing either ket.
pub(super) proof fn negate(a: State, b: State, p: Signed, r: MeasurementResult, d: bool)
    requires law(a, b, p, r),
    ensures law(a, b, (p.0, (p.1.0 != d, p.1.1)), relabel(r, d)),
{
    let s = negate_label(p, d);
    let u = relabel(r, d);
    assert forall|f: Ket| #[trigger] represents(a, f) implies {
        &&& represents(b, projected(s, f, u.outcome))
        &&& forall|v: bool| #[trigger] norm(projected(s, f, v), a.n)/norm(f, a.n) == probability(u, v)
    } by {
        sign_swap(p, f, d);
        assert forall|v: bool| #[trigger] norm(projected(s, f, v), a.n)/norm(f, a.n) == probability(u, v) by {
            assert(norm(projected(p, f, v != d), a.n)/norm(f, a.n) == probability(r, v != d));
        }
    }
}

pub(super) open spec fn negate_label(p: Signed, d: bool) -> Signed {
    (p.0, (p.1.0 != d, p.1.1))
}

pub(super) proof fn sign_swap(p: Signed, f: Ket, d: bool)
    ensures ({
        let s = negate_label(p, d);
        forall|v: bool| #[trigger] projected(s, f, v) == projected(p, f, v != d)
    }),
{
    let s = negate_label(p, d);
    assert forall|v: bool| #[trigger] projected(s, f, v) == projected(p, f, v != d) by {
        assert forall|x: Bits| #[trigger] projected(s, f, v)(x) == projected(p, f, v != d)(x) by {
            assert(basis_flip(s, x) == basis_flip(p, x));
            assert(parity(s, basis_flip(s, x), x.len() as int) ==
                parity(p, basis_flip(p, x), x.len() as int)) by {
                same_parity(p, s, basis_flip(p, x), x.len() as int);
            }
        }
        assert(projected(s, f, v) =~= projected(p, f, v != d));
    }
}

proof fn same_parity(p: Signed, s: Signed, x: Bits, k: int)
    requires p.0 == s.0, k >= 0,
    ensures parity(p, x, k) == parity(s, x, k),
    decreases k,
{
    if k > 0 { same_parity(p, s, x, k-1); }
}

// Check the frame relabelling independently of the gate reduction.
// Applying L after R has the same basis permutation as applying R
// after L. Their two crossing signs differ by the symplectic pairing.
pub(super) proof fn ordered(l: Signed, r: Signed, f: Ket, x: Bits)
    requires l.0.len() == r.0.len() == x.len(),
    ensures ({
        let p = multiply(l, r);
        exist::apply(l, exist::apply(r, f))(x) == exist::apply(p, f)(x)
    }),
{
    let p = multiply(l, r);
    let y = basis_flip(p, x);
    exist::permute(p, f, x);
    ket::action(l, r, y);
    exist::permute(r, f, y);
    exist::permute(l, exist::apply(r, f), basis_flip(r, y));
    ket::turns(factor(l, basis_flip(r, y)), factor(r, y), f(y));
}

// Π_v(P) F = F Π_(v XOR <F, P>)(P), for both outcomes, including
// zero-weight branches. No tableau or normalization premise is needed.
pub(super) proof fn through_frame(p: Signed, frame: Signed, f: Ket, v: bool, x: Bits)
    requires frame.0.len() == p.0.len() == x.len(),
    ensures projected(p, exist::apply(frame, f), v)(x) ==
        exist::apply(frame, projected(p, f, v != pair(frame.0, p.0, x.len() as int)))(x),
{
    let a = multiply(p, frame);
    let b = multiply(frame, p);
    let u = pair(frame.0, p.0, x.len() as int);
    ordered(p, frame, f, x);
    ordered(frame, p, f, x);
    exist::crossing(frame.0, p.0, x.len() as int);
    assert(a.0 =~= b.0);
    let z = basis_flip(a, x);
    same_parity(a, b, z, x.len() as int);
    assert(factor(a, z) == (factor(b, z).0 != u, factor(b, z).1));
    let y = basis_flip(frame, x);
    let g = factor(frame, y);
    assert(turn(g, combine(f(y), exist::apply(p, f)(y), v != u)) ==
        combine(turn(g, f(y)), turn(g, exist::apply(p, f)(y)), v != u));
    assert(combine(exist::apply(frame, f)(x), exist::apply(a, f)(x), v) ==
        combine(exist::apply(frame, f)(x), exist::apply(b, f)(x), v != u));
}
} // verus!
