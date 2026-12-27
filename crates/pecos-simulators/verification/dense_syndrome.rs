// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Serial extraction on a shared clean ancilla in a pending frame.
use super::*;

#[path = "dense_syndrome_control.rs"]
mod control;
#[path = "dense_syndrome_rounds.rs"]
mod rounds;
include!(env!("PECOS_SYNDROME"));

verus! {

spec fn separate(t: Terms, a: int) -> bool {
    forall|i: int| 0 <= i < t.len() ==> (#[trigger] t[i]).1.0 != a
}

spec fn clean_wire(f: Ket, n: int, a: int) -> bool {
    forall|x: Bits| x.len() == n && x[a] ==> #[trigger] f(x) == zero()
}

// Just before the read, each ancilla sector contains the corresponding
// data projector, embedded on the zero or one wire respectively.
spec fn split(f: Ket, a: int, p: Signed) -> Ket {
    |x: Bits| if x[a] { projected(p, f, true)(toggle(x, a)) }
        else { projected(p, f, false)(x) }
}

// The Hadamard convention in this development is exp(i pi/4) H.
// Its conjugate inverse on return removes the common phase exactly.
proof fn interfere(x: bool, b: C, c: C, z: Phase)
    ensures ({
        let h = Op::H(false);
        let d = projector::combine(b, turn(z, c), false);
        let e = projector::combine(b, turn(z, c), true);
        row_value(h, x, if x { e } else { d }, if x { d } else { e }) ==
            if x { turn(z, row_value(h, true, zero(), c)) } else { row_value(h, false, b, zero()) }
    }),
{
    if x { if z.0 {} } else if z.0 {}
}

proof fn column(f: Ket, a: int, p: Signed, x: Bits)
    requires 0 <= a < x.len() == p.0.len(), clean_wire(f, x.len() as int, a),
        !p.0[a].x, !p.0[a].z,
    ensures on(split(f, a, p), a, Op::H(false))(x) ==
        control::sector(on(f, a, Op::H(false)), a, p)(x),
{
    hide(row_value);
    let n = x.len() as int;
    local::twice(x, a);
    let y = if x[a] { toggle(x, a) } else { x };
    let z = basis_flip(p, y);
    assert(!z[a]);
    assert(basis_flip(p, x)[a] == x[a]);
    if x[a] {
        let w = basis_flip(p, x);
        local::twice(w, a);
        assert(toggle(w, a) =~= z);
        assert(f(w) == zero());
        same_factor(p, w, a, n);
    } else {
        assert(f(toggle(x, a)) == zero());
    }
    interfere(x[a], f(y), f(z), factor(p, z));
}

proof fn same_factor(p: Signed, x: Bits, a: int, k: int)
    requires 0 <= a < p.0.len() == x.len(), !p.0[a].z, 0 <= k <= x.len(),
    ensures parity(p, x, k) == parity(p, toggle(x, a), k),
    decreases k,
{
    if k > 0 {
        same_factor(p, x, a, k-1);
        if a != k-1 { assert(toggle(x, a)[k-1] == x[k-1]); }
    }
}

proof fn read_basis(y: Frame, b: Frame, m: Mask, f: Ket, a: QubitId, t: Terms)
    requires
        acted(y, b, primitive(Pulse::H(a), true)), fits(m, y.a.n), a.0 < y.a.n,
        valid(t, y.a.n), separate(t, a.0 as int), clean_wire(f, y.a.n, a.0 as int),
        represents(corrected(y.a, m), control::sector(apply(f, primitive(Pulse::H(a), false)),
            a.0 as int, observable(t, y.a.n))),
        norm(control::sector(apply(f, primitive(Pulse::H(a), false)), a.0 as int,
            observable(t, y.a.n)), y.a.n) == norm(f, y.a.n),
    ensures represents(corrected(b.a, m), split(f, a.0 as int, observable(t, y.a.n))),
        norm(split(f, a.0 as int, observable(t, y.a.n)), y.a.n) == norm(f, y.a.n),
{
    let j = a.0 as int;
    let n = y.a.n;
    let u = Pulse::H(a);
    let g = primitive(u, false);
    let p = observable(t, n);
    let h = control::sector(apply(f, g), j, p);
    let z = split(f, j, p);
    control::leaves_wire(t, n, j, 0);
    reveal_with_fuel(layer, 2);
    assert(seq![a].drop_last() =~= Seq::<QubitId>::empty());
    assert forall|x: Bits| x.len() == n implies #[trigger] h(x) == apply(z, g)(x) by {
        column(f, j, p, x);
    }
    let v = Frame { effect: Effect::Unitary(g), ..b };
    commute(y, v, m);
    projector::replace(corrected(y.a, m), h, apply(z, g));
    layers::norm_layer(z, seq![a], n, Op::H(false));
    projector::inverse(corrected(y.a, m), Frame { a: corrected(b.a, m), ..v }, u, z);
}

spec fn reset(f: Ket, a: int, v: bool) -> Ket {
    if v { apply(f, Gate::Pauli(a, true, false)) } else { f }
}

// Reset removes the last copy of the parity bit. Only the data
// projector remains, including relative phases on entangled spectators.
proof fn reset_branch(f: Ket, a: int, p: Signed, v: bool, b: State)
    requires
        0 <= a < p.0.len() == b.n, clean_wire(f, b.n, a), !p.0[a].x, sound(b),
    ensures ({
        let h = project(split(f, a, p), a, v);
        let g = projected(p, f, v);
        &&& clean_wire(g, b.n, a)
        &&& norm(h, b.n) == norm(g, b.n)
        &&& represents(b, reset(h, a, v)) ==> represents(b, g)
    }),
{
    let h = project(split(f, a, p), a, v);
    let g = projected(p, f, v);
    assert forall|x: Bits| x.len() == b.n && x[a] implies #[trigger] g(x) == zero() by {
        assert(basis_flip(p, x)[a]);
        assert(f(basis_flip(p, x)) == zero());
    }
    assert forall|x: Bits| x.len() == b.n implies #[trigger] reset(h, a, v)(x) == g(x) by {
        local::twice(x, a);
    }
    projector::replace(b, reset(h, a, v), g);
    if v { mono::preserve(h, b.n, Gate::Pauli(a, true, false)); }
}

proof fn measured(x: Frame, y: Frame, m: Mask, h: Mask, f: Ket, a: int, r: MeasurementResult)
    requires
        good(x), good(y), fits(m, x.a.n), represents(corrected(x.a, m), f),
        framed_read(x.a, y.a, m, h, a, r),
    ensures
        represents(corrected(y.a, h), project(f, a, r.outcome)),
        forall|v: bool| #[trigger] born(f, x.a.n, a, v) == probability(r, v),
{
    coherent(x.a, x.r, x.d, m);
    logical_read(x.a, y.a, m, h, a, r);
    measurement(corrected(x.a, m), corrected(y.a, h), a, r, f);
}

proof fn reset_one(b: State, h: Mask, f: Ket, a: QubitId)
    requires queued(b, h, GateType::X, seq![a], f),
    ensures represents(corrected(b, h), reset(f, a.0 as int, true)),
{
    let q = seq![a];
    let w = commands::expansion(GateType::X, q, plan::pairs(q), seq![]).unwrap();
    assert(w.len() == 1 && w[0] == Effect::Unitary(Gate::Pauli(a.0 as int, true, false)));
    reveal_with_fuel(evolve, 2);
}

// Both Born weights and the actual returned branch of the signed check.
// This is the same branch predicate as the direct product measurement.
proof fn finish(b: Frame, m: Mask, f: Ket, a: int, check: PauliString, bit: MeasurementResult)
    requires good(b), fits(m, b.a.n), 0 <= a < b.a.n, admissible(check, b.a.n),
        separate(check.paulis@, a), clean_wire(f, b.a.n, a),
        ({
            let g = split(f, a, observable(check.paulis@, b.a.n));
            &&& norm(g, b.a.n) == norm(f, b.a.n)
            &&& represents(corrected(b.a, m), reset(project(g, a, bit.outcome), a, bit.outcome))
            &&& forall|v: bool| #[trigger] born(g, b.a.n, a, v) == probability(bit, v)
        }),
    ensures ({
        let p = operator(check, b.a.n);
        let r = relabel(bit, check.phase is MinusOne);
        &&& branch(corrected(b.a, m), p, f, r)
        &&& clean_wire(projected(p, f, r.outcome), b.a.n, a)
    }),
{
    let n = b.a.n;
    let t = check.paulis@;
    let p = observable(t, n);
    let d = check.phase is MinusOne;
    let u = operator(check, n);
    let g = split(f, a, p);
    let y = corrected(b.a, m);
    coherent(b.a, b.r, b.d, m);
    control::leaves_wire(t, n, a, 0);
    projector::sign_swap(p, f, d);
    reset_branch(f, a, p, bit.outcome, y);
    assert(projected(projector::negate_label(p, d), f, bit.outcome != d) == projected(p, f, bit.outcome));
    assert forall|v: bool| #[trigger] norm(projected(u, f, v), n)/norm(f, n)
        == probability(relabel(bit, d), v) by {
        reset_branch(f, a, p, v != d, y);
        assert(projected(projector::negate_label(p, d), f, v) == projected(p, f, v != d));
        assert(born(g, n, a, v != d) == probability(bit, v != d));
    }
}
} // verus!
