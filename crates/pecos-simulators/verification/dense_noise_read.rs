// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Exact reduction of one noisy check, with a physical Z read and
//! conditional X reset. The classical reporting error is separate.
use super::*;

verus! {

proof fn push(f: Ket, w: Circuit, a: QubitId, u: PulseOp)
    ensures clean(f, w.push(u), a) == transport::pulse(clean(f, w, a), u, a),
{
    assert(w.push(u).drop_last() =~= w);
}

proof fn factor_step(f: Ket, w: Circuit, a: QubitId, p: Pauli, q: QubitId)
    ensures clean(f, extend(w, p, q), a) == control::controlled(clean(f, w, a), a.0 as int, q.0 as int, p),
{
    match p {
        Pauli::X => push(f, w, a, PulseOp::Cx(q)),
        Pauli::Y => {
            let v = w.push(PulseOp::Sdg(q));
            push(f, w, a, PulseOp::Sdg(q));
            push(f, v, a, PulseOp::Cx(q));
            push(f, v.push(PulseOp::Cx(q)), a, PulseOp::S(q));
        },
        Pauli::Z => push(f, w, a, PulseOp::Cz(q)),
        Pauli::I => {},
    }
}

proof fn sectors(f: Ket, t: Terms, a: QubitId, x: Bits, k: int)
    requires a.0 < x.len(), valid(t, x.len() as int), separate(t, a.0 as int), 0 <= k <= t.len(),
    ensures clean(f, prefix(t, k), a)(x) ==
        control::sector(on(f, a.0 as int, Op::H(false)), a.0 as int, gather::tail(t, x.len() as int, k))(x),
    decreases t.len()-k,
{
    let i = a.0 as int;
    let n = x.len() as int;
    let g = on(f, i, Op::H(false));
    if k == t.len() {
        gather::empty_tail(t, n);
        ket::diagonal(n, n, false, x, n);
        push(f, seq![], a, PulseOp::Open);
        assert(seq![PulseOp::Open] =~= Seq::<PulseOp>::empty().push(PulseOp::Open));
    } else {
        let (axis, q) = t[k];
        let u = control::factor_gate(axis, q.0 as int);
        let y = perm(u, x);
        let w = prefix(t, k+1);
        factor_step(f, w, a, axis, q);
        control::column(clean(f, w, a), i, q.0 as int, axis, x);
        mono::inverse_at(u, x);
        assert(y[i] == x[i]);
        if x[i] {
            sectors(f, t, a, y, k+1);
            control::prepend(g, t, n, k, x);
        } else {
            sectors(f, t, a, x, k+1);
        }
    }
}

proof fn ideal(f: Ket, t: Terms, a: QubitId, x: Bits)
    requires fresh(f, x.len() as int, a.0 as int), valid(t, x.len() as int), separate(t, a.0 as int),
    ensures clean(f, circuit(t), a)(x) == split(f, a.0 as int, observable(t, x.len() as int))(x),
{
    let i = a.0 as int;
    let n = x.len() as int;
    let p = observable(t, n);
    local::twice(x, i);
    control::leaves_wire(t, n, i, 0);
    sectors(f, t, a, x, 0);
    sectors(f, t, a, toggle(x, i), 0);
    super::super::super::column(f, i, p, x);
    super::super::super::column(f, i, p, toggle(x, i));
    local::undo(split(f, i, p), i, Op::H(false));
    push(f, prefix(t, 0), a, PulseOp::Close);
}

// The actual branch before the reporting channel, including the
// physical outcome-dependent reset, even for a zero-weight branch.
pub(super) open spec fn branch_ket(h: Ket, a: QubitId, raw: bool) -> Ket {
    let i = a.0 as int;
    reset(project(h, i, raw), i, raw)
}

proof fn sliced(h: Ket, a: QubitId, raw: bool, x: Bits)
    requires a.0 < x.len(),
    ensures branch_ket(h, a, raw)(x) ==
        if x[a.0 as int] { zero() } else { h(x.update(a.0 as int, raw)) },
{
    let i = a.0 as int;
    local::twice(x, i);
    if x[i] == raw { assert(x.update(i, raw) =~= x); }
}

proof fn parity_reset(p: Label, a: QubitId, d: Phase, v: bool, x: Bits, k: int)
    requires a.0 < x.len() == p.len(), 0 <= k <= x.len(),
    ensures parity((p, d), x.update(a.0 as int, v), k) ==
        (parity((discard(p, a), (d.0 != (v && p[a.0 as int].z), d.1)), x, k) !=
            (a.0 < k && v && p[a.0 as int].z)),
    decreases k,
{
    if k > 0 { parity_reset(p, a, d, v, x, k-1); }
}

proof fn remove(f: Ket, h: Ket, p: Label, a: QubitId, v: bool)
    requires related(f, h, p), a.0 < p.len(),
    ensures related(branch_ket(f, a, v), branch_ket(h, a, v != p[a.0 as int].x), discard(p, a)),
{
    let i = a.0 as int;
    let d = choose|d: Phase| #[trigger] linked(f, h, (p, d));
    let e = (p, d);
    let t = (discard(p, a), (d.0 != (v && p[i].z), d.1));
    let raw = v != p[i].x;
    let u = branch_ket(h, a, raw);
    let g = branch_ket(f, a, v);
    assert forall|x: Bits| x.len() == p.len() implies
        #[trigger] u(basis_flip(t, x)) == turn(factor(t, x), g(x)) by {
        let y = basis_flip(t, x);
        let z = x.update(i, v);
        assert(y[i] == x[i]);
        sliced(f, a, v, x);
        sliced(h, a, raw, y);
        assert(y.update(i, raw) =~= basis_flip(e, z));
        parity_reset(p, a, d, v, x, x.len() as int);
        assert(h(basis_flip(e, z)) == turn(factor(e, z), f(z)));
    }
    assert(linked(g, u, t));
}

proof fn direct(f: Ket, a: QubitId, c: PauliString, n: int, v: bool)
    requires fresh(f, n, a.0 as int), admissible(c, n), separate(c.paulis@, a.0 as int),
    ensures ({
        let h = clean(f, circuit(c.paulis@), a);
        let g = projected(operator(c, n), f, v);
        let bit = v != (c.phase is MinusOne);
        &&& projector::equal(g, branch_ket(h, a, bit), n)
        &&& fresh(g, n, a.0 as int)
    }),
{
    let t = c.paulis@;
    let p = observable(t, n);
    let i = a.0 as int;
    let d = c.phase is MinusOne;
    let bit = v != d;
    let h = clean(f, circuit(t), a);
    let g = projected(operator(c, n), f, v);
    control::leaves_wire(t, n, i, 0);
    projector::sign_swap(p, f, d);
    assert(projected(projector::negate_label(p, d), f, v) == projected(p, f, bit));
    assert forall|x: Bits| x.len() == n implies
        #[trigger] g(x) == branch_ket(h, a, bit)(x) && (x[i] ==> g(x) == zero()) by {
        sliced(h, a, bit, x);
        if x[i] {
            assert(basis_flip(p, x)[i]);
            assert(f(basis_flip(p, x)) == zero());
        } else {
            ideal(f, t, a, x.update(i, bit));
            local::twice(x, i);
            if bit { assert(x.update(i, bit) =~= toggle(x, i)); }
            else { assert(x.update(i, bit) =~= x); }
        }
    }
}

// Reference instrument indexed only by the observed (signed, noisy)
// result. Neither the effective mask nor an ideal outcome occurs here.
pub(super) open spec fn noisy(h: Ket, a: QubitId, c: PauliString, b: SyndromeFaults, report: bool) -> Ket {
    let raw = (report != b.readout_flip) != (c.phase is MinusOne);
    branch_ket(physical(h, circuit(c.paulis@), a, b), a, raw)
}

pub(super) proof fn check(f: Ket, h: Ket, p: Label, a: QubitId, c: PauliString, b: SyndromeFaults, v: bool)
    requires related(f, h, p), fresh(f, p.len() as int, a.0 as int),
        admissible(c, p.len() as int), separate(c.paulis@, a.0 as int),
        well_formed(b, circuit(c.paulis@), p.len() as int),
    ensures ({
        let e = at_read(p, a, c, b);
        let g = projected(operator(c, p.len() as int), f, v);
        let report = v != (e[a.0 as int].x != b.readout_flip);
        let y = noisy(h, a, c, b, report);
        &&& discard(e, a).len() == p.len()
        &&& discard(e, a)[a.0 as int] == empty()
        &&& fresh(g, p.len() as int, a.0 as int)
        &&& related(g, y, discard(e, a))
        &&& norm(g, p.len() as int) == norm(y, p.len() as int)
    }),
{
    let n = p.len() as int;
    let w = circuit(c.paulis@);
    let e = at_read(p, a, c, b);
    let i = a.0 as int;
    let bit = v != (c.phase is MinusOne);
    safe_check(c.paulis@, a, n);
    transport::circuit_faults(f, h, p, w, a, b);
    remove(clean(f, w, a), physical(h, w, a, b), e, a, bit);
    direct(f, a, c, n, v);
    let g = projected(operator(c, n), f, v);
    let u = branch_ket(clean(f, w, a), a, bit);
    let y = branch_ket(physical(h, w, a, b), a, bit != e[i].x);
    let q = discard(e, a);
    let d = choose|d: Phase| #[trigger] linked(u, y, (q, d));
    assert(linked(g, y, (q, d)));
    weight_eq(g, y, q);
}
} // verus!
