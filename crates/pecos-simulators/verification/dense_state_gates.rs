// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Zero initialization and Clifford gates on unnormalized vectors.
use super::*;

verus! {

proof fn vacuum(x: Bits, n: int)
    requires x.len() <= n,
    ensures sum(ground(), n, x) == square(ground()(x)),
    decreases n-x.len(),
{
    if x.len() < n {
        vacuum(x.push(false), n);
        vacuum(x.push(true), n);
        assert(x.push(true)[x.len() as int]);
        assert(ground()(x.push(true)) == zero());
        assert(ground()(x.push(false)) == ground()(x)) by {
            if ground()(x) != zero() {
                assert forall|j: int| 0 <= j < x.len()+1 implies !#[trigger] x.push(false)[j] by {
                    if j < x.len() { assert(!x[j]); }
                }
            } else if ground()(x.push(false)) != zero() {
                assert forall|j: int| 0 <= j < x.len() implies !#[trigger] x[j] by {
                    assert(!x.push(false)[j]);
                }
            }
        }
        assert(0real*0real == 0real) by (nonlinear_arith);
    }
}

pub(super) proof fn reset(f: Frame)
    requires initial::initial(f.a, f.r, f.d), 0 < f.a.n,
    ensures represents(f.a, ground()), norm(ground(), f.a.n) == 1real,
{
    let n = f.a.n;
    vacuum(seq![], n);
    assert(ground()(seq![]) == (1real, 0real));
    assert(1real*1real + 0real*0real == 1real) by (nonlinear_arith);
    assert forall|i: int| 0 <= i < n implies
        #[trigger] fixes(ground(), generator(f.a, i, false)) by {
        assert(row(tableau(f.a), i, false) == initial::basis(n, i, false));
        assert(initial::basis(n, i, false) =~= target(n, i));
        let p = z_at(n, i, false);
        assert(generator(f.a, i, false) == p);
        assert forall|x: Bits| x.len() == n implies #[trigger] eigen(ground(), p, x) by {
            ket::diagonal(n, i, false, x, n);
            if x[i] { assert(ground()(x) == zero()); }
        }
    }
}

proof fn cx_row(f: Ket, p: Signed, ps: Seq<Pair>, k: int)
    requires batch::in_range(ps, p.0.len() as int), 0 <= k <= ps.len(), fixes(f, p),
    ensures
        fixes(cxs(f, ps, k), (batch::actions(p.0, ps, k), p.1)),
        batch::actions(p.0, ps, k).len() == p.0.len(),
        norm(cxs(f, ps, k), p.0.len() as int) == norm(f, p.0.len() as int),
    decreases k,
{
    if k > 0 {
        cx_row(f, p, ps, k-1);
        let r = (batch::actions(p.0, ps, k-1), p.1);
        let g = batch::gate(ps, k-1);
        assert(legal(g, p.0.len() as int));
        assert(!odd_change(g, r.0, p.0.len() as int));
        mono::transfer(cxs(f, ps, k-1), g, r);
        mono::preserve(cxs(f, ps, k-1), p.0.len() as int, g);
    }
}

proof fn row_step(a: State, b: Frame, i: int, f: Ket)
    requires
        0 <= i < a.n, transition(a, b), unit(b.effect), fixes(f, generator(a, i, false)),
    ensures
        fixes(advance(f, b.effect), generator(b.a, i, false)),
        norm(advance(f, b.effect), a.n) == norm(f, a.n),
{
    let p = generator(a, i, false);
    let r = generator(b.a, i, false);
    match b.effect {
        Effect::Unitary(g) => {
            assert(row(tableau(b.a), i, false) == act(g, p.0));
            assert(phase(group(b.a, false), i) == signed(g, p.0, p.1));
            if let Gate::H(qs) = g {
                history::h_row(f, p, qs, false);
                layers::norm_layer(f, qs, a.n, Op::H(false));
            } else {
                mono::transfer(f, g, p);
                mono::preserve(f, a.n, g);
            }
        },
        Effect::Cx(ps) => {
            let k = ps.len() as int;
            assert(batch::paired_run(a, b.a, b.r, b.d, ps, k));
            assert(row(tableau(b.a), i, false) == batch::actions(p.0, ps, k));
            assert(phase(group(b.a, false), i) == p.1);
            cx_row(f, p, ps, k);
        },
        _ => {},
    }
}

pub(super) proof fn gate_step(a: State, b: Frame, f: Ket)
    requires sound(a), represents(a, f), transition(a, b), unit(b.effect),
    ensures
        b.a.n == a.n, sound(b.a), represents(b.a, advance(f, b.effect)),
        norm(advance(f, b.effect), a.n) == norm(f, a.n),
{
    row_step(a, b, 0, f);
    assert forall|i: int| 0 <= i < a.n implies
        #[trigger] fixes(advance(f, b.effect), generator(b.a, i, false)) by {
        row_step(a, b, i, f);
    }
}

} // verus!
