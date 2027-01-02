// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Transfer a signed Pauli constraint through one basis change.
//! Use the exact row and phase functions of the packed gate proofs.
use super::*;

verus! {

pub(super) open spec fn primitive(q: QubitId, u: Op) -> Gate {
    match u {
        Op::S(dg) => Gate::S(q.0 as int, dg),
        _ => Gate::H(seq![q]),
    }
}

pub(super) open spec fn moved(p: Signed, q: QubitId, u: Op) -> Signed {
    step(Effect::Unitary(primitive(q, u)), p)
}

spec fn new_site(s: Site, u: Op) -> Site {
    if u is H { Site { x: s.z, z: s.x } }
    else { Site { x: s.x, z: s.z != s.x } }
}

// Given the coefficient of p at x, obtain that of U p U† at x.
// The last sign accounts for the change in Z parity at this site.
spec fn updated(r: Phase, x: bool, s: Site, u: Op) -> Phase {
    let z = match u {
        Op::S(dg) => (r.0 != (s.x && (r.1 != dg)), r.1 != s.x),
        _ => (r.0 != (s.x && s.z), r.1),
    };
    (z.0 != (x && (s.z != new_site(s, u).z)), z.1)
}

proof fn local(r: Phase, x: bool, s: Site, u: Op, a: C, b: C)
    requires rotation(u),
    ensures ({
        let v = new_site(s, u);
        let c = turn(r, a);
        let d = turn((r.0 != s.z, r.1), b);
        let swap = s.x != v.x;
        row_value(u, x != v.x, if swap { d } else { c }, if swap { c } else { d })
            == turn(updated(r, x, s, u), row_value(u, x, a, b))
    }),
{
    match u {
        Op::H(dg) => {
            if s.x { if s.z { if x {} } else if x {} }
            else if s.z { if x {} } else if x {}
        },
        Op::S(dg) => { if s.x { if x {} } else if x {} },
        _ => {},
    }
}

proof fn sites(p: Signed, id: QubitId, u: Op)
    requires rotation(u), id.0 < p.0.len(),
    ensures ({
        let q = id.0 as int;
        let t = moved(p, id, u);
        &&& t.0.len() == p.0.len()
        &&& t.0[q] == new_site(p.0[q], u)
        &&& forall|j: int| 0 <= j < p.0.len() && j != q ==> #[trigger] t.0[j] == p.0[j]
    }),
{
    reveal_with_fuel(hadamard::odd, 2);
}

proof fn parity_at(p: Signed, id: QubitId, u: Op, x: Bits, k: int)
    requires rotation(u), id.0 < p.0.len() == x.len(), 0 <= k <= x.len(),
    ensures ({
        let t = moved(p, id, u);
        let q = id.0 as int;
        &&& parity(p, toggle(x, q), k) == (parity(p, x, k) != (q < k && p.0[q].z))
        &&& parity(t, x, k) == (parity(p, x, k) != (q < k && x[q] && (p.0[q].z != t.0[q].z)))
    }),
    decreases k,
{
    if k > 0 {
        parity_at(p, id, u, x, k-1);
        sites(p, id, u);
        let q = id.0 as int;
        if k-1 == q { local::twice(x, q); }
        else {
            assert(toggle(x, q)[k-1] == x[k-1]);
            assert(moved(p, id, u).0[k-1] == p.0[k-1]);
        }
    }
}

// Intertwine on arbitrary input amplitudes. The stabilizer case below
// follows by specializing P f to f.
pub(super) proof fn intertwine(f: Ket, h: Ket, p: Signed, id: QubitId, u: Op, x: Bits)
    requires rotation(u), id.0 < p.0.len() == x.len(),
        h(flip(p,x)) == turn(factor(p,x),f(x)),
        ({
            let v = toggle(x,id.0 as int);
            h(flip(p,v)) == turn(factor(p,v),f(v))
        }),
    ensures on(h,id.0 as int,u)(flip(moved(p,id,u),x)) ==
        turn(factor(moved(p,id,u),x),on(f,id.0 as int,u)(x)),
{
    hide(row_value);
    reveal_with_fuel(y_count, 2);
    let q = id.0 as int;
    let t = moved(p, id, u);
    let s = p.0[q];
    let y = flip(t, x);
    let v = toggle(x, q);
    sites(p, id, u);
    local::twice(x, q);
    parity_at(p, id, u, x, x.len() as int);
    let r = factor(p, x);
    assert(factor(t, x) == updated(r, x[q], s, u));
    assert(factor(p, v) == (r.0 != s.z, r.1));
    assert(y[q] == (x[q] != t.0[q].x));
    if s.x != t.0[q].x {
        assert(y =~= flip(p, v));
        assert(toggle(y, q) =~= flip(p, x));
    } else {
        assert(y =~= flip(p, x));
        assert(toggle(y, q) =~= flip(p, v));
    }
    local(r, x[q], s, u, f(x), f(v));
}

pub(super) proof fn transfer(f: Ket, p: Signed, id: QubitId, u: Op)
    requires rotation(u), id.0 < p.0.len(), fixes(f, p),
    ensures fixes(on(f, id.0 as int, u), moved(p, id, u)),
{
    sites(p, id, u);
    assert forall|x: Bits| x.len() == p.0.len() implies
        #[trigger] eigen(on(f, id.0 as int, u), moved(p, id, u), x) by {
        local::twice(x,id.0 as int);
        assert(eigen(f,p,x) && eigen(f,p,toggle(x,id.0 as int)));
        intertwine(f, f, p, id, u, x);
    }
}

} // verus!
