// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Construct a nonzero common +1 eigenket. Add one stabilizer at a
//! time. If I+S annihilates the current vector, its paired destabilizer
//! changes that eigenvalue while preserving all earlier ones.
use super::*;

verus! {

pub(super) open spec fn apply(p: Signed, f: Ket) -> Ket {
    |x: Bits| turn(factor(p, flip(p, x)), f(flip(p, x)))
}

pub(super) open spec fn add(a: C, b: C) -> C { (a.0 + b.0, a.1 + b.1) }

pub(super) open spec fn grow(p: Signed, f: Ket) -> Ket {
    |x: Bits| add(f(x), apply(p, f)(x))
}

pub(super) proof fn permute(p: Signed, f: Ket, x: Bits)
    requires x.len() == p.0.len(),
    ensures flip(p, flip(p, x)) == x, apply(p, f)(flip(p, x)) == turn(factor(p, x), f(x)),
        f(x) != zero() ==> apply(p, f)(flip(p, x)) != zero(),
{
    assert(flip(p, flip(p, x)) =~= x);
}

proof fn distribute(z: Phase, c: C, d: C)
    ensures turn(z, add(c, d)) == add(turn(z, c), turn(z, d)),
{}

pub(super) proof fn crossing(a: Label, b: Label, k: int)
    requires 0 <= k <= a.len() == b.len(),
    ensures
        pair(a, b, k) == (crosses(a, b, k) != crosses(b, a, k)),
        crosses(a, a, k) == overlap(a, k),
    decreases k,
{
    if k > 0 { crossing(a, b, k-1); }
}

pub(super) proof fn involution(p: Signed, f: Ket)
    requires p.1.1 == overlap(p.0, p.0.len() as int),
    ensures fixes(grow(p, f), p),
{
    let n = p.0.len() as int;
    crossing(p.0, p.0, n);
    assert(multiply(p, p) == z_at(n, n, false)) by {
        assert(multiply(p, p).0 =~= target(n, n));
    }
    assert forall|x: Bits| x.len() == n implies #[trigger] eigen(grow(p, f), p, x) by {
        permute(p, f, x);
        let y = flip(p, x);
        ket::action(p, p, y);
        ket::diagonal(n, n, false, y, n);
        ket::turns(factor(p, x), factor(p, y), f(y));
        distribute(factor(p, x), f(x), apply(p, f)(x));
    }
}

// When P and R anticommute, P carries the -1 eigenspace of R to
// the +1 eigenspace. Otherwise it preserves the +1 eigenspace.
proof fn transport(p: Signed, r: Signed, f: Ket, anti: bool)
    requires
        p.0.len() == r.0.len(), pair(p.0, r.0, p.0.len() as int) == anti,
        !anti ==> fixes(f, r),
        anti ==> forall|x: Bits| x.len() == r.0.len() ==> #[trigger] grow(r, f)(x) == zero(),
    ensures fixes(apply(p, f), r),
{
    let n = p.0.len() as int;
    crossing(p.0, r.0, n);
    assert(multiply(p, r).0 =~= multiply(r, p).0);
    assert forall|y: Bits| y.len() == n implies #[trigger] eigen(apply(p, f), r, y) by {
        let x = flip(p, y);
        permute(p, f, y);
        permute(p, f, x);
        permute(p, f, flip(r, x));
        ket::action(p, r, x);
        ket::action(r, p, x);
        assert(flip(p, flip(r, x)) == flip(r, y)) by {
            assert(flip(p, flip(r, x)) =~= flip(r, y));
        }
        assert(parity(multiply(p, r), x, n) == parity(multiply(r, p), x, n)) by {
            ket::signs(p, r, x, n);
            ket::signs(r, p, x, n);
        }
        ket::turns(factor(p, flip(r, x)), factor(r, x), f(x));
        ket::turns(factor(r, y), factor(p, x), f(x));
        if anti {
            permute(r, f, x);
            assert(grow(r, f)(flip(r, x)) == zero());
        } else { assert(eigen(f, r, x)); }
    }
}

proof fn keeps(p: Signed, r: Signed, f: Ket)
    requires fixes(f, r), p.0.len() == r.0.len(), !pair(p.0, r.0, p.0.len() as int),
    ensures fixes(grow(p, f), r), fixes(apply(p, f), r),
{
    transport(p, r, f, false);
    assert forall|x: Bits| x.len() == r.0.len() implies #[trigger] eigen(grow(p, f), r, x) by {
        assert(eigen(f, r, x));
        assert(eigen(apply(p, f), r, x));
        distribute(factor(r, x), f(x), apply(p, f)(x));
    }
}


spec fn witness(a: State, k: int, f: Ket) -> bool {
    stabilized(a, f, k) && exists|x: Bits| x.len() == a.n && #[trigger] f(x) != zero()
}

proof fn build(a: State, k: int) -> (f: Ket)
    requires sound(a), 0 <= k <= a.n,
    ensures witness(a, k, f),
    decreases k,
{
    if k == 0 {
        let g = |_: Bits| (1real, 0real);
        let x = Seq::new(a.n as nat, |_: int| false);
        assert(g(x) != zero());
        g
    } else {
        let i = k-1;
        let g = build(a, i);
        let s = generator(a, i, false);
        let d = generator(a, i, true);
        assert(s.1.1 == overlap(s.0, a.n));
        involution(s, g);
        if exists|x: Bits| x.len() == a.n && #[trigger] grow(s, g)(x) != zero() {
            assert forall|j: int| 0 <= j < k implies
                #[trigger] fixes(grow(s, g), generator(a, j, false)) by {
                if j < i { keeps(s, generator(a, j, false), g); }
            }
            grow(s, g)
        } else {
            let x = choose|x: Bits| x.len() == a.n && #[trigger] g(x) != zero();
            permute(d, g, x);
            transport(d, s, g, true);
            assert forall|j: int| 0 <= j < k implies
                #[trigger] fixes(apply(d, g), generator(a, j, false)) by {
                if j < i { keeps(d, generator(a, j, false), g); }
            }
            apply(d, g)
        }
    }
}

pub(super) proof fn exists_ket(a: State) -> (f: Ket)
    requires sound(a),
    ensures represents(a, f),
{
    let g = build(a, a.n);
    let x = choose|x: Bits| x.len() == a.n && #[trigger] g(x) != zero();
    mass::positive(g, a.n, seq![]);
    assert(x.take(0) =~= seq![]);
    g
}

} // verus!
