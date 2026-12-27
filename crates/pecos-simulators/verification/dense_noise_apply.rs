// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Connecting the residual data Pauli to the dual-layout sign updates.
use super::*;
include!(env!("PECOS_NOISY"));

verus! {

spec fn partial(p: Label, k: int) -> Label {
    Seq::new(p.len(), |i:int| if i < k { p[i] } else { empty() })
}

spec fn image(s: State, f: Ket, p: Label) -> bool {
    exists|g: Ket| #[trigger] represents(s, g) && related(f, g, p)
}

proof fn begin_image(s: State, f: Ket, p: Label)
    requires p.len() == s.n, represents(s, f),
    ensures image(s, f, partial(p, 0)),
{
    transport::initial(f, s.n);
    assert(partial(p, 0) =~= target(s.n, s.n));
}

proof fn progress(s: State, t: Frame, f: Ket, p: Label, q: usize, axis: Pauli)
    requires
        q < s.n == p.len(), image(s, f, partial(p, q as int)),
        (axis is X || axis is Y) == p[q as int].x, (axis is Z || axis is Y) == p[q as int].z,
        axis is I ==> t.a == s,
        !(axis is I) ==> (sound(s) && result(transport::fault((axis, QubitId(q))), s, t.a, t.r, t.d)),
    ensures image(t.a, f, partial(p, q as int + 1)),
{
    let u = partial(p, q as int);
    let v = partial(p, q as int + 1);
    let r = (axis, QubitId(q));
    if axis is I {
        assert(u =~= v);
    } else {
        let g = choose|g: Ket| #[trigger] represents(s, g) && related(f, g, u);
        let op = transport::fault(r);
        gates::gate_step(s, Frame { effect: Effect::Unitary(op), ..t }, g);
        transport::one_fault(f, g, u, r);
        assert(insert(u, r) =~= v);
        assert(represents(t.a, apply(g, op)));
    }
}

proof fn offset(p: Label, d: Phase, e: Phase, x: Bits, k: int)
    requires 0 <= k <= p.len() == x.len(),
    ensures parity((p, d), x, k) == parity((p, e), x, k),
    decreases k,
{
    if k > 0 { offset(p, d, e, x, k-1); }
}

// The compiler discards phases. Any two lifts of its label differ by
// one constant on the whole vector, including entangled spectators.
proof fn lifts(f: Ket, g: Ket, h: Ket, p: Label, d: Phase, e: Phase, x: Bits)
    requires linked(f, g, (p, d)), linked(f, h, (p, e)), x.len() == p.len(),
    ensures h(x) == turn(compose(e, (d.0 != d.1, d.1)), g(x)),
{
    let y = basis_flip((p, d), x);
    exist::permute((p, d), f, x);
    assert(basis_flip((p, e), y) =~= x);
    assert(g(x) == turn(factor((p, d), y), f(y)));
    assert(h(x) == turn(factor((p, e), y), f(y)));
    offset(p, d, e, y, y.len() as int);
    ket::turns(compose(e, (d.0 != d.1, d.1)), factor((p, d), y), f(y));
}

proof fn realize(s: State, f: Ket, h: Ket, p: Label)
    requires sound(s), p.len() == s.n, image(s, f, p), related(f, h, p),
    ensures represents(s, h),
{
    let g = choose|g: Ket| #[trigger] represents(s, g) && related(f, g, p);
    let d = choose|d: Phase| #[trigger] linked(f, g, (p, d));
    let e = choose|e: Phase| #[trigger] linked(f, h, (p, e));
    let z = compose(e, (d.0 != d.1, d.1));
    weight_eq(f, g, p);
    weight_eq(f, h, p);
    assert forall|j:int| 0 <= j < s.n implies #[trigger] fixes(h, generator(s, j, false)) by {
        let u = generator(s, j, false);
        assert(fixes(g, u));
        assert forall|x:Bits| x.len() == u.0.len() implies #[trigger] eigen(h, u, x) by {
            let y = basis_flip(u, x);
            assert(eigen(g, u, x));
            lifts(f, g, h, p, d, e, x);
            lifts(f, g, h, p, d, e, y);
            ket::turns(factor(u, x), z, g(x));
            ket::turns(z, factor(u, x), g(x));
        }
    }
}


proof fn row_weight(r: Log, s: Bits, k: int)
    requires 0 <= k <= r.len() == s.len(),
    ensures sample::likelihood(histories::toggle_row(r, s), k) == sample::likelihood(r, k),
    decreases k,
{
    if k > 0 { row_weight(r, s, k-1); }
}

proof fn same_weight(r: Rounds, s: Seq<Bits>)
    requires r.len() == s.len(),
        forall|i:int| 0 <= i < r.len() ==> (#[trigger] r[i]).len() == s[i].len(),
    ensures weight(histories::toggle_rows(r, s)) == weight(r),
    decreases r.len(),
{
    if r.len() > 0 {
        let v = histories::toggle_rows(r, s);
        assert forall|i:int| 0 <= i < r.drop_last().len() implies
            (#[trigger] r.drop_last()[i]).len() == s.drop_last()[i].len() by { assert(r.drop_last()[i] == r[i]); }
        same_weight(r.drop_last(), s.drop_last());
        assert(v.drop_last() =~= histories::toggle_rows(r.drop_last(), s.drop_last()));
        row_weight(r.last(), s.last(), r.last().len() as int);
    }
}

spec fn certified(b: State, f: Ket, a: QubitId, c: Checks, d: Checks, z: Faults, log: Rounds,
    tape: Words, left: Words) -> bool {
    let n = b.n;
    let y = histories::noisy_run(f, a, c, d, z, log);
    let s = track(n, a, c, z, z.len() as int).1;
    &&& log.len() == d.len() && histories::shaped(log, c.len() as int)
    &&& path(f, n, c, d, histories::toggle_rows(log, s), tape, left)
    &&& histories::conditionals(f, n, a, c, d, z, log)
    &&& norm(y, n)/norm(f, n) == weight(log)
    &&& represents(b, y) && fresh(y, n, a.0 as int)
    &&& forall|x:Bits, u:Bits| x.len() == u.len() == n ==>
        #[trigger] post::density(b, x, u) == post::rho(y, n, x, u)
}

proof fn finish_run(b: State, f: Ket, a: QubitId, c: Checks, d: Checks, z: Faults, r: Rounds,
    tape: Words, left: Words)
    requires
        sound(b), fresh(f, b.n, a.0 as int), inputs(c, d, b.n, a.0 as int), ready_noise(c, z, b.n, a),
        r.len() == d.len() == z.len(), path(f, b.n, c, d, r, tape, left),
        norm(state_after(f, b.n, c, d, r), b.n)/norm(f, b.n) == weight(r),
        image(b, state_after(f, b.n, c, d, r), track(b.n, a, c, z, z.len() as int).0),
    ensures certified(b, f, a, c, d, z, histories::toggle_rows(r, track(b.n, a, c, z, z.len() as int).1), tape, left),
{
    let n = b.n;
    let (p, s) = track(n, a, c, z, z.len() as int);
    let g = state_after(f, n, c, d, r);
    let reports = histories::toggle_rows(r, s);
    let y = histories::noisy_run(f, a, c, d, z, reports);
    histories::dimensions(f, n, c, d, r, tape, left);
    histories::reduce(f, n, a, c, d, z, r);
    realize(b, g, y, p);
    same_weight(r, s);
    assert forall|x: Bits, u: Bits| x.len() == u.len() == n implies
        #[trigger] post::density(b, x, u) == post::rho(y, n, x, u) by {
        post::well_defined(b, y, x, u);
    }
    let d = choose|d:Phase| #[trigger] linked(g, y, (p, d));
    let e = (p, d);
    assert forall|x:Bits| x.len() == n && x[a.0 as int] implies #[trigger] y(x) == zero() by {
        exist::permute(e, g, x);
        let v = basis_flip(e, x);
        assert(v[a.0 as int]);
        assert(g(v) == zero());
        assert(y(basis_flip(e, v)) == turn(factor(e, v), g(v)));
    }
    assert forall|i:int| 0 <= i < reports.len() implies (#[trigger] reports[i]).len() == c.len() by {
        assert(r[i].len() == c.len());
    }
}

// A difference detector cancels an unknown first eigenvalue. Account
// for a known correction before interpreting a change as a fault.
proof fn detector(b: State, f: Ket, a: QubitId, c: Checks, d: Checks, z: Faults, log: Rounds,
    tape: Words, left: Words, j: int, k: int)
    requires
        fresh(f, b.n, a.0 as int), inputs(c, d, b.n, a.0 as int), ready_noise(c, z, b.n, a),
        d.len() == z.len(), certified(b, f, a, c, d, z, log, tape, left),
        0 <= j < c.len(), 1 <= k < log.len(), repeat::compatible(c, b.n, j),
    ensures ({
        let s = track(b.n, a, c, z, z.len() as int).1;
        let t = d[k].paulis@;
        let correction = repeat::anti(operator(c[j], b.n), t, t.len() as int);
        &&& log[k][j].is_deterministic
        &&& ((log[k][j].outcome != log[k-1][j].outcome) != correction) == (s[k][j] != s[k-1][j])
    }),
{
    let n = b.n;
    let s = track(n, a, c, z, z.len() as int).1;
    let r = histories::toggle_rows(log, s);
    repeat::repeats(f, n, c, d, r, tape, left, j, k);
    histories::dimensions(f, n, c, d, r, tape, left);
    histories::reduce(f, n, a, c, d, z, r);
    assert(log[k].len() == c.len() && log[k-1].len() == c.len());
}
} // verus!
