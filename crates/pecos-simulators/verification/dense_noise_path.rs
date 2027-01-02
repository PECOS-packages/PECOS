// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Compose the two instruments for arbitrary records. Corrections occur
//! before each row and may be nontrivial even when the row is empty.
use super::*;

verus! {

pub(super) open spec fn toggle_row(r: Log, s: Bits) -> Log {
    Seq::new(r.len(), |j:int| relabel(r[j], s[j]))
}

pub(super) open spec fn toggle_rows(r: Rounds, s: Seq<Bits>) -> Rounds {
    Seq::new(r.len(), |j:int| toggle_row(r[j], s[j]))
}

pub(super) open spec fn shaped(r: Rounds, width: int) -> bool {
    forall|i: int| 0 <= i < r.len() ==> (#[trigger] r[i]).len() == width
}

// A report selects the corresponding physical branch of the noisy
// circuit. No ideal ket, ideal result or correction of the report is input.
pub(super) open spec fn noisy_row(h: Ket, a: QubitId, c: Checks, b: Seq<SyndromeFaults>, r: Log) -> Ket
    decreases r.len(),
{
    if r.len() == 0 { h } else {
        let k = r.len()-1;
        readout::noisy(noisy_row(h, a, c, b, r.drop_last()), a, c[k], b[k], r.last().outcome)
    }
}

pub(super) open spec fn noisy_run(f: Ket, a: QubitId, c: Checks, d: Checks, z: Faults, r: Rounds) -> Ket
    decreases r.len(),
{
    if r.len() == 0 { f } else {
        let prev = noisy_run(f, a, c, d, z, r.drop_last());
        noisy_row(corrected_input(prev, d[r.len()-1]), a, c, z[r.len()-1]@, r.last())
    }
}

// Each reported bit, including its determinism flag, must predict
// the physical weight of *either* next outcome at the observed prefix.
pub(super) open spec fn probabilities(h: Ket, n: int, a: QubitId, c: Checks, b: Seq<SyndromeFaults>, r: Log) -> bool
    decreases r.len(),
{
    if r.len() == 0 { true } else {
        let prev = r.drop_last();
        let k = r.len()-1;
        let y = noisy_row(h, a, c, b, prev);
        &&& probabilities(h, n, a, c, b, prev)
        &&& norm(y, n) > 0real
        &&& forall|v:bool| #[trigger] norm(readout::noisy(y, a, c[k], b[k], v), n)/norm(y, n)
            == probability(r.last(), v)
    }
}

pub(super) open spec fn conditionals(f: Ket, n: int, a: QubitId, c: Checks, d: Checks, z: Faults, r: Rounds) -> bool
    decreases r.len(),
{
    if r.len() == 0 { true } else {
        let prev = r.drop_last();
        let k = r.len()-1;
        let h = noisy_run(f, a, c, d, z, prev);
        conditionals(f, n, a, c, d, z, prev) &&
            probabilities(corrected_input(h, d[k]), n, a, c, z[k]@, r.last())
    }
}

proof fn checks(f: Ket, h: Ket, p: Label, a: QubitId, c: Checks, b: Seq<SyndromeFaults>, r: Log)
    requires
        related(f, h, p), fresh(f, p.len() as int, a.0 as int), p[a.0 as int] == empty(),
        accepted(c, p.len() as int), data(c, a.0 as int), valid_row(c, b, p.len() as int),
        r.len() <= c.len(),
    ensures ({
        let (q, s) = row(p, a, c, b, r.len() as int);
        let g = posterior(f, c, p.len() as int, r);
        let y = noisy_row(h, a, c, b, toggle_row(r, s));
        &&& q.len() == p.len() && s.len() == r.len() && q[a.0 as int] == empty()
        &&& fresh(g, p.len() as int, a.0 as int)
        &&& related(g, y, q)
        &&& norm(g, p.len() as int) == norm(y, p.len() as int)
        &&& norm(f, p.len() as int) > 0real && conditional(f, c, p.len() as int, r) ==>
            probabilities(h, p.len() as int, a, c, b, toggle_row(r, s))
    }),
    decreases r.len(),
{
    let n = p.len() as int;
    if r.len() == 0 { weight_eq(f, h, p); }
    else {
        let prev = r.drop_last();
        let k = r.len()-1;
        checks(f, h, p, a, c, b, prev);
        let (q, s) = row(p, a, c, b, k);
        let g = posterior(f, c, n, prev);
        let y = noisy_row(h, a, c, b, toggle_row(prev, s));
        readout::check(g, y, q, a, c[k], b[k], r.last().outcome);
        let log = toggle_row(r, row(p, a, c, b, k+1).1);
        assert(log.drop_last() =~= toggle_row(prev, s));
        if norm(f, n) > 0real && conditional(f, c, n, r) {
            repeat::positive(f, c, n, prev);
            let e = at_read(q, a, c[k], b[k]);
            let flip = e[a.0 as int].x != b[k].readout_flip;
            assert forall|v:bool| #[trigger] norm(readout::noisy(y, a, c[k], b[k], v), n)/norm(y, n)
                == probability(log.last(), v) by {
                readout::check(g, y, q, a, c[k], b[k], v != flip);
                assert(norm(projected(operator(c[k], n), g, v != flip), n)/norm(g, n)
                    == probability(r.last(), v != flip));
            }
        }
    }
}

// Stronger than equality in distribution. For each full or partial
// history of rounds, including impossible records, the two branch kets
// have the same squared norm. One Pauli relates all their amplitudes.
pub(super) proof fn reduce(f: Ket, n: int, a: QubitId, c: Checks, d: Checks, z: Faults, r: Rounds)
    requires
        fresh(f, n, a.0 as int), inputs(c, d, n, a.0 as int), ready_noise(c, z, n, a),
        shaped(r, c.len() as int), r.len() <= z.len() == d.len(),
    ensures ({
        let (p, s) = track(n, a, c, z, r.len() as int);
        let g = state_after(f, n, c, d, r);
        let reports = toggle_rows(r, s);
        let y = noisy_run(f, a, c, d, z, reports);
        &&& p.len() == n && p[a.0 as int] == empty() && s.len() == r.len()
        &&& forall|i:int| 0 <= i < s.len() ==> (#[trigger] s[i]).len() == c.len()
        &&& fresh(g, n, a.0 as int)
        &&& related(g, y, p)
        &&& norm(g, n) == norm(y, n)
        &&& toggle_rows(reports, s) == r
        &&& forall|tape: Words, left: Words| #[trigger] path(f, n, c, d, r, tape, left) ==>
            conditionals(f, n, a, c, d, z, reports)
    }),
    decreases r.len(),
{
    let (p, s) = track(n, a, c, z, r.len() as int);
    let reports = toggle_rows(r, s);
    if r.len() == 0 {
        transport::initial(f, n);
    } else {
        let k = r.len()-1;
        let prev = r.drop_last();
        assert forall|i:int| 0 <= i < prev.len() implies (#[trigger] prev[i]).len() == c.len() by {
            assert(prev[i] == r[i]);
        }
        reduce(f, n, a, c, d, z, prev);
        let (q, v) = track(n, a, c, z, k);
        let g = state_after(f, n, c, d, prev);
        let h = noisy_run(f, a, c, d, z, toggle_rows(prev, v));
        let t = d[k].paulis@;
        untouched(t, n, a.0 as int, g, t.len() as int);
        transport::correction(g, h, q, t, t.len() as int);
        assert(r.last() == r[k]);
        checks(corrected_input(g, d[k]), corrected_input(h, d[k]), q, a, c, z[k]@, r.last());
        assert(reports.drop_last() =~= toggle_rows(prev, v));
        assert forall|tape: Words, left: Words| #[trigger] path(f, n, c, d, r, tape, left) implies
            conditionals(f, n, a, c, d, z, reports) by {
            let mid = choose|mid: Words| path(f, n, c, d, prev, tape, mid)
                && #[trigger] sampled(mid, left, unsigned(c, r.last()));
            assert(path(f, n, c, d, prev, tape, mid));
        }
        assert forall|i:int| 0 <= i < s.len() implies (#[trigger] s[i]).len() == c.len() by {
            if i < k { assert(s[i] == v[i]); }
        }
    }
    assert(toggle_rows(reports, s) =~= r) by {
        assert forall|i:int| 0 <= i < r.len() implies #[trigger] toggle_rows(reports, s)[i] == r[i] by {
            assert(toggle_row(reports[i], s[i]) =~= r[i]);
        }
    }
}

pub(super) proof fn dimensions(f: Ket, n: int, c: Checks, d: Checks, r: Rounds, tape: Words, left: Words)
    requires path(f, n, c, d, r, tape, left),
    ensures shaped(r, c.len() as int),
    decreases r.len(),
{
    if r.len() > 0 {
        let prev = r.drop_last();
        let mid = choose|mid: Words| path(f, n, c, d, prev, tape, mid)
            && #[trigger] sampled(mid, left, unsigned(c, r.last()));
        dimensions(f, n, c, d, prev, tape, mid);
        assert forall|i:int| 0 <= i < r.len() implies (#[trigger] r[i]).len() == c.len() by {
            if i < prev.len() { assert(prev[i] == r[i]); }
        }
    }
}
} // verus!
