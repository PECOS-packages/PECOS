// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Public joint law and conditional density, including preparations.
//! Quantify over any family of the structural histories returned by run.
//! witness::complete supplies such a family for any ready simulator.
//! Only high bits matter. The remaining word bits can vary arbitrarily.
use super::*;
use end_to_end::{Circuit, Run, predict, recorded_run, script};
use distribution::{Reward, Statistic, average, bounds, budget, distribution, ext, ideal, observe};

#[path = "dense_experiment.rs"]
mod witness;

verus! {

type Runs = spec_fn(Bits) -> Run;
type Event = spec_fn(Log) -> bool;
type Component = spec_fn(C) -> real;

spec fn experiment(c: Circuit, n: int, input: Ket, k: int, runs: Runs) -> bool {
    &&& n > 0 && commands::supported(c) && k >= budget(script(c))
    &&& forall|t: Bits| t.len() == k ==> recorded_run(c, n, input, t, #[trigger] runs(t))
}

// Joint outcome strings, arbitrary marginals, or the whole space.
// The determinism flags may also be included in the event.
spec fn actual(runs: Runs, event: Event, x: Bits, y: Bits, part: Component) -> Statistic {
    |t: Bits| if event(runs(t).results) {
        part(post::density(runs(t).frames.last().a, x, y))
    } else { 0real }
}

spec fn reference(n: int, event: Event, x: Bits, y: Bits, part: Component) -> Reward {
    |b: Branch| if event(b.reported) { part(post::rho(b.ket, n, x, y)) } else { 0real }
}

spec fn expectation(p: Script, n: int, input: Ket, r: Reward) -> real {
    ideal(p, n, start(input, seq![]).state, r) / norm(input, n)
}

#[verifier::nonlinear]
proof fn normalize(d: real, a: real, b: real)
    requires d > 0real, d*a == b,
    ensures a == b/d,
{}

proof fn average_law(c: Circuit, n: int, input: Ket, k: int, runs: Runs, event: Event, x: Bits, y: Bits, part: Component)
    requires experiment(c, n, input, k, runs), x.len() == y.len() == n,
    ensures
        average(k, actual(runs, event, x, y, part)) ==
            expectation(script(c), n, input, reference(n, event, x, y, part)),
{
    let p = script(c);
    let r = reference(n, event, x, y, part);
    let f = actual(runs, event, x, y, part);
    let g = observe(p, n, start(input, seq![]).state, r);
    let z = Seq::new(k as nat, |_: int| false);
    predict(c, n, input, z, runs(z));
    assert forall|t: Bits| t.len() == k implies
        #[trigger] certified(p, n, Cursor { state: start(input, seq![]).state, bits: t }) by {
        predict(c, n, input, t, runs(t));
    }
    assert forall|t: Bits| t.len() == k implies #[trigger] f(t) == #[trigger] g(t) by {
        predict(c, n, input, t, runs(t));
        let b = execute(p, n, start(input, t)).state;
        assert(post::density(runs(t).frames.last().a, x, y) == post::rho(b.ket, n, x, y));
    }
    ext(k, f, g);
    let b = start(input, seq![]).state;
    distribution(p, n, b, k, r);
    normalize(norm(input, n), average(k, g), ideal(p, n, b, r));
}

spec fn one() -> Component { |_: C| 1real }
spec fn re() -> Component { |z: C| z.0 }
spec fn im() -> Component { |z: C| z.1 }

spec fn frequency(k: int, runs: Runs, event: Event) -> real {
    average(k, |t: Bits| if event(runs(t).results) { 1real } else { 0real })
}

spec fn joint(c: Circuit, n: int, input: Ket, event: Event) -> real {
    expectation(script(c), n, input, |b: Branch| if event(b.reported) { 1real } else { 0real })
}

// Each contributing leaf is weighted by its squared norm, including
// every hidden preparation outcome compatible with the public event.
spec fn conditional(c: Circuit, n: int, input: Ket, event: Event, x: Bits, y: Bits) -> C {
    let p = script(c);
    post::divide((
        expectation(p, n, input, reference(n, event, x, y, re())),
        expectation(p, n, input, reference(n, event, x, y, im()))
    ), joint(c, n, input, event))
}

spec fn ensemble(k: int, runs: Runs, event: Event, x: Bits, y: Bits) -> C {
    post::divide((
        average(k, actual(runs, event, x, y, re())),
        average(k, actual(runs, event, x, y, im()))
    ), frequency(k, runs, event))
}

spec fn agrees(c: Circuit, n: int, input: Ket, k: int, runs: Runs, event: Event) -> bool {
    &&& frequency(k, runs, event) == joint(c, n, input, event)
    &&& 0real <= joint(c, n, input, event) <= 1real
    &&& joint(c, n, input, |_: Log| true) == 1real
    &&& joint(c, n, input, event) > 0real ==> forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
        #[trigger] ensemble(k, runs, event, x, y) == conditional(c, n, input, event, x, y)
}

proof fn joint_law(c: Circuit, n: int, input: Ket, k: int, runs: Runs, event: Event)
    requires experiment(c, n, input, k, runs),
    ensures agrees(c, n, input, k, runs, event),
{
    let x = Seq::new(n as nat, |_: int| false);
    let f = |t: Bits| if event(runs(t).results) { 1real } else { 0real };
    let r = |b: Branch| if event(b.reported) { 1real } else { 0real };
    average_law(c, n, input, k, runs, event, x, x, one());
    assert(actual(runs, event, x, x, one()) =~= f);
    assert(reference(n, event, x, x, one()) =~= r);
    bounds(k, f, 0real, 1real);
    let all = |_: Log| true;
    average_law(c, n, input, k, runs, all, x, x, one());
    bounds(k, actual(runs, all, x, x, one()), 1real, 1real);
    assert(reference(n, all, x, x, one()) =~= (|b: Branch| if all(b.reported) { 1real } else { 0real }));
    if joint(c, n, input, event) > 0real {
        assert forall|u: Bits, v: Bits| u.len() == v.len() == n implies
            #[trigger] ensemble(k, runs, event, u, v) == conditional(c, n, input, event, u, v) by {
            average_law(c, n, input, k, runs, event, u, v, re());
            average_law(c, n, input, k, runs, event, u, v, im());
        }
    }
}

} // verus!
