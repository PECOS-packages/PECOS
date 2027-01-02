// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Public joint law and conditional density, including preparations.
//! Both fixed and adaptive runs use the same normalized Born sum.
//! witness::complete supplies such a family for any ready simulator.
//! Only high bits matter. The remaining word bits can vary arbitrarily.
use super::*;
use end_to_end::{Circuit, Run};
use distribution::{Reward, Statistic, average, bounds, budget, distribution, ext, ideal, observe};

#[path = "dense_experiment.rs"]
mod witness;

verus! {

// The fixed executor supplies structural history windows. The
// adaptive executor directly proves the conditional script contract.
enum Program {
    Fixed(Circuit),
    Adaptive(adaptive::Plan, nat),
}

enum Outcome {
    Fixed(Run),
    Adaptive(Machine, adaptive::AdaptiveResult),
}

type Runs = spec_fn(Bits) -> Outcome;
type Event = spec_fn(Log, Bits) -> bool;
type Component = spec_fn(C) -> real;

spec fn script(c: Program) -> Script {
    match c {
        Program::Fixed(q) => end_to_end::script(q),
        Program::Adaptive(p, _) => adaptive::script(p),
    }
}

spec fn initial(c: Program, f: Ket) -> Branch {
    match c {
        Program::Fixed(_) => start(f, seq![]).state,
        Program::Adaptive(_, width) => adaptive::input(f, width),
    }
}

spec fn results(r: Outcome) -> Log {
    match r {
        Outcome::Fixed(a) => a.results,
        Outcome::Adaptive(_, a) => a.measurements@,
    }
}

spec fn memory(r: Outcome) -> Bits {
    match r {
        Outcome::Fixed(_) => seq![],
        Outcome::Adaptive(_, a) => a.classical_bits@,
    }
}

spec fn state_of(r: Outcome) -> State {
    match r {
        Outcome::Fixed(a) => a.frames.last().a,
        Outcome::Adaptive(a, _) => a.model(),
    }
}

spec fn recorded(c: Program, n: int, f: Ket, t: Bits, r: Outcome) -> bool {
    match (c, r) {
        (Program::Fixed(q), Outcome::Fixed(a)) =>
            commands::supported(q) && end_to_end::recorded_run(q, n, f, t, a),
        (Program::Adaptive(p, width), Outcome::Adaptive(sim, out)) =>
            norm(f, n) > 0real && adaptive::correct(p, n,
                Cursor { state: adaptive::input(f, width), bits: t }, sim, out),
        _ => false,
    }
}

proof fn predict(c: Program, n: int, f: Ket, t: Bits, r: Outcome)
    requires recorded(c, n, f, t, r),
    ensures ({
        let s = Cursor { state: initial(c, f), bits: t };
        let b = execute(script(c), n, s).state;
        &&& norm(f, n) > 0real && certified(script(c), n, s)
        &&& b.reported == results(r) && b.memory == memory(r)
        &&& end_to_end::posterior(state_of(r), b.ket, n)
    }),
{
    if let (Program::Fixed(q), Outcome::Fixed(a)) = (c, r) {
        end_to_end::predict(q, n, f, t, a);
    }
}

spec fn experiment(c: Program, n: int, input: Ket, k: int, runs: Runs) -> bool {
    &&& n > 0 && k >= budget(script(c))
    &&& forall|t: Bits| t.len() == k ==> recorded(c, n, input, t, #[trigger] runs(t))
}

// Joint outcome strings, arbitrary marginals, or the whole space.
// The determinism flags may also be included in the event.
spec fn actual(runs: Runs, event: Event, x: Bits, y: Bits, part: Component) -> Statistic {
    |t: Bits| if event(results(runs(t)), memory(runs(t))) {
        part(post::density(state_of(runs(t)), x, y))
    } else { 0real }
}

spec fn reference(n: int, event: Event, x: Bits, y: Bits, part: Component) -> Reward {
    |b: Branch| if event(b.reported, b.memory) { part(post::rho(b.ket, n, x, y)) } else { 0real }
}

spec fn expectation(c: Program, n: int, input: Ket, r: Reward) -> real {
    ideal(script(c), n, initial(c, input), r) / norm(input, n)
}

#[verifier::nonlinear]
proof fn normalize(d: real, a: real, b: real)
    requires d > 0real, d*a == b,
    ensures a == b/d,
{}

proof fn average_law(c: Program, n: int, input: Ket, k: int, runs: Runs, event: Event, x: Bits, y: Bits, part: Component)
    requires experiment(c, n, input, k, runs), x.len() == y.len() == n,
    ensures
        average(k, actual(runs, event, x, y, part)) ==
            expectation(c, n, input, reference(n, event, x, y, part)),
{
    let p = script(c);
    let r = reference(n, event, x, y, part);
    let f = actual(runs, event, x, y, part);
    let g = observe(p, n, initial(c, input), r);
    let z = Seq::new(k as nat, |_: int| false);
    predict(c, n, input, z, runs(z));
    assert forall|t: Bits| t.len() == k implies
        #[trigger] certified(p, n, Cursor { state: initial(c, input), bits: t }) by {
        predict(c, n, input, t, runs(t));
    }
    assert forall|t: Bits| t.len() == k implies #[trigger] f(t) == #[trigger] g(t) by {
        predict(c, n, input, t, runs(t));
        let b = execute(p, n, Cursor { state: initial(c, input), bits: t }).state;
        assert(post::density(state_of(runs(t)), x, y) == post::rho(b.ket, n, x, y));
    }
    ext(k, f, g);
    let b = initial(c, input);
    distribution(p, n, b, k, r);
    normalize(norm(input, n), average(k, g), ideal(p, n, b, r));
}

spec fn one() -> Component { |_: C| 1real }
spec fn re() -> Component { |z: C| z.0 }
spec fn im() -> Component { |z: C| z.1 }

spec fn frequency(k: int, runs: Runs, event: Event) -> real {
    average(k, |t: Bits| if event(results(runs(t)), memory(runs(t))) { 1real } else { 0real })
}

spec fn joint(c: Program, n: int, input: Ket, event: Event) -> real {
    expectation(c, n, input, |b: Branch| if event(b.reported, b.memory) { 1real } else { 0real })
}

// Each contributing leaf is weighted by its squared norm, including
// every hidden preparation outcome compatible with the public event.
spec fn conditional(c: Program, n: int, input: Ket, event: Event, x: Bits, y: Bits) -> C {
    post::divide((
        expectation(c, n, input, reference(n, event, x, y, re())),
        expectation(c, n, input, reference(n, event, x, y, im()))
    ), joint(c, n, input, event))
}

spec fn ensemble(k: int, runs: Runs, event: Event, x: Bits, y: Bits) -> C {
    post::divide((
        average(k, actual(runs, event, x, y, re())),
        average(k, actual(runs, event, x, y, im()))
    ), frequency(k, runs, event))
}

spec fn agrees(c: Program, n: int, input: Ket, k: int, runs: Runs, event: Event) -> bool {
    &&& frequency(k, runs, event) == joint(c, n, input, event)
    &&& 0real <= joint(c, n, input, event) <= 1real
    &&& joint(c, n, input, |_: Log, _: Bits| true) == 1real
    &&& joint(c, n, input, event) > 0real ==> forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
        #[trigger] ensemble(k, runs, event, x, y) == conditional(c, n, input, event, x, y)
}

proof fn joint_law(c: Program, n: int, input: Ket, k: int, runs: Runs, event: Event)
    requires experiment(c, n, input, k, runs),
    ensures agrees(c, n, input, k, runs, event),
{
    let x = Seq::new(n as nat, |_: int| false);
    let f = |t: Bits| if event(results(runs(t)), memory(runs(t))) { 1real } else { 0real };
    let r = |b: Branch| if event(b.reported, b.memory) { 1real } else { 0real };
    average_law(c, n, input, k, runs, event, x, x, one());
    assert(actual(runs, event, x, x, one()) =~= f);
    assert(reference(n, event, x, x, one()) =~= r);
    bounds(k, f, 0real, 1real);
    let all = |_: Log, _: Bits| true;
    average_law(c, n, input, k, runs, all, x, x, one());
    bounds(k, actual(runs, all, x, x, one()), 1real, 1real);
    assert(reference(n, all, x, x, one()) =~= (|b: Branch| if all(b.reported, b.memory) { 1real } else { 0real }));
    if joint(c, n, input, event) > 0real {
        assert forall|u: Bits, v: Bits| u.len() == v.len() == n implies
            #[trigger] ensemble(k, runs, event, u, v) == conditional(c, n, input, event, u, v) by {
            average_law(c, n, input, k, runs, event, u, v, re());
            average_law(c, n, input, k, runs, event, u, v, im());
        }
    }
}

} // verus!
