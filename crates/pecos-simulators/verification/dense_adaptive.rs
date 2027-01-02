// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Compile each DAG node to one latched test, its complete quantum
//! schedule and a possible classical store. Skips have no side effects.
use super::*;
use commands::{Step, apply_step, validate_step};
include!(env!("PECOS_ADAPTIVE_PLAN"));

#[path = "dense_deferred.rs"]
pub(super) mod deferred;

verus! {

pub(super) type Plan = Seq<Step>;

spec fn node(d: Step) -> Script {
    seq![Instruction::Test(d.condition)] + compile::command(d.gate) + seq![Instruction::Store(d.target)]
}

spec fn code(p: Plan, k: int) -> Script
    decreases k,
{
    if k <= 0 { seq![] } else { code(p, k-1) + node(p[k-1]) }
}

pub(super) closed spec fn script(p: Plan) -> Script { code(p, p.len() as int) }

pub(super) open spec fn input(f: Ket, width: nat) -> Branch {
    Branch { memory: Seq::new(width, |_: int| false), ..start(f, seq![]).state }
}

spec fn plain(p: Script) -> bool {
    forall|j: int| 0 <= j < p.len() ==> {
        let i = #[trigger] p[j];
        i is Block || i is Read || i is Correct
    }
}

proof fn ordinary(c: commands::Command)
    ensures plain(compile::command(c)),
{
    let p = compile::command(c);
    let q = commands::operands(c);
    assert forall|j: int| 0 <= j < p.len() implies {
        let i = #[trigger] p[j];
        i is Block || i is Read || i is Correct
    } by {
        match commands::tag(c) {
            GateType::MX => {
                if 1 <= j <= q.len() { assert(compose::batch_reads(q, true)[j-1] is Read); }
            },
            GateType::MPZ | GateType::PZ | GateType::PX | GateType::QAlloc => {
                if j < q.len() {
                    assert(compose::batch_reads(q, false)[j] is Read);
                    assert(compose::batch_reads(q, true)[j] is Read);
                }
            },
            _ => {},
        }
    }
}

proof fn skip(p: Script, n: int, s: Cursor)
    requires !s.state.enabled, norm(s.state.ket, n) > 0real, plain(p),
    ensures execute(p, n, s) == s, certified(p, n, s),
    decreases p.len(),
{
    if p.len() > 0 {
        assert(tick_step(p[0], n, s) == s);
        assert forall|j: int| 0 <= j < p.skip(1).len() implies {
            let i = #[trigger] p.skip(1)[j];
            i is Block || i is Read || i is Correct
        } by {
            assert(p.skip(1)[j] == p[j+1]);
        }
        skip(p.skip(1), n, s);
    }
}

spec fn matches_output(last: Frame, m: Log, x: Bits, n: int, s: Cursor) -> bool {
    &&& aligned(last, n, s)
    &&& s.state.reported == m && s.state.memory == x
}

proof fn step(d: Step, a: Machine, b: Machine, m: Log, r: Log, x: Bits, y: Bits, n: int, s: Cursor)
    requires
        a.ready(), matches_output(a.history@.last(), m, x, n, s), commands::fixed(commands::tag(d.gate)),
        commands::controlled(d, a, b, m, r, x, y),
    ensures
        certified(node(d), n, s),
        matches_output(b.history@.last(), r, y, n, execute(node(d), n, s)),
{
    let test = Instruction::Test(d.condition);
    let store = Instruction::Store(d.target);
    let q = compile::command(d.gate);
    let p = seq![test]+q;
    let u = tick_step(test, n, s);
    compose::one(test, n, s);
    if enabled(d.condition, x) {
        assert(u == s);
        let lo = (a.history@.len() as int, m.len() as int);
        let hi = (b.history@.len() as int, r.len() as int);
        assert(b.history@[lo.0-1] == a.history@.last());
        executor::interval(b.history@, r, lo, hi, n, u, d.gate);
        assert(m+r.subrange(lo.1, hi.1) =~= r);
        if let Some(j) = d.target { assert(r.last() == r[lo.1]); }
    } else {
        ordinary(d.gate);
        skip(q, n, u);
    }
    compose::concat(seq![test], q, n, s);
    let v = execute(p, n, s);
    compose::one(store, n, v);
    assert(tick_step(store, n, v).state.memory == y);
    compose::concat(p, seq![store], n, s);
}

pub(super) open spec fn accepted(p: Plan, width: int, n: int) -> bool {
    forall|j: int| 0 <= j < p.len() ==> #[trigger] commands::admissible(p[j], width, n)
}

// Replay just the public outcomes in command order. No quantum state,
// randomness, hidden results or determinism flags enter this computation.
pub(super) open spec fn outcomes(m: Log) -> Bits {
    Seq::new(m.len(), |j: int| m[j].outcome)
}

pub(super) open spec fn replay(p: Plan, initial: Bits, tape: Bits, k: int) -> (int, Bits)
    decreases k,
{
    if k <= 0 { (0int, initial) } else {
        let prior = replay(p, initial, tape, k-1);
        let d = p[k-1];
        if enabled(d.condition, prior.1) {
            let memory = match d.target {
                Some(j) => prior.1.update(j as int, tape[prior.0]),
                None => prior.1,
            };
            (prior.0+commands::count(d.gate), memory)
        } else { prior }
    }
}

// Any continuation of the public prefix reconstructs the same bit
// position and memory, hence the same decision on the next node.
spec fn causal(p: Plan, k: int, initial: Bits, m: Log, x: Bits) -> bool {
    forall|t: Bits| outcomes(m).is_prefix_of(t) ==>
        #[trigger] replay(p, initial, t, k) == (m.len() as int, x)
}

proof fn extend(p: Plan, k: int, initial: Bits, m: Log, r: Log, x: Bits, y: Bits)
    requires
        0 <= k < p.len(), causal(p, k, initial, m, x),
        commands::recorded_step(p[k], m, r, x, y),
    ensures causal(p, k+1, initial, r, y),
{
    assert forall|t: Bits| outcomes(r).is_prefix_of(t) implies
        #[trigger] replay(p, initial, t, k+1) == (r.len() as int, y) by {
        assert forall|j: int| 0 <= j < m.len() implies #[trigger] outcomes(m)[j] == t[j] by {
            assert(m[j] == r[j]);
            assert(outcomes(r)[j] == t[j]);
        }
        assert(outcomes(m).is_prefix_of(t));
        assert(replay(p, initial, t, k) == (m.len() as int, x));
        if m.len() < r.len() {
            assert(outcomes(r)[m.len() as int] == t[m.len() as int]);
        }
    }
}

spec fn progress(p: Plan, k: int, n: int, s: Cursor, last: Frame, m: Log, x: Bits) -> bool {
    let w = code(p, k);
    &&& certified(w, n, s)
    &&& matches_output(last, m, x, n, execute(w, n, s))
    &&& causal(p, k, s.state.memory, m, x)
}

proof fn advance(p: Plan, k: int, n: int, s: Cursor, a: Machine, b: Machine, m: Log, r: Log, x: Bits, y: Bits)
    requires
        0 <= k < p.len(), a.ready(), progress(p, k, n, s, a.history@.last(), m, x),
        commands::fixed(commands::tag(p[k].gate)),
        commands::controlled(p[k], a, b, m, r, x, y),
    ensures progress(p, k+1, n, s, b.history@.last(), r, y),
{
    let w = code(p, k);
    extend(p, k, s.state.memory, m, r, x, y);
    step(p[k], a, b, m, r, x, y, n, execute(w, n, s));
    compose::concat(w, node(p[k]), n, s);
}

pub(super) struct AdaptiveResult {
    pub(super) measurements: Vec<MeasurementResult>,
    pub(super) classical_bits: Vec<bool>,
}

pub(super) open spec fn initial_cursor(a: Machine, f: Ket, width: nat) -> Cursor {
    Cursor { state: input(f, width), bits: bits(a.choices@) }
}

pub(super) open spec fn correct(p: Plan, n: int, s: Cursor, sim: Machine, out: AdaptiveResult) -> bool {
    let w = script(p);
    let v = execute(w, n, s);
    &&& certified(w, n, s)
    &&& v.state.reported == out.measurements@ && v.state.memory == out.classical_bits@
    &&& replay(p, s.state.memory, outcomes(out.measurements@), p.len() as int)
        == (out.measurements.len() as int, out.classical_bits@)
    &&& v.bits == bits(sim.choices@)
    &&& weighted(n, norm(s.state.ket, n), v.state)
    &&& norm(v.state.ket, n) > 0real
    &&& end_to_end::posterior(sim.model(), v.state.ket, n)
}

proof fn finish(p: Plan, n: int, s: Cursor, sim: Machine, out: AdaptiveResult)
    requires
        sim.ready(), norm(s.state.ket, n) > 0real, s.state.log.len() == 0,
        progress(p, p.len() as int, n, s, sim.history@.last(), out.measurements@, out.classical_bits@),
    ensures correct(p, n, s, sim, out),
{
    let t = outcomes(out.measurements@);
    assert(t.is_prefix_of(t));
    assert(replay(p, s.state.memory, t, p.len() as int) == (out.measurements.len() as int, out.classical_bits@));
    let d = norm(s.state.ket, n);
    let f = execute(script(p), n, s).state.ket;
    ratio(d, d);
    product(script(p), n, d, s);
    assert forall|x: Bits, y: Bits| x.len() == y.len() == n implies
        #[trigger] post::density(sim.model(), x, y) == post::rho(f, n, x, y) by {
        post::well_defined(sim.model(), f, x, y);
    }
}

} // verus!
