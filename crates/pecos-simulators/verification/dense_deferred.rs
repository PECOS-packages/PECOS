// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Lift each unitary interval to the signed tableau with corrections applied.
use super::*;

#[path = "dense_frame.rs"]
mod mask;
#[path = "dense_deferred_reads.rs"]
mod reads;
use mask::*;
include!(env!("PECOS_DEFERRED_PLAN"));

verus! {


spec fn view(a: Machine, mask: Mask) -> Frame {
    Frame { a: corrected(a.model(), mask), ..a.history@.last() }
}

spec fn barrier(t: GateType) -> bool {
    matches!(t, GateType::PZ | GateType::QAlloc | GateType::PX | GateType::MPZ |
        GateType::MX | GateType::MZ | GateType::MeasureFree)
}

spec fn current(p: Plan, k: int, n: int, s: Cursor) -> Ket {
    execute(code(p, k), n, s).state.ket
}

// Transport the same mask through all primitives of a decomposition,
// including paired CX passes. There are no reads in this interval.
proof fn transport(h: Seq<Frame>, i: int, f: Ket, mask: Mask, w: Word, k: int)
    requires
        chain(h), 1 <= i <= i+w.len() <= h.len(), 0 <= k <= w.len(),
        actions(h).subrange(i, i+w.len()) == w, gates_only(w),
        fits(mask, h[i-1].a.n), represents(corrected(h[i-1].a, mask), f),
    ensures ({
        let n = h[i-1].a.n;
        let b = h[i+k-1];
        let g = evolve(f, w, k);
        &&& b.a.n == n && valid_dual(b.a, b.r, b.d) && b.tape == h[i-1].tape
        &&& represents(corrected(b.a, mask), g) && norm(g, n) == norm(f, n)
    }),
    decreases k,
{
    if k == 0 {
        if i > 1 { assert(transition(h[i-2].a, h[i-1])); }
    } else {
        transport(h, i, f, mask, w, k-1);
        let j = i+k-1;
        let b = h[j];
        assert(transition(h[j-1].a, b));
        assert(linked(h[j-1], b));
        assert(w[k-1] == actions(h)[j]);
        mask::commute(h[j-1], b, mask);
        gates::gate_step(corrected(h[j-1].a, mask),
            Frame { a: corrected(b.a, mask), ..b }, evolve(f, w, k-1));
    }
}

proof fn through(d: Step, a: Machine, b: Machine, m: Log, r: Log, x: Bits, y: Bits, mask: Mask, f: Ket)
    requires
        a.ready(), fits(mask, a.model().n), represents(corrected(a.model(), mask), f),
        commands::controlled(d, a, b, m, r, x, y), enabled(d.condition, x),
        commands::fixed(commands::tag(d.gate)), !barrier(commands::tag(d.gate)),
    ensures
        r == m, x == y, b.choices@ == a.choices@, sound(corrected(b.model(), mask)),
        queued(b.model(), mask, commands::tag(d.gate), commands::operands(d.gate), f),
{
    let h = b.history@;
    let lo = (a.history@.len() as int, m.len() as int);
    let hi = (h.len() as int, r.len() as int);
    let t = commands::tag(d.gate);
    let q = commands::operands(d.gate);
    let ps = plan::pairs(q);
    commands::decode(d.gate, h, r, lo, hi);
    compile::expand(t, actions(h.take(lo.0)), actions(h.take(hi.0)), q, ps);
    let w = commands::expansion(t, q, ps, seq![]).unwrap();
    dispatch::extract(h, lo.0, hi.0, w);
    assert(h[lo.0-1] == a.history@.last());
    transport(h, lo.0, f, mask, w, w.len() as int);
    assert(m =~= r);
    mask::coherent(b.model(), b.stabs(), b.duals(), mask);
}

// A disabled node cannot clear the frame, even if it contains a reset.
proof fn bypass(p: Plan, k: int, n: int, s: Cursor, last: Frame, m: Log, x: Bits)
    requires
        0 <= k < p.len(), progress(p, k, n, s, last, m, x), !enabled(p[k].condition, x),
    ensures progress(p, k+1, n, s, last, m, x),
{
    let d = p[k];
    let test = Instruction::Test(d.condition);
    let store = Instruction::Store(d.target);
    let w = code(p, k);
    let v = execute(w, n, s);
    let q = compile::command(d.gate);
    let u = tick_step(test, n, v);
    compose::one(test, n, v);
    ordinary(d.gate);
    skip(q, n, u);
    compose::concat(seq![test], q, n, v);
    compose::one(store, n, u);
    assert(tick_step(store, n, u) == v);
    compose::concat(seq![test]+q, seq![store], n, v);
    compose::concat(w, node(d), n, s);
    assert forall|t: Bits| outcomes(m).is_prefix_of(t) implies
        #[trigger] replay(p, s.state.memory, t, k+1) == (m.len() as int, x) by {
        assert(replay(p, s.state.memory, t, k) == (m.len() as int, x));
    }
}

// Both queuing a Pauli and transporting a frame across an ordinary
// Clifford realize exactly the same block as in the eager interpreter.
proof fn unitary_step(p: Plan, k: int, n: int, s: Cursor, a: Machine, b: Machine,
    before: Mask, after: Mask, m: Log, x: Bits)
    requires
        0 <= k < p.len(), a.ready(), b.ready(), a.num_qubits == b.num_qubits, a.choices@ == b.choices@,
        progress(p, k, n, s, view(a, before), m, x),
        enabled(p[k].condition, x), p[k].target is None, commands::count(p[k].gate) == 0,
        !barrier(commands::tag(p[k].gate)), sound(corrected(b.model(), after)),
        queued(b.model(), after, commands::tag(p[k].gate), commands::operands(p[k].gate),
            current(p, k, n, s)),
    ensures progress(p, k+1, n, s, view(b, after), m, x),
{
    let d = p[k];
    let w = code(p, k);
    let v = execute(w, n, s);
    let test = Instruction::Test(d.condition);
    let store = Instruction::Store(d.target);
    let q = commands::operands(d.gate);
    let block = Instruction::Block(commands::expansion(commands::tag(d.gate), q, plan::pairs(q), seq![]).unwrap());
    let u = tick_step(block, n, v);
    assert(compile::command(d.gate) == seq![block]);
    compose::one(test, n, v);
    assert(tick_step(test, n, v) == v);
    compose::one(block, n, v);
    compose::concat(seq![test], seq![block], n, v);
    compose::one(store, n, u);
    assert(tick_step(store, n, u) == u);
    compose::concat(seq![test]+seq![block], seq![store], n, v);
    compose::concat(w, node(d), n, s);
    assert forall|t: Bits| outcomes(m).is_prefix_of(t) implies
        #[trigger] replay(p, s.state.memory, t, k+1) == (m.len() as int, x) by {
        assert(replay(p, s.state.memory, t, k) == (m.len() as int, x));
    }
}

// A pointwise comparison, independent of any randomness assumption.
// Run both extracted loops from the same signed state and high bits.
// Equality of final densities makes the result insensitive to global phase.
fn equivalent(eager: &mut Machine, lazy: &mut Machine, p: &[Step], width: usize)
    -> (out: (Result<AdaptiveResult, ()>, Result<AdaptiveResult, ()>))
    requires
        old(eager).ready(), old(lazy).ready(), old(eager).model() == old(lazy).model(),
        bits(old(eager).choices@) == bits(old(lazy).choices@), commands::shapes(p@),
    ensures
        out.0.is_ok() == out.1.is_ok(),
        out.0.is_err() ==> *final(eager) == *old(eager) && *final(lazy) == *old(lazy),
        out.0.is_ok() ==> ({
            let n = old(eager).num_qubits as int;
            &&& final(eager).ready() && final(lazy).ready()
            &&& final(eager).num_qubits == final(lazy).num_qubits == n
            &&& out.0.unwrap().measurements@ == out.1.unwrap().measurements@
            &&& out.0.unwrap().classical_bits@ == out.1.unwrap().classical_bits@
            &&& bits(final(eager).choices@) == bits(final(lazy).choices@)
            &&& forall|x: Bits, y: Bits| x.len() == y.len() == n ==>
                #[trigger] post::density(final(eager).model(), x, y) == post::density(final(lazy).model(), x, y)
        }),
{
    proof { exist::exists_ket(eager.model()); }
    let ghost f = choose|f: Ket| represents(eager.model(), f);
    let a = run_plan(eager, p, width, Ghost(f));
    let b = run_deferred_plan(lazy, p, width, Ghost(f));
    proof {
        if a.is_ok() {
            let n = eager.num_qubits as int;
            let s = initial_cursor(*old(eager), f, width as nat);
            let g = execute(script(p@), n, s).state.ket;
            assert forall|x: Bits, y: Bits| x.len() == y.len() == n implies
                #[trigger] post::density(eager.model(), x, y) == post::density(lazy.model(), x, y) by {
                assert(post::density(lazy.model(), x, y) == post::rho(g, n, x, y));
            }
        }
    }
    (a, b)
}
} // verus!
