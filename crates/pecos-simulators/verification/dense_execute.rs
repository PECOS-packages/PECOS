// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Match compiled instructions to the executor's command intervals.
use super::*;
use compile::{corrections_only, had, prepare};
use compose::batch_reads;
use commands::{Command, Cut};

verus! {

spec fn prefix(h: Seq<Frame>, i: int) -> Word { actions(h.take(i)) }

proof fn hadamard(h: Seq<Frame>, lo: int, n: int, s: Cursor, q: Sites)
    requires chain(h), 1 <= lo < h.len(), aligned(h[lo-1], n, s),
        prefix(h, lo+1) == plan::h(prefix(h, lo), q),
    ensures
        segment(had(q), n, s, h[lo]),
        execute(had(q), n, s).state.reported == s.state.reported,
{
    let w = plan::h(seq![], q);
    assert(prefix(h, lo+1) =~= prefix(h, lo)+w);
    dispatch::extract(h, lo, lo+1, w);
    assert(gates_only(w));
    compose::gates(h, lo, lo+1, n, s, Instruction::Block(w));
}

proof fn read_batch(h: Seq<Frame>, lo: int, n: int, s: Cursor, q: Sites, m: Log, show: bool)
    requires
        chain(h), 1 <= lo, lo+q.len() <= h.len(), aligned(h[lo-1], n, s), m.len() == q.len(),
        prefix(h, lo+q.len()) == plan::mz(prefix(h, lo), q, m),
    ensures ({
        let p = batch_reads(q, show);
        let b = execute(p, n, s).state;
        &&& segment(p, n, s, h[lo+q.len()-1])
        &&& b.log == s.state.log+m
        &&& b.reported == if show { s.state.reported+m } else { s.state.reported }
    }),
{
    assert forall|j:int| 0 <= j < q.len() implies #[trigger] h[lo+j].effect ==
        Effect::Read(q[j].0 as int, m[j]) by {
        assert(prefix(h, lo+q.len())[lo+j] == h[lo+j].effect);
    }
    compose::batch(h, lo, n, s, q, m, show);
}

proof fn cut(h: Seq<Frame>, i: int, j: int, t: Word, w: Word)
    requires 0 <= i <= j <= h.len(), t.len() == i, prefix(h, j) == t+w,
    ensures prefix(h, i) == t, j == i+w.len(),
{
    assert(prefix(h, i) =~= prefix(h, j).take(i));
    assert(prefix(h, j).take(i) =~= t);
}

proof fn prep(h: Seq<Frame>, lo: int, hi: int, n: int, s: Cursor, q: Sites, m: Log, show: bool)
    requires
        chain(h), 1 <= lo <= hi <= h.len(), aligned(h[lo-1], n, s),
        m.len() == q.len(), prefix(h, hi) == plan::mpz(prefix(h, lo), q, m),
    ensures
        segment(prepare(q, show), n, s, h[hi-1]),
        execute(prepare(q, show), n, s).state.reported ==
            if show { s.state.reported+m } else { s.state.reported },
{
    let p = batch_reads(q, show);
    let a = execute(p, n, s);
    let mid = lo+q.len();
    let r = corrections(q, m, q.len() as int);
    let w = plan::x(seq![], r);
    let t = plan::mz(prefix(h, lo), q, m);
    assert(prefix(h, hi) =~= t+w);
    cut(h, mid, hi, t, w);
    read_batch(h, lo, n, s, q, m, show);
    assert(a.state.log.skip(a.state.log.len()-q.len()) =~= m);
    let i = Instruction::Correct(q);
    assert(block(i, a.state.log) == w);
    corrections_only(r);
    dispatch::extract(h, mid, hi, w);
    compose::gates(h, mid, hi, n, a, i);
    compose::concat(p, seq![i], n, s);
}

proof fn strip_h(h: Seq<Frame>, hi: int, t: Word, q: Sites)
    requires 1 <= hi <= h.len(), prefix(h, hi) == plan::h(t, q),
    ensures prefix(h, hi-1) == t, hi == t.len()+1,
{
    assert(prefix(h, hi) =~= t+plan::h(seq![], q));
    cut(h, hi-1, hi, t, plan::h(seq![], q));
}

proof fn mx(h: Seq<Frame>, lo: int, hi: int, n: int, s: Cursor, q: Sites, m: Log)
    requires
        chain(h), 1 <= lo <= hi <= h.len(), aligned(h[lo-1], n, s),
        m.len() == q.len(), prefix(h, hi) == plan::mx(prefix(h, lo), q, m),
    ensures ({
        let p = had(q)+batch_reads(q, true)+had(q);
        &&& segment(p, n, s, h[hi-1])
        &&& execute(p, n, s).state.reported == s.state.reported+m
    }),
{
    let t = plan::h(prefix(h, lo), q);
    let u = plan::mz(t, q, m);
    strip_h(h, hi, u, q);
    assert(u =~= t+plan::mz(seq![], q, m));
    cut(h, lo+1, hi-1, t, plan::mz(seq![], q, m));
    hadamard(h, lo, n, s, q);
    let a = execute(had(q), n, s);
    read_batch(h, lo+1, n, a, q, m, true);
    let p = had(q)+batch_reads(q, true);
    compose::concat(had(q), batch_reads(q, true), n, s);
    hadamard(h, hi-1, n, execute(p, n, s), q);
    compose::concat(p, had(q), n, s);
}

pub(super) proof fn interval(h: Seq<Frame>, m: Log, lo: Cut, hi: Cut, n: int, s: Cursor, c: Command)
    requires
        chain(h), 1 <= lo.0 <= h.len(), aligned(h[lo.0-1], n, s),
        commands::fixed(commands::tag(c)), commands::window(c, h, m, lo, hi),
    ensures
        lo.0 <= hi.0 <= h.len(), 0 <= lo.1 <= hi.1 <= m.len(),
        segment(compile::command(c), n, s, h[hi.0-1]),
        execute(compile::command(c), n, s).state.reported == s.state.reported + m.subrange(lo.1, hi.1),
{
    commands::decode(c, h, m, lo, hi);
    let g = commands::tag(c);
    let q = commands::operands(c);
    let r = m.subrange(lo.1, hi.1);
    let t = prefix(h, lo.0);
    let u = prefix(h, hi.0);
    if r.len() == 0 { assert(s.state.reported+r =~= s.state.reported); }
    match g {
        GateType::MZ | GateType::MeasureFree => {
            assert(t.len() == lo.0 && u.len() == hi.0);
            assert(hi.0 == lo.0+q.len());
            read_batch(h, lo.0, n, s, q, r, true);
        },
        GateType::MX => { mx(h, lo.0, hi.0, n, s, q, r); },
        GateType::MPZ => { prep(h, lo.0, hi.0, n, s, q, r, true); },
        GateType::PZ | GateType::PX | GateType::QAlloc => {
            let hidden = choose|v: Log| {
                let reset = #[trigger] plan::mpz(t, q, v);
                v.len() == q.len() && u == if g is PX { plan::h(reset, q) } else { reset }
            };
            if g is PX {
                strip_h(h, hi.0, plan::mpz(t, q, hidden), q);
                prep(h, lo.0, hi.0-1, n, s, q, hidden, false);
                let a = execute(prepare(q, false), n, s);
                hadamard(h, hi.0-1, n, a, q);
                compose::concat(prepare(q, false), had(q), n, s);
            } else {
                prep(h, lo.0, hi.0, n, s, q, hidden, false);
            }
        },
        _ => {
            let p = plan::pairs(q);
            compile::expand(g, t, u, q, p);
            let w = commands::expansion(g, q, p, seq![]).unwrap();
            dispatch::extract(h, lo.0, hi.0, w);
            compose::gates(h, lo.0, hi.0, n, s, Instruction::Block(w));
        },
    }
}

pub(super) proof fn circuit(c: Seq<Command>, h: Seq<Frame>, m: Log, cuts: Seq<Cut>, n: int, s: Cursor, offset: int, k: int)
    requires
        chain(h), commands::supported(c), commands::ordered(c, h, m, cuts, c.len() as int, offset),
        1 <= offset <= h.len(), aligned(h[offset-1], n, s), s.state.reported.len() == 0, 0 <= k <= c.len(),
    ensures
        1 <= cuts[k].0 <= h.len(), 0 <= cuts[k].1 <= m.len(),
        segment(compile::program(c, k), n, s, h[cuts[k].0-1]),
        execute(compile::program(c, k), n, s).state.reported == m.take(cuts[k].1),
    decreases k,
{
    if k == 0 {
        assert(s.state.reported =~= m.take(0));
    } else {
        circuit(c, h, m, cuts, n, s, offset, k-1);
        let a = cuts[k-1];
        let b = cuts[k];
        let p = compile::program(c, k-1);
        commands::named(c, k-1);
        assert(commands::window(c[k-1], h, m, cuts[k-1], cuts[(k-1)+1]));
        interval(h, m, a, b, n, execute(p, n, s), c[k-1]);
        compose::concat(p, compile::command(c[k-1]), n, s);
        assert(m.take(a.1)+m.subrange(a.1,b.1) =~= m.take(b.1));
    }
}

} // verus!
