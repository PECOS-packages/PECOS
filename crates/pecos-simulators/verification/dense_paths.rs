// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! Match one interpreter instruction or a batch of reads to actual frames.
use super::*;

verus! {

pub(super) proof fn concat(p: Script, t: Script, n: int, s: Cursor)
    ensures
        execute(p+t, n, s) == execute(t, n, execute(p, n, s)),
        certified(p, n, s) && certified(t, n, execute(p, n, s)) ==> certified(p+t, n, s),
    decreases p.len(),
{
    if p.len() == 0 {
        assert(p+t =~= t);
    } else {
        assert((p+t).skip(1) =~= p.skip(1)+t);
        concat(p.skip(1), t, n, tick_step(p[0], n, s));
    }
}

pub(super) proof fn one(i: Instruction, n: int, s: Cursor)
    ensures
        execute(seq![i], n, s) == tick_step(i, n, s),
        balanced(i, n, s.state) && norm(tick_step(i, n, s).state.ket, n) > 0real
            ==> certified(seq![i], n, s),
{
    reveal_with_fuel(execute, 2);
    reveal_with_fuel(certified, 2);
}

pub(super) proof fn gates(h: Seq<Frame>, lo: int, hi: int, n: int, s: Cursor, i: Instruction)
    requires
        chain(h), 1 <= lo <= hi <= h.len(), aligned(h[lo-1], n, s),
        i is Block || i is Correct, gates_only(block(i, s.state.log)),
        actions(h).subrange(lo, hi) == block(i, s.state.log),
    ensures
        segment(seq![i], n, s, h[hi-1]),
        execute(seq![i], n, s).state.log == s.state.log,
        execute(seq![i], n, s).state.reported == s.state.reported,
{
    let w = block(i, s.state.log);
    trajectory::trajectory(h, lo, s.state.ket, w, hi-lo);
    one(i, n, s);
}

#[verifier::nonlinear]
proof fn weights(d: real, l: real, r: real)
    requires d > 0real,
    ensures
        l/d == 1real && r/d == 0real ==> l == d && r == 0real,
        l/d == 0real && r/d == 1real ==> l == 0real && r == d,
        l/d == 1real/2real && r/d == 1real/2real ==> l == r && l+r == d && l > 0real,
{}

pub(super) proof fn read_step(a: Frame, t: Frame, n: int, s: Cursor, q: int, m: MeasurementResult, show: bool)
    requires aligned(a, n, s), transition(a.a, t), linked(a, t), t.effect == Effect::Read(q, m),
    ensures ({
        let p = seq![Instruction::Read(q, show)];
        let b = execute(p, n, s).state;
        &&& segment(p, n, s, t)
        &&& b.log == s.state.log.push(m)
        &&& b.reported == if show { s.state.reported.push(m) } else { s.state.reported }
    }),
{
    let i = Instruction::Read(q, show);
    let f = s.state.ket;
    measurement(a.a, t.a, q, m, f);
    assert(born(f, n, q, false) == probability(m, false));
    assert(born(f, n, q, true) == probability(m, true));
    weights(norm(f, n), norm(project(f, q, false), n), norm(project(f, q, true), n));
    assert(random_read(i, n, s.state) == !m.is_deterministic);
    assert(balanced(i, n, s.state));
    if !m.is_deterministic && a.tape.len() > 0 {
        assert(s.bits.drop_last() =~= bits(t.tape));
        assert(s.bits.last() == high(a.tape.last()));
    }
    assert(tick_step(i, n, s).state.log == s.state.log.push(m));
    one(i, n, s);
}

pub(super) open spec fn batch_reads(q: Sites, show: bool) -> Script {
    Seq::new(q.len(), |j: int| Instruction::Read(q[j].0 as int, show))
}

pub(super) proof fn batch(h: Seq<Frame>, lo: int, n: int, s: Cursor, q: Sites, ms: Log, show: bool)
    requires chain(h), 1 <= lo, aligned(h[lo-1], n, s), reports(h, lo, q, ms),
    ensures ({
        let p = batch_reads(q, show);
        let b = execute(p, n, s).state;
        &&& segment(p, n, s, h[lo+q.len()-1])
        &&& b.log == s.state.log+ms
        &&& b.reported == if show { s.state.reported+ms } else { s.state.reported }
    }),
    decreases q.len(),
{
    if q.len() == 0 {
        assert(s.state.log+ms =~= s.state.log);
        assert(s.state.reported+ms =~= s.state.reported);
    } else {
        let k = q.len()-1;
        let j = lo+k;
        let p = batch_reads(q.take(k), show);
        let t = seq![Instruction::Read(q[k].0 as int, show)];
        assert(batch_reads(q, show) =~= p+t);
        assert(reports(h, lo, q.take(k), ms.take(k))) by {
            assert forall|u:int| 0 <= u < k implies #[trigger] h[lo+u].effect ==
                Effect::Read(q.take(k)[u].0 as int, ms.take(k)[u]) by {
                assert(h[lo+u].effect == Effect::Read(q[u].0 as int, ms[u]));
            }
        }
        batch(h, lo, n, s, q.take(k), ms.take(k), show);
        assert(transition(h[j-1].a, h[j]));
        assert(linked(h[j-1], h[j]));
        assert(h[lo+k].effect == Effect::Read(q[k].0 as int, ms[k]));
        read_step(h[j-1], h[j], n, execute(p, n, s), q[k].0 as int, ms[k], show);
        concat(p, t, n, s);
        assert((s.state.log+ms.take(k)).push(ms[k]) =~= s.state.log+ms);
        assert((s.state.reported+ms.take(k)).push(ms[k]) =~= s.state.reported+ms);
    }
}

} // verus!
