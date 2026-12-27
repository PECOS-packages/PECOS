// Copyright 2026 The PECOS Developers
// Licensed under the Apache License, Version 2.0.
//! A read command may change basis, report or hide a batch of outcomes,
//! queue conditional X corrections, and change basis again.
use super::*;
include!(env!("PECOS_FRAME_BATCH"));
use compose::{batch_reads, concat, one};

verus! {

spec fn visible(t: GateType) -> bool {
    matches!(t, GateType::MX | GateType::MZ | GateType::MPZ | GateType::MeasureFree)
}

spec fn reset(t: GateType) -> bool {
    matches!(t, GateType::PX | GateType::PZ | GateType::QAlloc | GateType::MPZ)
}

spec fn initial(t: GateType, q: Sites) -> Script {
    if t is MX { compile::had(q) } else { seq![] }
}

spec fn prefix(t: GateType, q: Sites, k: int) -> Script {
    initial(t,q) + batch_reads(q.take(k), visible(t))
}

spec fn prepared(t: GateType, q: Sites) -> Script {
    let p = prefix(t,q,q.len() as int);
    if reset(t) { p + seq![Instruction::Correct(q)] } else { p }
}

spec fn schedule(t: GateType, q: Sites) -> Script {
    let p = prepared(t,q);
    if matches!(t, GateType::MX | GateType::PX) { p + compile::had(q) } else { p }
}

spec fn matches_log(s: Cursor, n: int, last: Frame, w: Script, r: Log, show: bool) -> bool {
    let v = execute(w,n,s).state;
    &&& segment(w,n,s,last) && v.log == s.state.log+r
    &&& v.reported == if show { s.state.reported+r } else { s.state.reported }
}

proof fn rotate(a: Machine, b: Machine, m: Mask, q: Sites, s: Cursor, n: int, w: Script)
    requires
        a.ready(), fits(m,n), segment(w,n,s,view(a,m)), preserves(a,b),
        result(Gate::H(q), a.model(), b.model(), b.stabs(), b.duals()),
        sites_ok(q,n), b.choices@ == a.choices@,
    ensures ({
        let p = w + compile::had(q);
        let v = execute(w,n,s).state;
        let u = execute(p,n,s).state;
        &&& segment(p,n,s,view(b,m))
        &&& u.log == v.log && u.reported == v.reported
    }),
{
    let g = Gate::H(q);
    let t = b.frame(Effect::Unitary(g));
    mask::commute(a.history@.last(),t,m);
    let u = execute(w,n,s);
    let f = u.state.ket;
    gates::gate_step(corrected(a.model(),m),Frame { a: corrected(b.model(),m), ..t },f);
    let i = Instruction::Block(plan::h(seq![],q));
    assert(block(i,u.state.log).len() == 1);
    assert(evolve(f,block(i,u.state.log),1) == apply(f,g)) by { reveal_with_fuel(evolve,2); }
    one(i,n,u);
    concat(w,compile::had(q),n,s);
}

proof fn next(a: Machine, b: Machine, m: Mask, h: Mask, t: GateType, q: Sites,
    n: int, s: Cursor, r: Log, value: MeasurementResult)
    requires
        a.ready(), b.ready(), a.num_qubits == b.num_qubits == n, fits(h,n),
        r.len() < q.len(), matches_log(s,n,view(a,m),prefix(t,q,r.len() as int),r,visible(t)),
        framed_read(a.model(),b.model(),m,h,q[r.len() as int].0 as int,value),
        follows(a.choices@,b.choices@,value),
    ensures matches_log(s,n,view(b,h),prefix(t,q,r.len() as int+1),r.push(value),visible(t)),
{
    let k = r.len() as int;
    let j = q[k].0 as int;
    let w = prefix(t,q,k);
    let end = seq![Instruction::Read(j,visible(t))];
    assert(prefix(t,q,k+1) =~= w+end) by {
        assert(batch_reads(q.take(k+1),visible(t)) =~= batch_reads(q.take(k),visible(t))+end);
    }
    let u = execute(w,n,s);
    logical_read(a.model(),b.model(),m,h,j,value);
    mask::coherent(b.model(),b.stabs(),b.duals(),h);
    let out = Frame { effect: Effect::Read(j,value), ..view(b,h) };
    compose::read_step(view(a,m),out,n,u,j,value,visible(t));
    concat(w,end,n,s);
    assert((s.state.log+r).push(value) =~= s.state.log+r.push(value));
    assert((s.state.reported+r).push(value) =~= s.state.reported+r.push(value));
}

proof fn correct_ones(a: Machine, m: Mask, h: Mask, t: GateType, q: Sites, n: int, s: Cursor, r: Log)
    requires
        a.ready(), reset(t), r.len() == q.len(),
        matches_log(s,n,view(a,m),prefix(t,q,q.len() as int),r,visible(t)),
        sound(corrected(a.model(),h)),
        queued(a.model(),h,GateType::X,corrections(q,r,q.len() as int),
            execute(prefix(t,q,q.len() as int),n,s).state.ket),
    ensures matches_log(s,n,view(a,h),prepared(t,q),r,visible(t)),
{
    let w = prefix(t,q,q.len() as int);
    let u = execute(w,n,s);
    let i = Instruction::Correct(q);
    assert(u.state.log.skip(u.state.log.len()-q.len()) =~= r);
    assert(block(i,u.state.log) == plan::x(seq![], corrections(q,r,q.len() as int)));
    one(i,n,u);
    concat(w,seq![i],n,s);
}

pub(super) closed spec fn measured(t: GateType, q: Sites, n: int, s: Cursor, b: Machine,
    h: Mask, r: Log) -> bool {
    let w = schedule(t,q);
    &&& r.len() == if visible(t) { q.len() } else { 0nat }
    &&& segment(w,n,s,view(b,h))
    &&& execute(w,n,s).state.reported == s.state.reported+r
}


pub(super) proof fn result_count(d: Step, width: int, n: int, s: Cursor, b: Machine, h: Mask, r: Log)
    requires
        barrier(commands::tag(d.gate)), commands::admissible(d,width,n),
        measured(commands::tag(d.gate),commands::operands(d.gate),n,s,b,h,r),
    ensures
        commands::count(d.gate) == r.len(),
        segment(compile::command(d.gate),n,s,view(b,h)),
        execute(compile::command(d.gate),n,s).state.reported == s.state.reported+r,
{
    commands::control_fields(d,width,n);
    let q = commands::operands(d.gate);
    let t = commands::tag(d.gate);
    assert(q.take(q.len() as int) =~= q);
    assert(seq![] + batch_reads(q,visible(t)) =~= batch_reads(q,visible(t)));
    assert(compile::command(d.gate) == schedule(t,q));
}

pub(super) proof fn commit(p: Plan, k: int, n: int, s: Cursor, a: Frame, b: Machine, h: Mask,
    m: Log, r: Log, x: Bits, y: Bits)
    requires
        0 <= k < p.len(), progress(p,k,n,s,a,m,x), enabled(p[k].condition,x),
        commands::recorded_step(p[k],m,r,x,y),
        segment(compile::command(p[k].gate),n,execute(code(p,k),n,s),view(b,h)),
        execute(compile::command(p[k].gate),n,execute(code(p,k),n,s)).state.reported == r,
    ensures progress(p,k+1,n,s,view(b,h),r,y),
{
    let w = code(p,k);
    let d = p[k];
    let u = execute(w,n,s);
    let test = Instruction::Test(d.condition);
    let store = Instruction::Store(d.target);
    let q = compile::command(d.gate);
    assert(tick_step(test,n,u) == u);
    one(test,n,u);
    concat(seq![test],q,n,u);
    let v = execute(q,n,u);
    if d.target is Some { assert(r.last() == r[m.len() as int]); }
    one(store,n,v);
    assert(tick_step(store,n,v).state.memory == y);
    concat(seq![test]+q,seq![store],n,u);
    concat(w,node(d),n,s);
    super::super::extend(p,k,s.state.memory,m,r,x,y);
}
} // verus!
