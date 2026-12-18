//! The analyses a copy reads, each over its finished input graph: which
//! instructions are live and how often each value is used, and the types
//! and representations of the high-level graph's parameters.

use super::access::ARRAY;
use super::ops::{ExitTag, Flags, Op};
use super::sites::Sites;
use super::types::{Fact, Rep, TypeSet};
use super::{Block, BlockFlags, Check, Graph, Inst, Loop, Val, Want};
use super::{arith, compare};
use crate::jit::build::Spec;

#[derive(Default)]
pub(crate) struct Analysis {
    /// Uses of each value by live instructions, saturating; an instruction
    /// is live when it has an effect or a use.
    pub(crate) uses: Vec<u8>,
    work: Vec<u32>,
    /// High-level graphs: the type set each value has once the loops'
    /// parameters are resolved.
    pub(crate) ty: Vec<TypeSet>,
    /// And the shape its tables are in (`Fact::shape`).
    pub(crate) shape: Vec<u8>,
    /// The loop parameters that get their type from a check on the loop's
    /// entry edge.
    pub(crate) guarded: Vec<Val>,
    /// The loop parameters held as `I64`: integers of either size.
    pub(crate) wide: Vec<Val>,
    /// The checks made on a loop's entry edge in place of every iteration:
    /// the loop, the value there and the check.
    pub(crate) moved: Vec<(Loop, Val, Check)>,
    block_of: Vec<Block>,
}

/// Whether every iteration of `l` runs `b` before it ends or leaves.
fn certain(g: &Graph, outs: &[Vec<Block>], b: Block, l: Loop) -> bool {
    outs[l.idx()].iter().all(|&x| g.dominates(b, x))
}

/// Whether an instruction stays with no use of its value.
pub(crate) fn has_effect(i: &Inst) -> bool {
    let info = i.op.info();
    !info.writes.is_empty()
        || info
            .flags
            .intersects(Flags::EXITS | Flags::TERMINATOR | Flags::CALLS | Flags::KEPT)
}

impl Analysis {
    pub(crate) fn live(&self, v: Val, i: &Inst) -> bool {
        self.uses[v.idx()] != 0 || has_effect(i)
    }

    /// Liveness and use counts.
    pub(crate) fn uses(&mut self, g: &Graph) {
        self.uses.clear();
        self.uses.resize(g.insts.len(), 0);
        self.work.clear();
        self.work
            .extend((0..g.insts.len() as u32).filter(|&v| has_effect(&g.insts[v as usize])));
        // A loop's entry state is where what copy 1 puts on its entry edge
        // leaves to.
        for l in &g.loops {
            self.uses[l.entry_state.idx()] = 1;
            self.work.push(l.entry_state.0);
        }
        while let Some(v) = self.work.pop() {
            let i = &g.insts[v as usize];
            g.uses(i, |u| {
                let n = &mut self.uses[u.idx()];
                if *n == 0 && !has_effect(g.inst(u)) {
                    self.work.push(u.0);
                }
                *n = n.saturating_add(1);
            });
        }
    }

    /// The kind of the numeric loop an op is of, as its rule will decide
    /// it (`forloop::kind_of`, `Emitter::for_step`).
    fn loop_kind(&self, g: &Graph, i: &Inst) -> Spec {
        let by = |v: u32| {
            let set = self.ty[v as usize];
            if set.is_empty() {
                None
            } else if TypeSet::SMALL.contains(set) {
                Some(Spec::I32)
            } else if TypeSet::FLOAT.contains(set) {
                Some(Spec::F64)
            } else {
                None
            }
        };
        let speculated = Spec::of(i.aux);
        match i.op {
            Op::ForStart | Op::ForStep => super::forloop::kind_of(by(i.a), by(i.b), speculated),
            // The step's kind is the loop's.
            Op::ForNext => by(i.b).unwrap_or(speculated),
            _ => {
                let r = g.run(i.a, i.b);
                super::forloop::kind_of(by(r[0]), by(r[2]), speculated)
            }
        }
    }

    /// What input `k` of parameter `i`, the value `x`, is known to be at its
    /// edge. Only a table's type is taken from there: a number's decides a
    /// representation, which the copy converts to by the value's own.
    fn input(&self, g: &Graph, i: &Inst, k: usize, x: u32) -> Fact {
        let own = Fact::of(self.ty[x as usize]);
        match g.edge_facts.get(i.a as usize + k) {
            Some(&w) if w != u32::MAX => {
                let at = Fact::from_bits(w);
                let set = own.set & at.set;
                let set = if TypeSet::TAB.contains(set) {
                    set
                } else {
                    own.set
                };
                Fact {
                    set,
                    shape: at.shape,
                    ..own
                }
            }
            _ => own,
        }
    }

    /// The shapes of unresolved parameters, their types known: what every
    /// input that may be a table agrees on, from unseen down to none.
    /// `given`: a parameter's, checked on its loop's entry edge.
    fn shapes(&mut self, g: &Graph, given: impl Fn(usize) -> Option<u8>) {
        const UNSEEN: u8 = u8::MAX;
        let open = |v: usize| g.insts[v].op == Op::Param && g.facts[v].pending();
        let n = g.insts.len();
        self.shape.clear();
        (self.shape).extend((0..n).map(|v| match given(v) {
            Some(s) => s,
            None if open(v) => UNSEEN,
            None => g.facts[v].shape,
        }));
        let open = |v: usize| open(v) && given(v).is_none();
        let mut changed = true;
        while std::mem::take(&mut changed) {
            for v in (0..n).filter(|&v| open(v)) {
                let i = &g.insts[v];
                let mut all = UNSEEN;
                for (k, &x) in g.inputs(Val(v as u32)).iter().enumerate() {
                    if x == u32::MAX {
                        continue;
                    }
                    let f = self.input(g, i, k, x);
                    let s = match f.shape {
                        0 => self.shape[x as usize],
                        s => s,
                    };
                    if s == UNSEEN || !f.set.intersects(TypeSet::TAB) {
                        continue;
                    }
                    all = if all == UNSEEN || all == s { s } else { 0 };
                }
                changed |= self.shape[v] != all;
                self.shape[v] = all;
            }
        }
        for s in self.shape.iter_mut().filter(|s| **s == UNSEEN) {
            *s = 0;
        }
    }

    /// By loop, the blocks an iteration may end in or the loop be left
    /// from: its latches, and what branches out of it or leaves the region.
    /// Code that never ran does not count: reaching it ends the region.
    fn outs(&self, g: &Graph) -> Vec<Vec<Block>> {
        let mut outs: Vec<Vec<Block>> = g.loops.iter().map(|_| Vec::new()).collect();
        for &b in &g.order {
            let t = g.term(b);
            let (succs, n) = g.succs(t);
            let gone = n == 0 && !(t.op == Op::Deopt && t.aux == ExitTag::NeverRan as u16);
            let mut l = g.block(b).lp;
            while !l.is_none() {
                let d = &g.loops[l.idx()];
                let out = |s: &Block| *s == d.header || !g.loop_within(g.block(*s).lp, l);
                if gone || succs[..n].iter().any(out) {
                    outs[l.idx()].push(b);
                }
                l = d.parent;
            }
        }
        outs
    }

    /// Choose the checks that move to a loop's entry edge: those every
    /// iteration is certain to make, of a value the loop does not change,
    /// each in front of the outermost loop that holds for; and those of the
    /// parameters in `tables`.
    fn place(
        &mut self,
        g: &Graph,
        sites: &Sites,
        outs: &[Vec<Block>],
        tables: &[Option<(Check, u32)>],
        asked: &[Check],
    ) {
        self.moved.clear();
        for (p, t) in tables.iter().enumerate() {
            if let Some((check, _)) = t {
                let l = g.block(self.block_of[p]).lp;
                let entry = Val(g.inputs(check.v)[0]);
                self.moved.push((l, entry, *check));
            }
        }
        for c in g.checks.iter().chain(asked) {
            let home = self.block_of[c.v.idx()];
            let (mut at, mut l) = (c.block, g.block(c.block).lp);
            let mut best = None;
            while !l.is_none()
                && !g.loop_within(g.block(home).lp, l)
                && g.block(g.loops[l.idx()].header).nfwd == 1
                && certain(g, outs, at, l)
            {
                best = Some(l);
                at = g.loops[l.idx()].header;
                l = g.loops[l.idx()].parent;
            }
            let Some(l) = best else { continue };
            if sites.stay.contains(&g.entries(c.state).0)
                || (self.moved.iter()).any(|(m, v, o)| (*m, *v, o.want) == (l, c.v, c.want))
            {
                continue;
            }
            self.moved.push((l, c.v, *c));
        }
    }

    /// Resolve the loop parameters of a high-level graph, once: a parameter
    /// takes the type its uses demand when they agree, one of them runs on
    /// every iteration, and every value coming around the loop has it; its
    /// entry value is then checked on the entry edge unless it has the type
    /// already. Demands only drop, so this ends.
    pub(crate) fn types(&mut self, g: &Graph, sites: &Sites) {
        let n = g.insts.len();
        self.block_of.clear();
        self.block_of.resize(n, Block::NONE);
        for &b in &g.order {
            let d = g.block(b);
            self.block_of[d.start as usize..d.end as usize].fill(b);
        }
        let block_of = std::mem::take(&mut self.block_of);
        // What each pending parameter's uses demand: empty for none yet,
        // `ANY` once they disagree or nothing demands on every iteration.
        let mut demand = vec![TypeSet::empty(); n];
        let mut every = vec![false; n];
        let mut asked: Vec<Check> = Vec::new();
        // A loop's parameter; one that only passes a loop's value on is typed
        // by what it passes.
        let pending = |v: usize| {
            let header = g.block(block_of[v]).flags.contains(BlockFlags::LOOP_HEADER);
            g.insts[v].op == Op::Param && g.facts[v].pending() && header
        };
        for v in 0..n {
            let i = &g.insts[v];
            if !self.live(Val(v as u32), i) {
                continue;
            }
            let b = block_of[v];
            let state = match i.op {
                Op::Arith | Op::Compare | Op::GetIndex | Op::SetIndex => i.c,
                Op::Unm => i.b,
                _ => u32::MAX,
            };
            let mut want = |p: u32, set: TypeSet| {
                if !pending(p as usize) {
                    // A check the op's lowering will make, of a value the
                    // loop may not change.
                    let one = !matches!(set.unboxed(), Rep::None | Rep::Val);
                    if state != u32::MAX && one {
                        asked.push(Check {
                            v: Val(p),
                            want: Want::Type(set),
                            block: b,
                            state: Val(state),
                        });
                    }
                    return;
                }
                let d = &mut demand[p as usize];
                *d = if d.is_empty() || *d == set {
                    set
                } else {
                    TypeSet::ANY
                };
                let header = block_of[p as usize];
                let hd = g.block(header);
                every[p as usize] |= g.preds(header)[hd.nfwd as usize..]
                    .iter()
                    .all(|&latch| g.dominates(b, latch));
            };
            match i.op {
                Op::CheckType => want(i.a, TypeSet::from_bits_retain(i.aux & TypeSet::ANY.bits())),
                Op::Compare => {
                    if let Some(set) = compare::demand(i.aux) {
                        want(i.a, set);
                        want(i.b, set);
                    }
                }
                // An operand the site saw as one kind is held as it; one it
                // saw only as integers, 64-bit ones among them, as `I64`.
                Op::Arith | Op::Unm => {
                    let n = if i.op == Op::Unm { 1 } else { 2 };
                    for (k, shift) in arith::SEEN_SHIFT.into_iter().enumerate().take(n) {
                        match (i.aux >> shift) as u8 & 15 {
                            arith::SMALL => want(i.args()[k], TypeSet::SMALL),
                            arith::FLOAT => want(i.args()[k], TypeSet::FLOAT),
                            s if s & arith::BIG != 0 && TypeSet::INT.contains(arith::set_of(s)) => {
                                want(i.args()[k], TypeSet::INT)
                            }
                            _ => {}
                        }
                    }
                }
                Op::GetIndex if i.aux & ARRAY != 0 => {
                    want(i.b, TypeSet::SMALL);
                    if !pending(i.a as usize) {
                        want(i.a, TypeSet::TAB);
                    }
                }
                Op::SetIndex if i.aux & ARRAY != 0 => {
                    let r = g.run(i.a, i.b);
                    want(r[1], TypeSet::SMALL);
                    if !pending(r[0] as usize) {
                        want(r[0], TypeSet::TAB);
                    }
                }
                Op::GetIndex | Op::SetIndex => {}
                // Only number demands are resolved: a receiver's is none.
                Op::GetField | Op::SetField | Op::Concat | Op::Len => {}
                // An integer loop takes its operands as small integers; a
                // float loop converts what it is given.
                // The counter is held as the loop's kind.
                Op::ForMore => want(g.run(i.a, i.b)[0], Spec::of(i.aux).set()),
                Op::ForNext => want(i.a, Spec::of(i.aux).set()),
                Op::ForStart | Op::ForStep | Op::ForLimit | Op::ForSkip => {
                    if Spec::of(i.aux) == Spec::I32 {
                        g.uses(i, |u| {
                            if g.rep(u) == Rep::Val {
                                want(u.0, TypeSet::SMALL)
                            }
                        });
                    }
                }
                // No other op asks a type of an operand it would check.
                Op::K32
                | Op::K64
                | Op::KF64
                | Op::KObj
                | Op::Load
                | Op::Store
                | Op::LoadIdx
                | Op::StoreIdx
                | Op::Base
                | Op::Thread
                | Op::Arg
                | Op::SlotLoad
                | Op::SlotStore
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::And
                | Op::Or
                | Op::Xor
                | Op::Not
                | Op::Neg
                | Op::Shl
                | Op::Shr
                | Op::Sar
                | Op::SDiv
                | Op::UDiv
                | Op::ZExt32
                | Op::SExt32
                | Op::Trunc32
                | Op::Cmp
                | Op::Select
                | Op::AddOvf
                | Op::SubOvf
                | Op::MulOvf
                | Op::NegOvf
                | Op::FAdd
                | Op::FSub
                | Op::FMul
                | Op::FDiv
                | Op::FNeg
                | Op::FAbs
                | Op::FSqrt
                | Op::FFloor
                | Op::FCeil
                | Op::FCmp
                | Op::IToF
                | Op::LToF
                | Op::FToI
                | Op::FToL
                | Op::BoxI32
                | Op::BoxF64
                | Op::BoxPtr
                | Op::UnboxF64
                | Op::UnboxPtr
                | Op::Guard
                | Op::GuardNot
                | Op::Proved
                | Op::Deopt
                | Op::LazyExit
                | Op::FrameState
                | Op::Param
                | Op::Jump
                | Op::Br
                | Op::Ret
                | Op::CallHelper
                | Op::Call
                | Op::CallEntry
                | Op::CallDirect
                | Op::CallLevel
                | Op::TailCall
                | Op::TailEntry
                | Op::TailDirect
                | Op::Result
                | Op::IsType
                | Op::BoxI64
                | Op::UnboxI64
                | Op::ToF64
                | Op::DivFloor
                | Op::ModFloor
                | Op::LuaShl
                | Op::LuaShr
                | Op::FToIExact
                | Op::FToLExact
                | Op::LToI
                | Op::AbsOvf
                | Op::FIDiv
                | Op::FMod
                | Op::Barrier
                | Op::NewTable
                | Op::NewClosure
                | Op::GcCheck
                | Op::Truthy => {}
            }
        }
        // A receiver every iteration finds in one stable shape: its check,
        // by parameter.
        let mut tables: Vec<Option<(Check, u32)>> = vec![None; n];
        let outs = self.outs(g);
        for v in 0..n {
            let i = &g.insts[v];
            if !matches!(i.op, Op::GetField | Op::SetField) || !pending(i.a as usize) {
                continue;
            }
            let site = &sites.fields[i.aux as usize];
            let state = Val(if i.op == Op::GetField { i.b } else { i.c });
            let (p, block) = (i.a as usize, block_of[v]);
            let rec = site.cases[0].rec;
            let strings = site.string.found != super::sites::Found::None;
            let l = g.block(block_of[p]).lp;
            if site.n == 1
                && !strings
                && sites.shape_fact(rec) != 0
                && !sites.stay.contains(&g.entries(state).0)
                && g.block(block_of[p]).nfwd == 1
                && certain(g, &outs, block, l)
                && tables[p].is_none()
            {
                let check = Check {
                    v: Val(i.a),
                    want: Want::Shape(rec),
                    block,
                    state,
                };
                tables[p] = Some((check, rec));
            }
        }
        for v in 0..n {
            // Only a type a parameter is held unboxed for is checked on entry.
            let held =
                matches!(demand[v].unboxed(), Rep::I32 | Rep::F64) || demand[v] == TypeSet::INT;
            if !pending(v) || !every[v] || !held {
                demand[v] = TypeSet::ANY;
            }
            if demand[v] != TypeSet::ANY {
                tables[v] = None;
            }
        }
        // Types forward under the demands, dropping a demand a value coming
        // around does not meet, until none drops.
        loop {
            // A parameter nothing holds unboxed has the types its inputs
            // have: from nothing, growing, until nothing grows.
            self.ty.clear();
            self.ty.resize(n, TypeSet::empty());
            let mut grew = true;
            while std::mem::take(&mut grew) {
                for v in 0..n {
                    let i = &g.insts[v];
                    let was = self.ty[v];
                    self.ty[v] = match i.op {
                        Op::Param if tables[v].is_some() => TypeSet::TAB,
                        Op::Param if pending(v) && demand[v] != TypeSet::ANY => demand[v],
                        Op::Param if i.rep == Rep::Val => (g.inputs(Val(v as u32)).iter())
                            .enumerate()
                            .filter(|&(_, &x)| x != u32::MAX)
                            .fold(TypeSet::empty(), |s, (k, &x)| {
                                s | self.input(g, i, k, x).set
                            }),
                        Op::Arith if g.facts[v].pending() => {
                            arith::result(i.aux, self.ty[i.a as usize], Some(self.ty[i.b as usize]))
                        }
                        Op::Unm if g.facts[v].pending() => {
                            arith::result(i.aux, self.ty[i.a as usize], None)
                        }
                        Op::ForStart | Op::ForStep | Op::ForLimit | Op::ForNext
                            if g.facts[v].pending() =>
                        {
                            self.loop_kind(g, i).set()
                        }
                        Op::Param | Op::Arith | Op::Unm => g.facts[v].set,
                        // Every other op's type is its fact's.
                        Op::K32
                        | Op::K64
                        | Op::KF64
                        | Op::KObj
                        | Op::Load
                        | Op::Store
                        | Op::LoadIdx
                        | Op::StoreIdx
                        | Op::Base
                        | Op::Thread
                        | Op::Arg
                        | Op::SlotLoad
                        | Op::SlotStore
                        | Op::Add
                        | Op::Sub
                        | Op::Mul
                        | Op::And
                        | Op::Or
                        | Op::Xor
                        | Op::Not
                        | Op::Neg
                        | Op::Shl
                        | Op::Shr
                        | Op::Sar
                        | Op::SDiv
                        | Op::UDiv
                        | Op::ZExt32
                        | Op::SExt32
                        | Op::Trunc32
                        | Op::Cmp
                        | Op::Select
                        | Op::AddOvf
                        | Op::SubOvf
                        | Op::MulOvf
                        | Op::NegOvf
                        | Op::FAdd
                        | Op::FSub
                        | Op::FMul
                        | Op::FDiv
                        | Op::FNeg
                        | Op::FAbs
                        | Op::FSqrt
                        | Op::FFloor
                        | Op::FCeil
                        | Op::FCmp
                        | Op::IToF
                        | Op::LToF
                        | Op::FToI
                        | Op::FToL
                        | Op::BoxI32
                        | Op::BoxF64
                        | Op::BoxPtr
                        | Op::UnboxF64
                        | Op::UnboxPtr
                        | Op::Guard
                        | Op::GuardNot
                        | Op::Proved
                        | Op::Deopt
                        | Op::LazyExit
                        | Op::FrameState
                        | Op::Jump
                        | Op::Br
                        | Op::Ret
                        | Op::CallHelper
                        | Op::Call
                        | Op::CallEntry
                        | Op::CallDirect
                        | Op::CallLevel
                        | Op::TailCall
                        | Op::TailEntry
                        | Op::TailDirect
                        | Op::Result
                        | Op::CheckType
                        | Op::IsType
                        | Op::BoxI64
                        | Op::UnboxI64
                        | Op::ToF64
                        | Op::DivFloor
                        | Op::ModFloor
                        | Op::LuaShl
                        | Op::LuaShr
                        | Op::FToIExact
                        | Op::FToLExact
                        | Op::LToI
                        | Op::AbsOvf
                        | Op::FIDiv
                        | Op::FMod
                        | Op::Barrier
                        | Op::NewTable
                        | Op::NewClosure
                        | Op::GcCheck
                        | Op::Compare
                        | Op::Truthy
                        | Op::GetIndex
                        | Op::SetIndex
                        | Op::GetField
                        | Op::SetField
                        | Op::Concat
                        | Op::Len
                        | Op::ForStart
                        | Op::ForStep
                        | Op::ForLimit
                        | Op::ForSkip
                        | Op::ForMore
                        | Op::ForNext => g.facts[v].set,
                    };
                    grew |= self.ty[v] != was;
                }
            }
            let mut dropped = false;
            for v in 0..n {
                if !pending(v) || demand[v] == TypeSet::ANY {
                    continue;
                }
                let nfwd = g.block(block_of[v]).nfwd as usize;
                let around = &g.inputs(Val(v as u32))[nfwd..];
                if nfwd != 1
                    || around
                        .iter()
                        .any(|&x| !demand[v].contains(self.ty[x as usize]))
                {
                    demand[v] = TypeSet::ANY;
                    dropped = true;
                }
            }
            if !dropped {
                self.shapes(g, |v| tables[v].map(|(_, rec)| sites.shape_fact(rec)));
                for (v, t) in tables.iter_mut().enumerate() {
                    let Some((_, rec)) = *t else { continue };
                    let i = &g.insts[v];
                    let holds = |(k, &x): (usize, &u32)| {
                        let f = self.input(g, i, k, x);
                        let s = if f.shape != 0 {
                            f.shape
                        } else {
                            self.shape[x as usize]
                        };
                        TypeSet::TAB.contains(f.set) && s == sites.shape_fact(rec)
                    };
                    let inputs = g.inputs(Val(v as u32));
                    if !(inputs.iter().enumerate().skip(1)).all(holds) {
                        *t = None;
                        dropped = true;
                    }
                }
            }
            if !dropped {
                break;
            }
        }
        self.guarded.clear();
        self.wide.clear();
        for (v, &want) in demand.iter().enumerate() {
            if pending(v) && want == TypeSet::INT {
                self.wide.push(Val(v as u32));
            }
            if pending(v) && want != TypeSet::ANY {
                let entry = g.inputs(Val(v as u32))[0] as usize;
                if !want.contains(self.ty[entry]) {
                    self.guarded.push(Val(v as u32));
                }
            }
        }
        self.block_of = block_of;
        self.place(g, sites, &outs, &tables, &asked);
    }
}
