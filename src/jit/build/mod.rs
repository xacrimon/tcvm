//! Bytecode to the high-level graph. Registers are boxed SSA values in the
//! emitter's table: a join where predecessors disagree makes a parameter, a
//! loop header one for each live register its body assigns, pending until
//! the loop's types are resolved (`ir::analyse`). A site whose operands' facts
//! are final specialises as it is emitted; one that hangs on a loop
//! parameter stays generic, carrying what its feedback speculates.

pub(crate) mod cfg;
mod forin;
mod invert;
pub(crate) mod meta;
mod tables;
mod tbc;
mod vararg;

use cfg::{Cfg, RegSet};

use crate::dmm::Gc;
use crate::env::function::Prototype;
use crate::env::value::Value;
use crate::instruction::{ArithKind, Family, Instruction, Op as Bc, UpvalSource};
use crate::jit::backend::target::abi::REG_ARGS;
use crate::jit::compile::Bail;
use crate::jit::feedback as fb;
use crate::jit::ir::emit::Emitter;
use crate::jit::ir::fields::Field;
use crate::jit::ir::ops::{COMPARED, Cc, ExitKind, ExitTag, Heaps, Helper, Op};
use crate::jit::ir::sites::{Known, KnownLua};
use crate::jit::ir::table::{self, Key};
use crate::jit::ir::types::{Fact, FactFlags, Rep, TypeSet};
use crate::jit::ir::{Block, BlockFlags, HOME, Loop, Pool, SHARED, Val, Want};
use crate::jit::ir::{arith, compare};

fn is_call(op: Bc) -> bool {
    use Bc::*;
    let op = op.unquickened();
    matches!(op, CALL | CALL_R0 | CALL_R1 | CALLS | CALLS_R0 | CALLS_R1)
}

/// The number kind a generic op takes an operand as where its fact does not
/// say: what the site's form or feedback saw. In the op's `aux`, three bits
/// an operand.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Spec {
    I32,
    F64,
}

impl Spec {
    pub(crate) fn of(bits: u16) -> Spec {
        if bits & 7 == 0 { Spec::I32 } else { Spec::F64 }
    }

    pub(crate) fn set(self) -> TypeSet {
        match self {
            Spec::I32 => TypeSet::SMALL,
            Spec::F64 => TypeSet::FLOAT,
        }
    }

    /// The kind a fact decides, where it does.
    pub(crate) fn by_fact(f: Fact) -> Option<Spec> {
        if f.pending() || f.set.is_empty() {
            None
        } else if TypeSet::SMALL.contains(f.set) {
            Some(Spec::I32)
        } else if TypeSet::FLOAT.contains(f.set) {
            Some(Spec::F64)
        } else {
            None
        }
    }
}

/// A loop of the region's control flow: the function's for a function
/// region; for a loop region, its loop's and those inside it, entered at
/// the region's entry.
struct RLoop {
    header: u32,
    parent: Option<usize>,
    body: Vec<bool>,
    /// Edges back to the header.
    latches: u32,
    /// The registers the body writes.
    assigned: RegSet,
    ir: Loop,
    /// The header's parameters, by register.
    params: Vec<(u8, Val)>,
}

/// What a compile assumes of the runtime, which install registers the
/// region with where emitted code rests on it (`Sites::deps_used`).
pub(crate) enum Dep<'gc> {
    /// The class keeps these metamethods.
    Class(crate::env::MtCache<'gc>, crate::env::MetamethodBits),
    /// A watched holder's shape keeps these groups (`jit::deps`).
    Shape(crate::env::Shape<'gc>, u64),
    /// The type's metatable stays.
    TypeMt(Gc<'gc, crate::lua::TypeMt<'gc>>),
    /// The slot's kind, and the shape of its tables, stay.
    Field(crate::env::shape::Field<'gc>),
    /// The closures of the prototype agree on this by-value upvalue.
    Upval(Gc<'gc, Prototype<'gc>>, u8),
    /// The table, a namespace install watches, keeps these groups.
    Table(crate::env::Table<'gc>, u64),
}

struct Builder<'a, 'gc> {
    e: &'a mut Emitter,
    pool: &'a mut Pool,
    /// For the type metatables, and looking a shape's transitions up;
    /// nothing is written.
    ctx: crate::Context<'gc>,
    mc: &'a crate::dmm::Mutation<'gc>,
    /// The dependencies the site records rest on, by `Sites::deps_used`'s
    /// index.
    deps: Vec<Dep<'gc>>,
    /// Whether the strings' arithmetic is the library's, decided at the
    /// first arithmetic site that saw a string.
    string_arith: Option<bool>,
    cfg: &'a Cfg,
    /// The region's control flow: the bytecode's blocks, then the copies
    /// and headers `invert` added; and the bytecode block each stands for.
    flow: Vec<cfg::BcBlock>,
    of: Vec<u32>,
    /// The closure the compile is for: another of the prototype may run the
    /// code.
    closure: crate::env::function::LuaFn<'gc>,
    proto: Gc<'gc, Prototype<'gc>>,
    loops: Vec<RLoop>,
    /// A bytecode block's innermost loop.
    loop_of: Vec<Option<usize>>,
    /// The loop a bytecode block heads.
    heads: Vec<Option<usize>>,
    /// The graph block forward edges into a bytecode block enter.
    blocks: Vec<Block>,
    /// A loop region's blocks: those of the loop holding its entry. A block
    /// it reaches outside them only leaves (`ExitTag::Leave`).
    within: Option<Vec<bool>>,
    /// The bytecode block and instruction being emitted.
    bb: u32,
    pc: u32,
    /// The frame state before the instruction at `pc`, once an exit needs it.
    state: Val,
    /// The shapes the site records name: those the code compares with
    /// (`Sites::kept`) the region keeps alive.
    shapes: Vec<crate::env::Shape<'gc>>,
    /// The instruction being emitted made a call no bytecode shows (a
    /// metamethod's): a lazy exit follows it.
    lazy_after: bool,
    /// The holder's slot the walk under way found, for its type.
    holder_slot: Option<crate::env::shape::Field<'gc>>,
    /// The prototypes of known Lua callees (`KnownLua::index`).
    protos: Vec<Gc<'gc, Prototype<'gc>>>,
    /// The closures the region makes, each with its prototype.
    made: Vec<(Val, Gc<'gc, Prototype<'gc>>)>,
    /// The instructions compiled as a deopt for want of code.
    missing: Vec<Bc>,
    /// Where the values up to the thread's `top` start, after a call that
    /// wanted all its results: for the instruction that takes them.
    open_top: Option<u8>,
}

/// What a build gives beside the graph: the shapes its site records name,
/// the instructions it has no code for, the dependencies, and the known
/// callees' prototypes.
pub(crate) type Built<'gc> = (
    Vec<crate::env::Shape<'gc>>,
    Vec<Bc>,
    Vec<Dep<'gc>>,
    Vec<Gc<'gc, Prototype<'gc>>>,
);

/// Build the region of `proto` entered at `entry_pc` into `e`, which was
/// reset. A region the builder cannot make sets the emitter's bail.
pub(crate) fn build<'gc>(
    e: &mut Emitter,
    pool: &mut Pool,
    ctx: crate::Context<'gc>,
    cfg: &Cfg,
    closure: crate::env::function::LuaFn<'gc>,
    entry_pc: u32,
) -> Built<'gc> {
    let root = cfg.block_of[entry_pc as usize];
    // The loops around a loop region's own have entries of their own, which
    // enter it the ordinary way: reached from here, they would enter it twice.
    let within = (cfg.code[entry_pc as usize].op() != Bc::FUNC)
        .then(|| cfg.loop_of[root as usize])
        .flatten()
        .map(|l| cfg.loops[l].body.clone());
    let mut flow = invert::Flow::new(cfg, root, within);
    flow.invert(cfg);
    let invert::Flow {
        blocks: flow,
        of,
        within,
        root,
    } = flow;
    let nb = flow.len();
    let (rpo, order) = cfg::rpo_of(&flow, root, within.as_deref());
    let mut b = Builder {
        e,
        pool,
        ctx,
        mc: ctx.mutation(),
        deps: Vec::new(),
        string_arith: None,
        lazy_after: false,
        cfg,
        flow,
        of,
        closure,
        proto: closure.proto,
        loops: Vec::new(),
        loop_of: vec![None; nb],
        heads: vec![None; nb],
        blocks: Vec::new(),
        within,
        bb: root,
        pc: entry_pc,
        state: Val::NONE,
        shapes: Vec::new(),
        holder_slot: None,
        protos: Vec::new(),
        made: Vec::new(),
        missing: Vec::new(),
        open_top: None,
    };
    if !b.find_loops(root, &rpo, &order) {
        b.e.bail(Bail::Unsupported("irreducible control flow"));
    }
    b.blocks = (0..nb).map(|_| b.e.new_block()).collect();
    for &bb in &rpo {
        if b.e.bail.is_some() {
            break;
        }
        b.block(bb, bb == root, entry_pc);
    }
    (b.shapes, b.missing, b.deps, b.protos)
}

impl<'gc> Builder<'_, 'gc> {
    /// The loops of the control flow from `root`; false where it is
    /// irreducible.
    fn find_loops(&mut self, root: u32, rpo: &[u32], order: &[usize]) -> bool {
        let blocks = std::mem::take(&mut self.flow);
        let found = self.find_loops_in(&blocks, root, rpo, order);
        self.flow = blocks;
        found
    }

    fn find_loops_in(
        &mut self,
        blocks: &[cfg::BcBlock],
        root: u32,
        rpo: &[u32],
        order: &[usize],
    ) -> bool {
        let nb = blocks.len();
        let mut idom = vec![u32::MAX; nb];
        idom[root as usize] = root;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo[1..] {
                let mut new = u32::MAX;
                for &p in &blocks[b as usize].preds {
                    if idom[p as usize] == u32::MAX {
                        continue;
                    }
                    let (mut x, mut y) = (if new == u32::MAX { p } else { new }, p);
                    while x != y {
                        while order[x as usize] > order[y as usize] {
                            x = idom[x as usize];
                        }
                        while order[y as usize] > order[x as usize] {
                            y = idom[y as usize];
                        }
                    }
                    new = x;
                }
                if idom[b as usize] != new {
                    idom[b as usize] = new;
                    changed = true;
                }
            }
        }
        for &b in rpo {
            if self.leaves(b) {
                continue;
            }
            for &h in &blocks[b as usize].succs {
                if order[h as usize] > order[b as usize] {
                    continue;
                }
                let mut d = b;
                while d != h && d != root {
                    d = idom[d as usize];
                }
                if d != h {
                    return false;
                }
                let li = *self.heads[h as usize].get_or_insert_with(|| {
                    let mut body = vec![false; nb];
                    body[h as usize] = true;
                    self.loops.push(RLoop {
                        header: h,
                        parent: None,
                        body,
                        latches: 0,
                        assigned: RegSet::EMPTY,
                        ir: Loop::NONE,
                        params: Vec::new(),
                    });
                    self.loops.len() - 1
                });
                self.loops[li].latches += 1;
                let mut stack = vec![b];
                while let Some(x) = stack.pop() {
                    if std::mem::replace(&mut self.loops[li].body[x as usize], true) {
                        continue;
                    }
                    let preds = &blocks[x as usize].preds;
                    stack.extend(preds.iter().filter(|&&p| order[p as usize] != usize::MAX));
                }
            }
        }
        // A block's innermost loop is the smallest holding it; a loop's
        // parent the smallest other holding its header.
        let size = |l: &RLoop| l.body.iter().filter(|&&x| x).count();
        let sizes: Vec<usize> = self.loops.iter().map(size).collect();
        let smallest = |b: usize, but: Option<usize>| {
            (0..sizes.len())
                .filter(|&l| Some(l) != but && self.loops[l].body[b])
                .filter(|&l| but.is_none_or(|i| sizes[l] > sizes[i]))
                .min_by_key(|&l| sizes[l])
        };
        let inner: Vec<Option<usize>> = (0..nb).map(|b| smallest(b, None)).collect();
        self.loop_of = inner;
        let parents: Vec<Option<usize>> = (0..sizes.len())
            .map(|l| smallest(self.loops[l].header as usize, Some(l)))
            .collect();
        for (l, parent) in parents.into_iter().enumerate() {
            self.loops[l].parent = parent;
        }
        for l in 0..sizes.len() {
            let mut assigned = RegSet::EMPTY;
            for (b, _) in (self.loops[l].body.iter().enumerate()).filter(|(_, x)| **x) {
                for pc in blocks[b].start..blocks[b].end {
                    let i = self.cfg.code[pc as usize];
                    let ud = cfg::use_def(&self.proto, i, self.cfg.nregs);
                    assigned.union(&ud.defs);
                    // Written on their jump's edge only.
                    let a = i.a() as usize;
                    match i.op() {
                        Bc::FORLOOP | Bc::FORLOOP_I | Bc::FORLOOP_F => {
                            assigned.insert(a + 2);
                            assigned.insert(a + 3);
                        }
                        Bc::JTSET | Bc::JFSET => assigned.insert(a),
                        // Closures the callee runs may assign them.
                        _ if is_call(i.op()) => {
                            let open = &self.cfg.open_in[pc as usize];
                            assigned.union(&open.meet(&self.cfg.written));
                        }
                        _ => {}
                    }
                }
            }
            self.loops[l].assigned = assigned;
        }
        true
    }

    // --- registers and states ---------------------------------------------

    fn reg(&self, r: u8) -> Val {
        Val(self.e.table.get(Key::reg(r as u32)))
    }

    /// Not past an exit, which closed the block: the table's next change is
    /// the next block's.
    fn set(&mut self, r: u8, v: Val) {
        if !self.e.cur.is_none() {
            self.e.table.set(Key::reg(r as u32), v.0);
        }
    }

    fn live(&self, pc: u32) -> RegSet {
        self.cfg.live_in[pc as usize]
    }

    /// The frame state before the instruction being emitted: the live
    /// registers, those whose slot still holds its value marked.
    fn state(&mut self) -> Val {
        if self.state.is_none() {
            self.state = self.state_at(self.pc);
        }
        self.state
    }

    fn state_at(&mut self, pc: u32) -> Val {
        let entries: Vec<(u32, Val)> = (self.live(pc).iter())
            .map(|r| {
                let v = self.reg(r as u8);
                let home = self.e.slot_holds(r as u16, v);
                (r as u32 | if home { HOME } else { 0 }, v)
            })
            .collect();
        self.e
            .frame_state(pc, ExitKind::Before, Val::NONE, &entries)
    }

    /// The address of register `r`'s slot.
    fn slot_addr(&mut self, r: u8) -> Val {
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let k = self.e.k64(Rep::I64, 8 * r as u64);
        self.e.op2(Op::Add, Rep::I64, base, k)
    }

    /// A Lua call: its state names the registers below the
    /// header that outlive it and whose slots hold them, which the
    /// collector keeps. One a cell may be open on is stored first, for the
    /// closures that read it, and read again after if one may assign it.
    fn call(&mut self, i: Instruction) {
        self.call_op(i);
        if self.e.cur.is_none() || self.e.bail.is_some() {
            return;
        }
        let open = self.cfg.open_in[self.pc as usize];
        for r in open.meet(&self.cfg.written).iter() {
            let v = self.e.emit(Op::SlotLoad, Rep::Val, r as u16, 0, 0, 0);
            self.set(r as u8, v);
        }
    }

    fn call_op(&mut self, i: Instruction) {
        let (a, b, c) = (i.a(), i.b(), i.c());
        let calls = matches!(i.op(), Bc::CALLS | Bc::CALLS_R0 | Bc::CALLS_R1);
        let v = self.reg(if calls { i.e() as u8 } else { a });
        let (callee, known) = match self.constant_callee(v) {
            Some(known) => (v, known),
            None => self.known_callee(v),
        };
        if calls || callee != v {
            self.set(a, callee);
        }
        let end = match b {
            0 => match self.open_top.take() {
                Some(t) => t,
                None => return self.deopt(ExitTag::Unsupported),
            },
            _ => a + 4 + (b - 1),
        };
        let Some(site) = self.e.sites.call(crate::jit::ir::sites::CallSite {
            a,
            b,
            c,
            pc: self.pc,
            known,
        }) else {
            return self.e.bail(Bail::TooLarge);
        };
        let after = self.cfg.live_in[self.pc as usize + 1];
        let open = self.cfg.open_in[self.pc as usize];
        if open.iter().any(|r| r >= a as usize) {
            crate::jit::bug!("a cell open in the window of the call at {}", self.pc);
        }
        self.store_open(0);
        let entries: Vec<(u32, Val)> = (after.iter().filter(|&r| r < a as usize))
            .map(|r| {
                let v = self.reg(r as u8);
                let mark = if open.contains(r) && self.cfg.written.contains(r) {
                    SHARED
                } else if open.contains(r) || self.e.slot_holds(r as u16, v) {
                    HOME
                } else {
                    0
                };
                (r as u32 | mark, v)
            })
            .collect();
        let fs = (self.e).frame_state(self.pc, ExitKind::Before, Val::NONE, &entries);
        let at = self.e.g.extra.len() as u32;
        self.e.g.extra.push(callee.0);
        for r in a + 4..end {
            let v = self.reg(r);
            self.e.g.extra.push(v.0);
        }
        let n = self.e.g.extra.len() as u32 - at;
        let v = self.e.emit(Op::Call, Rep::Val, site, at, n, fs.0);
        // The header's registers no result lands in hold what the call left
        // there, which nothing reads; a register live past it all the same
        // (a conditional move's untaken edge) takes nil.
        if c != 0 {
            let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
            for r in (a + c - 1).max(a)..(a + 4).max(a + c - 1) {
                if after.contains(r as usize) {
                    self.set(r, nil);
                }
            }
        }
        match c {
            1 => {}
            2 => self.set(a, v),
            _ => {
                let count = self.e.emit(Op::Result, Rep::I64, 1, v.0, 0, 0);
                let at = self.e.emit(Op::Result, Rep::Ptr, 2, v.0, 0, 0);
                if c == 0 {
                    let list = [v, count, at];
                    self.e.call(Helper::LandResults, a as u32, &list);
                    // What landed is in the slots, up to `top`.
                    for r in after.iter().filter(|&r| r >= a as usize) {
                        let x = self.e.emit(Op::SlotLoad, Rep::Val, r as u16, 0, 0, 0);
                        self.set(r as u8, x);
                    }
                    self.open_top = Some(a);
                    return;
                }
                self.set(a, v);
                let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
                for k in 1..c - 1 {
                    // A word past the results is inside the stack.
                    let ki = self.e.k64(Rep::I64, k as u64);
                    let field = crate::jit::ir::fields::Field::StackItem as u16;
                    let x = self
                        .e
                        .emit(Op::LoadIdx, Rep::Val, field, at.0, ki.0, u32::MAX);
                    let has = self.e.cmp(Op::Cmp, Cc::Gt, count, ki);
                    let r = self.e.emit(Op::Select, Rep::Val, 0, has.0, x.0, nil.0);
                    self.set(a + k, r);
                }
            }
        }
    }

    /// `return R[a](R[a+4], ...)`. Every test that can fail comes first,
    /// leaving to the interpreter's `TAILCALL`; then the frame's cells are
    /// closed, and the callee takes the frame's place (`Op::TailCall`). A
    /// native is called and its results returned.
    fn tail_call(&mut self, i: Instruction) {
        let (a, b) = (i.a(), i.b());
        // A vararg function's frame is not where its caller put it.
        if self.proto.is_vararg {
            return self.deopt(ExitTag::Leave);
        }
        let v = self.reg(a);
        let (callee, known) = match self.constant_callee(v) {
            Some(known) => (v, known),
            None => self.known_callee(v),
        };
        if callee != v {
            self.set(a, callee);
        }
        let end = match b {
            0 => match self.open_top.take() {
                Some(t) => t,
                None => return self.deopt(ExitTag::Unsupported),
            },
            _ => a + 4 + (b - 1),
        };
        let state = self.state();
        let callee = match known {
            Known::Native(_) => return self.tail_native(i, callee, known),
            Known::Lua(k) if k.vararg => return self.deopt(ExitTag::Leave),
            Known::Lua(_) => callee,
            Known::None => {
                let f = self
                    .e
                    .check_type(callee, TypeSet::FUN, ExitTag::Leave, state);
                let kind = self.e.load(Field::FnKind, f, 0);
                let zero = self.e.k32(Rep::I32, 0);
                let fixed = self.e.cmp(Op::Cmp, Cc::Eq, kind, zero);
                let tag = ExitTag::Leave as u16;
                (self.e).emit(Op::Guard, Rep::None, tag, fixed.0, state.0, u32::MAX);
                callee
            }
        };
        let Some(site) = self.e.sites.call(crate::jit::ir::sites::CallSite {
            a,
            b,
            c: 0,
            pc: self.pc,
            known,
        }) else {
            return self.e.bail(Bail::TooLarge);
        };
        let args: Vec<u32> = (a + 4..end).map(|r| self.reg(r).0).collect();
        self.close_all();
        if self.e.cur.is_none() {
            return;
        }
        let at = self.e.g.extra.len() as u32;
        self.e.g.extra.push(callee.0);
        self.e.g.extra.extend(args);
        let n = self.e.g.extra.len() as u32 - at;
        self.e.emit(Op::TailCall, Rep::None, site, at, n, state.0);
    }

    /// A native in tail position: the frame's cells closed first, as the
    /// interpreter does, then the call, and its results returned from where
    /// it left them.
    fn tail_native(&mut self, i: Instruction, callee: Val, known: Known) {
        let (a, b) = (i.a(), i.b());
        if b == 0 {
            return self.deopt(ExitTag::Leave);
        }
        let Some(site) = self.e.sites.call(crate::jit::ir::sites::CallSite {
            a,
            b,
            c: 0,
            pc: self.pc,
            known,
        }) else {
            return self.e.bail(Bail::TooLarge);
        };
        let args: Vec<u32> = (a + 4..a + 4 + (b - 1)).map(|r| self.reg(r).0).collect();
        self.close_all();
        if self.e.cur.is_none() {
            return;
        }
        // Nothing of the frame outlives the call.
        let fs = (self.e).frame_state(self.pc, ExitKind::Before, Val::NONE, &[]);
        let at = self.e.g.extra.len() as u32;
        self.e.g.extra.push(callee.0);
        self.e.g.extra.extend(args);
        let n = self.e.g.extra.len() as u32 - at;
        let v = self.e.emit(Op::Call, Rep::Val, site, at, n, fs.0);
        let count = self.e.emit(Op::Result, Rep::I64, 1, v.0, 0, 0);
        let at = self.e.emit(Op::Result, Rep::Ptr, 2, v.0, 0, 0);
        self.e.emit(Op::Ret, Rep::None, 0, v.0, count.0, at.0);
    }

    /// Close every cell of the frame for a tail call, which also drops the
    /// mark a closed `<close>` scope left: the header is the callee's next.
    fn close_all(&mut self) {
        let open = self.cfg.open_in[self.pc as usize];
        let tbc = self
            .cfg
            .code
            .iter()
            .any(|w| matches!(w.op(), Bc::TBC | Bc::TFORPREP));
        if open.iter().next().is_none() && !tbc {
            return;
        }
        use crate::vm::frame::flag;
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let flags = self.e.load(Field::FrameFlags, base, 0);
        let mask = self.e.k64(
            Rep::I64,
            flag::HAS_OPEN | if tbc { flag::HAS_TBC } else { 0 },
        );
        let set = self.e.op2(Op::And, Rep::I64, flags, mask);
        let zero = self.e.k64(Rep::I64, 0);
        let any = self.e.cmp(Op::Cmp, Cc::Ne, set, zero);
        let mut on = self.e.new_join::<0>();
        let arm = self.e.fork_or_leave(any, false, &mut on, []);
        if self.e.arm(arm) {
            self.store_open(0);
            self.e
                .call(Helper::Close, crate::jit::helpers::CLOSE_TAIL, &[]);
            self.e.leave(&mut on, []);
        }
        self.e.join(on);
    }

    /// Store the registers from `a` up a cell may be open on.
    fn store_open(&mut self, a: u8) {
        let open = self.cfg.open_in[self.pc as usize];
        for r in open.iter().filter(|&r| r >= a as usize) {
            let v = self.reg(r as u8);
            self.e.emit(Op::SlotStore, Rep::None, r as u16, v.0, 0, 0);
        }
    }

    /// Close the cells open from `R[a]` up, behind the to-be-closed
    /// variables pending there (`close_pending`).
    fn close(&mut self, a: u8) {
        let open = self.cfg.open_in[self.pc as usize];
        if !open.iter().any(|r| r >= a as usize) {
            return;
        }
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let flags = self.e.load(Field::FrameFlags, base, 0);
        let mask = self.e.k64(Rep::I64, crate::vm::frame::flag::HAS_OPEN);
        let set = self.e.op2(Op::And, Rep::I64, flags, mask);
        let zero = self.e.k64(Rep::I64, 0);
        let any = self.e.cmp(Op::Cmp, Cc::Ne, set, zero);
        let mut on = self.e.new_join::<0>();
        let arm = self.e.fork_or_leave(any, false, &mut on, []);
        if self.e.arm(arm) {
            self.store_open(a);
            self.e.call(Helper::Close, a as u32, &[]);
            self.e.leave(&mut on, []);
        }
        self.e.join(on);
    }

    /// `R[a] = closure(prototypes[d])`, its upvalues as `new_closure` takes
    /// them. A cell opened here reads its slot only once something else runs,
    /// which stores the register first.
    fn new_closure(&mut self, pc: u32, i: Instruction) {
        let a = i.a();
        let child = self.proto.prototypes[i.d() as usize];
        let mut own = 0;
        let mut run = vec![(self.e).k64(Rep::I64, Gc::as_ptr(child) as usize as u64).0];
        for (k, desc) in child.upvalue_desc.iter().enumerate() {
            let v = match desc.source {
                UpvalSource::ParentLocal(r) if desc.by_value && r == a => {
                    own = k as u16 + 1;
                    continue;
                }
                UpvalSource::ParentLocal(r) if desc.by_value => self.reg(r),
                UpvalSource::ParentLocal(r) => self.e.call(Helper::OpenUpval, r as u32, &[]),
                UpvalSource::ParentUpvalue(up) => {
                    let field = if desc.by_value {
                        Field::Upval
                    } else {
                        Field::UpvalCell
                    };
                    let c = self.closure();
                    self.e.load(field, c, up as u32)
                }
            };
            run.push(v.0);
        }
        if child.feedback.compared_all() {
            own |= COMPARED;
        }
        let (at, n) = (self.e.g.extra.len() as u32, run.len() as u32);
        self.e.g.extra.extend(run);
        let f = self.e.emit(Op::NewClosure, Rep::Val, own, at, n, 0);
        self.made.push((f, child));
        self.set(a, f);
        let after = self.state_at(pc + 1);
        let tag = ExitTag::Gc as u16;
        self.e.emit(Op::GcCheck, Rep::None, tag, after.0, 0, 0);
    }

    /// `RETURN` of `b - 1` results from `R[a]` on, or of those up to `top`.
    /// The results are stored behind the close: their slots may be cells'.
    fn ret(&mut self, i: Instruction) {
        let (a, b) = (i.a(), i.b());
        match b {
            0 => self.none_pending(),
            _ => self.close_pending(0),
        }
        if self.e.cur.is_none() {
            return;
        }
        self.close(0);
        if self.e.cur.is_none() {
            return;
        }
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let zero = self.e.k64(Rep::I64, 0);
        let (end, count) = match b {
            0 => match self.open_top.take() {
                Some(t) => (t, self.e.count_to_top(base, a as u32)),
                None => return self.deopt(ExitTag::Unsupported),
            },
            _ => (a + b - 1, self.e.k64(Rep::I64, b as u64 - 1)),
        };
        let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
        let first = if end > a {
            self.reg(a)
        } else if b == 0 {
            // The first of those up to `top`, which may be none.
            let x = self.reg(a);
            let has = self.e.cmp(Op::Cmp, Cc::Gt, count, zero);
            self.e.emit(Op::Select, Rep::Val, 0, has.0, x.0, nil.0)
        } else {
            nil
        };
        for r in a + 1..end {
            let v = self.reg(r);
            self.e.emit(Op::SlotStore, Rep::None, r as u16, v.0, 0, 0);
        }
        let at = self.slot_addr(a);
        self.e.emit(Op::Ret, Rep::None, 0, first.0, count.0, at.0);
    }

    /// The callee of the call at this pc by what the site saw, where no
    /// guard on it failed: one function, behind an identity check, which
    /// stands for `callee`; or closures of one prototype, behind a check of
    /// that. Both leave with `Const`.
    fn known_callee(&mut self, callee: Val) -> (Val, Known) {
        let pc = self.pc as usize;
        let unknown = (callee, Known::None);
        let Some(word) = self.proto.feedback.callee(pc).map(|c| c.get()) else {
            return unknown;
        };
        if word == 0
            || word == crate::env::feedback::MEGAMORPHIC
            || self.proto.feedback.bits(pc) & fb::CONST_MISS != 0
        {
            return unknown;
        }
        let state = self.state();
        let guard = |b: &mut Self, same: Val| {
            let tag = ExitTag::Const as u16;
            (b.e).emit(Op::Guard, Rep::None, tag, same.0, state.0, u32::MAX);
        };
        if let Some(p) = crate::env::feedback::slot_proto(word) {
            let f = self
                .e
                .check_type(callee, TypeSet::FUN, ExitTag::Const, state);
            // A native's word there is never a prototype's address.
            let has = self.e.load(Field::FnProto, f, 0);
            let lua = self.known_lua(p, 0);
            let k = self.e.k64(Rep::Ptr, lua.proto);
            let same = self.e.cmp(Op::Cmp, Cc::Eq, has, k);
            guard(self, same);
            return (callee, Known::Lua(lua));
        }
        // SAFETY: a callee word without bit 0 holds a live function's bits.
        let f = unsafe { Value::from_raw(word) };
        let Some(known) = self.function(f) else {
            return unknown;
        };
        let k = self.konst(f);
        self.e.note(callee, Want::Const(k), state);
        let same = self.e.cmp(Op::Cmp, Cc::Eq, callee, k);
        guard(self, same);
        (k, known)
    }

    /// What a call of constant `v` knows, none where it is no function.
    fn function(&mut self, v: Value<'gc>) -> Option<Known> {
        let f = v.get_function()?;
        let cell = v.to_raw() & crate::vm::frame::PTR_MASK;
        Some(match f.as_lua() {
            Some(f) => Known::Lua(self.known_lua(f.proto, cell)),
            None => Known::Native(cell),
        })
    }

    fn known_lua(&mut self, p: Gc<'gc, Prototype<'gc>>, cell: u64) -> KnownLua {
        let index = (self.protos.iter().position(|q| Gc::ptr_eq(*q, p))).unwrap_or_else(|| {
            self.protos.push(p);
            self.protos.len() - 1
        });
        KnownLua {
            cell,
            // As a closure holds it: the box.
            proto: (Gc::as_ptr(p) as usize - Gc::<Prototype<'_>>::VALUE_OFFSET) as u64,
            index: index as u32,
            params: p.num_params,
            vararg: p.is_vararg,
        }
    }

    /// The function `callee` is on every path that does not leave: a
    /// constant, or a field load whose every arm the walk answered with that
    /// constant (its record pinned so, `FieldSite::pinned`). The region's
    /// dependencies keep it: no identity check. Or a closure the region
    /// made, known by its prototype.
    fn constant_callee(&mut self, callee: Val) -> Option<Known> {
        use crate::jit::ir::sites::{Form, Found};
        if let Some(&(_, p)) = self.made.iter().find(|m| m.0 == callee) {
            return Some(Known::Lua(self.known_lua(p, 0)));
        }
        let i = *self.e.g.inst(callee);
        let word = match i.op {
            Op::KObj => self.pool.words[i.a as usize],
            Op::GetField => {
                let site = &self.e.sites.fields[i.aux as usize];
                let walks = (site.cases[..site.n as usize].iter())
                    .map(|c| (c.form == Form::Inherit).then_some(c.walk))
                    .chain((site.string.found != Found::None).then_some(Some(site.string)));
                let mut word = None;
                for w in walks {
                    let w = w.filter(|w| w.found == Found::Const)?;
                    if word.is_some_and(|x| x != w.value) {
                        return None;
                    }
                    word = Some(w.value);
                }
                word?
            }
            _ => return None,
        };
        // SAFETY: a constant's word, which the pool keeps.
        let known = self.function(unsafe { Value::from_raw(word) })?;
        if i.op == Op::GetField {
            self.e.sites.fields[i.aux as usize].pinned = true;
        }
        Some(known)
    }

    fn deopt(&mut self, tag: ExitTag) {
        if tag == ExitTag::Unsupported {
            self.missing.push(self.cfg.code[self.pc as usize].op());
        }
        let s = self.state();
        self.e.emit(Op::Deopt, Rep::None, tag as u16, s.0, 0, 0);
    }

    fn konst(&mut self, v: Value<'_>) -> Val {
        let set = TypeSet::of(v);
        if TypeSet::HEAP.contains(set) {
            let k = self.pool.intern(v.to_raw());
            self.e.emit(Op::KObj, Rep::Val, set.bits(), k, 0, 0)
        } else {
            self.e.k64(Rep::Val, v.to_raw())
        }
    }

    /// A helper's result, or an exit where it failed: the interpreter runs
    /// the instruction, which the helper left untouched.
    fn helped(&mut self, h: Helper, imm: u32, args: &[Val]) -> Val {
        let state = self.state();
        self.e.helped(h, imm, args, state)
    }

    // --- blocks -----------------------------------------------------------

    /// The graph block an edge from the block being emitted to bytecode
    /// block `to` enters. A back edge passes the header's parameters their
    /// values first.
    fn target(&mut self, to: u32) -> Block {
        if let Some(l) = self.heads[to as usize]
            && self.loops[l].body[self.bb as usize]
        {
            let head = self.e.g.loops[self.loops[l].ir.idx()].header;
            let k = self.e.next_pred(head);
            for n in 0..self.loops[l].params.len() {
                let (r, p) = self.loops[l].params[n];
                let v = self.reg(r);
                self.e.set_input(p, k, v);
            }
            return head;
        }
        self.blocks[to as usize]
    }

    fn jump(&mut self, to: u32) {
        let t = self.target(to);
        self.e.jump(t);
    }

    /// Branch on `c` to bytecode block `yes`, else `no`.
    fn br(&mut self, c: Val, yes: u32, no: u32) {
        // Decided first: an edge that is not taken passes nothing.
        match self.e.known(c) {
            Some(taken) => self.jump(if taken { yes } else { no }),
            None if yes == no => self.jump(yes),
            None => {
                let (t, f) = (self.target(yes), self.target(no));
                self.e.br(c, t, f);
            }
        }
    }

    /// Whether bytecode block `bb` is outside a loop region's loop.
    fn leaves(&self, bb: u32) -> bool {
        self.within.as_ref().is_some_and(|w| !w[bb as usize])
    }

    fn ir_loop(&self, bb: u32) -> Loop {
        self.loop_of[bb as usize].map_or(Loop::NONE, |l| self.loops[l].ir)
    }

    fn block(&mut self, bb: u32, root: bool, entry_pc: u32) {
        let blk = &self.flow[bb as usize];
        let (start, end) = (if root { entry_pc } else { blk.start }, blk.end);
        let head = self.heads[bb as usize];
        // What forward edges enter is outside the loop the block heads.
        let outer = match head {
            Some(l) => (self.loops[l].parent).map_or(Loop::NONE, |p| self.loops[p].ir),
            None => self.ir_loop(bb),
        };
        if !self
            .e
            .begin(self.blocks[bb as usize], outer, 0, BlockFlags::empty())
        {
            return;
        }
        (self.bb, self.pc, self.state, self.open_top) = (bb, start, Val::NONE, None);
        if root {
            let func = self.cfg.code[start as usize].op() == Bc::FUNC && !self.proto.is_vararg;
            let params = 0..if func {
                self.proto.num_params.min(REG_ARGS) as usize
            } else {
                0
            };
            for r in self.live(start).iter() {
                // A function's first parameters come in registers.
                let op = if params.contains(&r) {
                    Op::Arg
                } else {
                    Op::SlotLoad
                };
                let v = self.e.emit(op, Rep::Val, r as u16, 0, 0, 0);
                self.set(r as u8, v);
            }
        } else {
            self.join(start, outer);
        }
        if self.leaves(bb) {
            return self.deopt(ExitTag::Leave);
        }
        if let Some(l) = head {
            // The loop's entry state, for what moves in front of it.
            let state = self.state();
            let header = self.e.new_block();
            // Every heap, until loops' write summaries are computed.
            let lp = self.e.new_loop(header, outer, Heaps::ALL, state);
            self.loops[l].ir = lp;
            self.e.jump(header);
            let latches = self.loops[l].latches;
            self.e.begin(header, lp, latches, BlockFlags::LOOP_HEADER);
            let pending = Fact {
                set: TypeSet::ANY,
                flags: FactFlags::PENDING,
                shape: 0,
            };
            let live = self.live(start);
            let assigned = self.loops[l].assigned;
            for r in live.iter().filter(|&r| assigned.contains(r)) {
                let v = self.reg(r as u8);
                let p = self.e.param(Rep::Val, Some(pending), &[v]);
                self.set(r as u8, p);
                self.loops[l].params.push((r as u8, p));
            }
            self.state = Val::NONE;
        }
        if self.cfg.never_ran[self.of[bb as usize] as usize] {
            return self.deopt(ExitTag::NeverRan);
        }
        for pc in start..end {
            (self.pc, self.state) = (pc, Val::NONE);
            let i = self.cfg.code[pc as usize];
            if self.proto.feedback.bits(pc as usize) & fb::MOVED != 0 {
                self.e.sites.stay.push(pc);
            }
            self.inst(pc, i);
            if self.e.cur.is_none() || self.e.bail.is_some() {
                return;
            }
            // Where a dependency may break, a frame of an invalidated region
            // leaves; the emitter keeps the exit only behind a call or a
            // table-writing helper.
            if std::mem::take(&mut self.lazy_after)
                || is_call(i.op())
                || matches!(
                    i.op().unquickened(),
                    Bc::SETFIELD
                        | Bc::SETTABUP
                        | Bc::SETTABUP_REF
                        | Bc::SETTABLE
                        | Bc::SETLIST
                        | Bc::LEN
                )
            {
                let after = self.state_at(pc + 1);
                let tag = ExitTag::Lazy as u16;
                self.e.emit(Op::LazyExit, Rep::None, tag, after.0, 0, 0);
            }
        }
        match self.flow[bb as usize].succs[..] {
            [next] => self.jump(next),
            _ => self.e.bail(Bail::Unsupported("code runs off its end")),
        }
    }

    /// A join's registers: one whose predecessors disagree becomes a
    /// parameter, and so does one a loop that ends here assigned
    /// (loop-closed form).
    fn join(&mut self, pc: u32, lp: Loop) {
        let b = self.e.cur;
        let npreds = self.e.g.block(b).nfwd as usize;
        let mut closed = RegSet::EMPTY;
        for k in 0..npreds {
            let mut from = self.e.g.block(self.e.g.preds(b)[k]).lp;
            while !from.is_none() && !self.e.g.loop_within(lp, from) {
                let l = self.loops.iter().find(|l| l.ir == from).unwrap();
                closed.union(&l.assigned);
                from = self.e.g.loops[from.idx()].parent;
            }
        }
        let live = self.live(pc);
        let mut vals = Vec::with_capacity(npreds);
        // A register the predecessors changed alike holds that value.
        for i in 0..self.e.table.merges() {
            let (key, at) = self.e.table.merge(i);
            if key.is_reg() && at.iter().all(|&v| v == at[0]) {
                let v = at[0];
                self.e.table.set(key, v);
            }
        }
        for r in live.iter() {
            let key = Key::reg(r as u32);
            vals.clear();
            vals.extend((0..npreds).map(|k| Val(self.e.table.pred_value(key, k))));
            if vals.iter().any(|v| v.is_none()) {
                crate::jit::bug!("r{r} is live into pc {pc} without a value");
            }
            if closed.contains(r) || vals.iter().any(|&v| v != vals[0]) {
                let p = self.e.param(Rep::Val, None, &vals);
                self.e.table.set(key, p.0);
            }
        }
        // A register that is not live has no value here.
        for i in 0..self.e.table.merges() {
            let (key, _) = self.e.table.merge(i);
            if key.is_reg() && !live.contains(key.index() as usize) {
                self.e.table.set(key, table::NONE);
            }
        }
    }

    // --- instructions -------------------------------------------------------

    /// What the compare site at `pc` saw, as `Compare`'s `aux` above its
    /// condition: by its quickened form (two small integers, or a float
    /// register) while no compiled code left it on kinds; else what its
    /// slow path and the exits recorded, with the small integers and floats
    /// its fast path leaves no record of.
    fn compared(&self, pc: u32, i: Instruction) -> u16 {
        let bits = self.proto.feedback.bits(pc as usize);
        let (op, generic) = (i.op(), i.generic_op());
        let form = op != generic && bits & fb::KIND_EXIT == 0;
        let kinds = match generic.info().family {
            Family::CmpReg if form => fb::SMALL,
            Family::CmpImm if form => fb::FLOAT,
            _ => bits & fb::KINDS | fb::SMALL | fb::FLOAT,
        };
        let mm = if bits & fb::MM != 0 { arith::MM } else { 0 };
        (kinds as u16) << compare::SEEN_SHIFT | mm
    }

    /// The kinds the arithmetic site at `pc` saw for each of its operands,
    /// and whether it overflowed or ran a metamethod, as `Arith`'s `aux`
    /// above the op: by its quickened form, else its feedback; for a site
    /// that never ran, by what the operands are known to be. `unrecorded`
    /// is what a site that ran leaves no record of. None, after a deopt,
    /// where nothing says anything.
    fn seen(&mut self, pc: u32, i: Instruction, vals: [Val; 2], unrecorded: u8) -> Option<u16> {
        let bits = self.proto.feedback.bits(pc as usize);
        let (op, generic) = (i.op(), i.generic_op());
        let info = generic.info();
        let i_adaptive = i.adaptive();
        let site = [
            (fb::SMALL, arith::SMALL),
            (fb::BIGINT, arith::BIG),
            (fb::FLOAT, arith::FLOAT),
            (fb::STR, arith::STR),
        ]
        .iter()
        .fold(0, |k, &(bit, kind)| {
            k | if bits & bit != 0 { kind } else { 0 }
        });
        let mm = matches!(op, Bc::ARITH_MM | Bc::ARITH_MM_R | Bc::ARITH_MMI);
        // A form no compiled code left on kinds says each operand's.
        let form = (op != generic && !mm && bits & fb::KIND_EXIT == 0)
            .then(|| info.forms.iter().position(|f| *f == Some(op)))
            .flatten();
        let imm = matches!(info.family, Family::ImmArith | Family::ImmBit);
        let (i, f) = (arith::SMALL, arith::FLOAT);
        let wider = site & (arith::BIG | arith::STR);
        // A site whose kinds kept changing is locked to its any-numbers
        // form, or to its generic opcode, and records no more of them.
        let (misses, locked) = match generic.info().adaptive_shift {
            0 => (0, false),
            _ => i_adaptive,
        };
        let mut kinds = match form {
            Some(0) => [i, i],
            Some(1) => [f, f],
            Some(2) if imm => [i, i],
            Some(2) => [i, f],
            Some(3) => [f, i],
            Some(_) => [i | f; 2],
            None if !mm && (locked || misses != 0) => [site | i | f; 2],
            None => [site | unrecorded; 2],
        };
        if form.is_some() {
            kinds = kinds.map(|k| k | wider);
        }
        // A site that never ran: what the operands are known to be, each
        // as itself or else as the other.
        if kinds == [0; 2] && !mm && bits & fb::MM == 0 {
            let own = vals.map(|v| {
                let f = self.e.fact(v);
                let known = !f.pending() && (TypeSet::NUM | TypeSet::STR).contains(f.set);
                if known { arith::kinds_of(f.set) } else { 0 }
            });
            kinds = [own[0] | own[1]; 2];
            if kinds == [0; 2] {
                self.deopt(ExitTag::NeverRan);
                return None;
            }
        }
        let mut aux =
            (kinds[0] as u16) << arith::SEEN_SHIFT[0] | (kinds[1] as u16) << arith::SEEN_SHIFT[1];
        if bits & fb::OVERFLOW != 0 {
            aux |= arith::OVERFLOWED;
        }
        if mm || bits & fb::MM != 0 {
            aux |= arith::MM;
        }
        // A string's arm assumes the library's metamethods; without them
        // the interpreter calls what is there.
        if (kinds[0] | kinds[1]) & arith::STR != 0 {
            aux |= if self.string_arith() {
                arith::STRINGS
            } else {
                arith::MM
            };
        }
        Some(aux)
    }

    /// Whether strings' arithmetic is the string library's and numbers have
    /// no metatable, which the string arm's helper assumes: decided once a
    /// compile, the dependencies recorded where it holds.
    fn string_arith(&mut self) -> bool {
        use crate::env::value::ValueKind;
        if let Some(ok) = self.string_arith {
            return ok;
        }
        let num = self.ctx.type_metatable_cell(ValueKind::Float);
        let strs = self.ctx.type_metatable_cell(ValueKind::String);
        let class = strs.get().and_then(|mt| mt.inner().borrow().mt_cache());
        let class = class.filter(|c| {
            !c.is_stale() && !c.is_volatile() && crate::builtin::string::meta::is_library_arith(*c)
        });
        let ok = num.get().is_none() && class.is_some();
        if let Some(c) = class.filter(|_| ok) {
            let at = self.deps.len() as u32;
            self.depend(Dep::TypeMt(num));
            self.depend(Dep::TypeMt(strs));
            self.depend(Dep::Class(c, crate::builtin::string::meta::ARITH_BITS));
            self.e.sites.string_arith = (at, 3);
        }
        self.string_arith = Some(ok);
        ok
    }

    fn inst(&mut self, pc: u32, i: Instruction) {
        use Bc::*;
        let (a, b) = (i.a(), i.b());
        let succs = &self.flow[self.bb as usize].succs;
        // Of a branch: where it falls through and where it jumps.
        let (fall, jump) = (succs.first().copied(), succs.get(1).copied());
        let op = i.op();
        let info = i.generic_op().info();
        #[cfg(feature = "tcvm-dev")]
        if self.ctx.jit().config.dev.unsupported == Some(op.unquickened()) {
            return self.deopt(ExitTag::Unsupported);
        }
        match op {
            NOP | FUNC | LOOP => {}
            MOVE => {
                let v = self.reg(b);
                self.set(a, v);
            }
            LOAD => {
                let v = self.konst(self.proto.constants[i.d() as usize]);
                self.set(a, v);
            }
            CONCAT => {
                let (x, y) = (self.reg(b), self.reg(i.c()));
                if self.proto.feedback.bits(pc as usize) & fb::MM != 0 && self.can_stage() {
                    self.concat_mm(a, x, y);
                } else {
                    let s = self.state();
                    let v = self.e.emit(Op::Concat, Rep::Val, 0, x.0, y.0, s.0);
                    self.set(a, v);
                }
                if self.e.cur.is_none() {
                    return;
                }
                // It allocates: past the collector's threshold the code
                // leaves after the instruction.
                let after = self.state_at(pc + 1);
                let tag = ExitTag::Gc as u16;
                self.e.emit(Op::GcCheck, Rep::None, tag, after.0, 0, 0);
            }
            NEWTABLE => self.newtable(pc, i),
            SETLIST => self.setlist(i),
            GETTABLE => self.gettable(pc, i),
            SETTABLE => self.settable(pc, i),
            GETUPVAL | GETUPVAL_REF => self.getupval(i),
            SETUPVAL => self.setupval(i),
            // The fast paths of a small integer record nothing.
            UNM => {
                let x = self.reg(b);
                if let Some(aux) = self.seen(pc, i, [x, x], arith::SMALL) {
                    let aux = aux & !(15 << 8);
                    if aux & arith::MM != 0 && self.can_stage() {
                        let bit = crate::env::MetamethodBits::UNM;
                        self.arith_mm(a, [x, x], [x, x], 0, bit, Op::Unm, aux);
                    } else {
                        let s = self.state();
                        let v = self.e.emit(Op::Unm, Rep::Val, aux, x.0, s.0, 0);
                        self.set(a, v);
                    }
                }
            }
            // `~x` is `x ~ -1`: the same coercions.
            BNOT => {
                let x = self.reg(b);
                let ones = self.e.k64(Rep::Val, Value::small(-1).to_raw());
                if let Some(aux) = self.seen(pc, i, [x, ones], arith::SMALL) {
                    let aux = aux | ArithKind::BXor as u16;
                    if aux & arith::MM != 0 && self.can_stage() {
                        let bit = crate::env::MetamethodBits::BNOT;
                        self.arith_mm(a, [x, ones], [x, x], 0, bit, Op::Arith, aux);
                    } else {
                        let s = self.state();
                        let v = self.e.emit(Op::Arith, Rep::Val, aux, x.0, ones.0, s.0);
                        self.set(a, v);
                    }
                }
            }
            LEN => {
                let x = self.reg(b);
                if self.proto.feedback.bits(pc as usize) & fb::MM != 0 && self.can_stage() {
                    self.len_mm(a, x);
                } else {
                    let s = self.state();
                    // Lowered here where the operand's fact is final.
                    let v = self.e.lower(Op::Len, Rep::Val, 0, x.0, s.0, 0);
                    self.set(a, v);
                }
            }
            LOADI => {
                let v = self.e.k64(Rep::Val, Value::small(i.imm()).to_raw());
                self.set(a, v);
            }
            LOADNIL => {
                let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
                for r in a..a + b {
                    self.set(r, nil);
                }
            }
            JMP | JMP_BACK => self.jump(fall.unwrap()),
            LFALSESKIP => {
                let v = self.konst(Value::boolean(false));
                self.set(a, v);
                self.jump(fall.unwrap());
            }
            NOT => {
                let v = self.reg(b);
                let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
                let (no, yes) = (
                    self.konst(Value::boolean(false)),
                    self.konst(Value::boolean(true)),
                );
                let r = self.e.emit(Op::Select, Rep::Val, 0, t.0, no.0, yes.0);
                self.set(a, r);
            }
            JT | JF => {
                let v = self.reg(a);
                let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
                let (fall, jump) = (fall.unwrap(), jump.unwrap());
                if op == JT {
                    self.br(t, jump, fall)
                } else {
                    self.br(t, fall, jump)
                }
            }
            // The register is written on the edge taken only.
            JTSET | JFSET => {
                let v = self.reg(b);
                let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
                let (fall, jump) = (fall.unwrap(), jump.unwrap());
                match self.e.known(t) {
                    Some(k) if k == (op == JTSET) => {
                        self.set(a, v);
                        self.jump(jump);
                    }
                    Some(_) => self.jump(fall),
                    None => {
                        let edge = self.e.new_block();
                        let out = self.target(fall);
                        if op == JTSET {
                            self.e.br(t, edge, out);
                        } else {
                            self.e.br(t, out, edge);
                        }
                        let lp = self.ir_loop(self.bb);
                        self.e.begin(edge, lp, 0, BlockFlags::empty());
                        self.set(a, v);
                        self.jump(jump);
                    }
                }
            }
            JEQS | JNEQS => {
                // A string is equal to nothing but itself.
                let k = self.konst(self.proto.constants[i.h() as usize]);
                let x = self.reg(a);
                let c = self.e.cmp(Op::Cmp, Cc::Eq, x, k);
                let (fall, jump) = (fall.unwrap(), jump.unwrap());
                if op == JEQS {
                    self.br(c, jump, fall)
                } else {
                    self.br(c, fall, jump)
                }
            }
            CLOSURE => self.new_closure(pc, i),
            CLOSE => {
                self.close_pending(a);
                if !self.e.cur.is_none() {
                    self.close(a);
                }
            }
            TBC => {
                let (v, s) = (self.reg(a), self.state());
                self.tbc(a, v, s);
            }
            RETURN => self.ret(i),
            RETURN0 => {
                let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
                let zero = self.e.k64(Rep::I64, 0);
                let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
                self.e.emit(Op::Ret, Rep::None, 0, nil.0, zero.0, base.0);
            }
            // Nothing to close: the compiler emits `RETURN` where there is.
            // The one result travels in a register alone.
            RETURN1 => {
                let v = self.reg(a);
                let one = self.e.k64(Rep::I64, 1);
                let at = self.slot_addr(a);
                self.e.emit(Op::Ret, Rep::None, 0, v.0, one.0, at.0);
            }
            CALL | CALL_R0 | CALL_R1 | CALLS | CALLS_R0 | CALLS_R1 => self.call(i),
            TAILCALL => self.tail_call(i),
            VARARGPREP => self.varargprep(pc),
            VARARG => self.vararg(i),
            VARARGGET => self.varargget(i),
            TFORPREP => self.tforprep(pc, i, fall.unwrap()),
            TFORCALL | TFORCALL_NEXT | TFORCALL_IPAIRS => self.tforcall(i),
            TFORLOOP => self.tforloop(i, fall.unwrap(), jump.unwrap()),
            FORPREP => self.forprep(pc, i, fall.unwrap(), jump.unwrap()),
            // A loop's kind is its form's, unless its site or its `FORPREP`'s
            // saw the other since (a compiled float loop that met integers
            // records them: no `FORPREP` rewrites a form that is a JIT word).
            // A site that saw both kinds has no one representation.
            FORLOOP_I | FORLOOP_F => {
                let prep = (pc as i64 + i.branch_offset() as i64) as usize;
                let seen = (self.proto.feedback.bits(pc as usize) | self.proto.feedback.bits(prep))
                    & fb::KINDS;
                let (ints, floats) = (seen & (fb::SMALL | fb::BIGINT) != 0, seen & fb::FLOAT != 0);
                let (exit, back) = (fall.unwrap(), jump.unwrap());
                if (ints && floats) || seen & fb::BIGINT != 0 {
                    self.deopt(ExitTag::Unsupported)
                } else if floats || (op == FORLOOP_F && !ints) {
                    self.forloop(a, Spec::F64, exit, back)
                } else {
                    self.forloop(a, Spec::I32, exit, back)
                }
            }
            _ => match info.family {
                Family::RegArith | Family::ImmArith | Family::RegBit | Family::ImmBit
                    if info.kind != ArithKind::None =>
                {
                    // A metamethod form keeps the op it was in another
                    // field: read the operands of the instruction as made.
                    let mm = matches!(op, ARITH_MM | ARITH_MM_R | ARITH_MMI);
                    let i = if mm { i.unquickened() } else { i };
                    let (a, b) = (i.a(), i.b());
                    let reg = self.reg(b);
                    let regs = matches!(info.family, Family::RegArith | Family::RegBit);
                    let (x, y) = if regs {
                        (reg, self.reg(i.c()))
                    } else {
                        let k = if i.imm_is_int() {
                            i32::try_from(i.imm_int()).ok().map(Value::small)
                        } else {
                            Some(Value::float(i.imm_float()))
                        };
                        let Some(k) = k.map(|k| self.konst(k)) else {
                            return self.deopt(ExitTag::Unsupported);
                        };
                        if info.reversed { (k, reg) } else { (reg, k) }
                    };
                    if let Some(aux) = self.seen(pc, self.cfg.code[pc as usize], [x, y], 0) {
                        let aux = aux | info.kind as u16;
                        // The form names the operand that had the
                        // metamethod: the register, for an immediate's.
                        // A commutative op's immediate may have been the
                        // left operand, which only a metamethod can tell.
                        let left = !regs && !info.reversed && i.c() & 1 != 0;
                        let args = if left { [y, x] } else { [x, y] };
                        let side = match op {
                            ARITH_MM => Some(0),
                            ARITH_MM_R => Some(1),
                            ARITH_MMI => Some((info.reversed || left) as usize),
                            // A site that also saw a metamethod, its form
                            // gone again: the register, or the left one.
                            _ if aux & arith::MM != 0 => {
                                Some((!regs && (info.reversed || left)) as usize)
                            }
                            _ => None,
                        };
                        if let Some(side) = side.filter(|_| self.can_stage()) {
                            let bit = crate::vm::ops::arith::kind_mm(info.kind);
                            self.arith_mm(a, [x, y], args, side, bit, Op::Arith, aux);
                        } else {
                            let s = self.state();
                            let v = self.e.emit(Op::Arith, Rep::Val, aux, x.0, y.0, s.0);
                            self.set(a, v);
                        }
                    }
                }
                f if matches!(f, Family::CmpReg | Family::CmpImm)
                    || matches!(i.generic_op(), JEQI | JNEQI) =>
                {
                    let x = self.reg(a);
                    let (fall, jump) = (fall.unwrap(), jump.unwrap());
                    let (cc, y) = match i.generic_op() {
                        JLT | JNLT => (Cc::Lt, self.reg(b)),
                        JLE | JNLE => (Cc::Le, self.reg(b)),
                        JEQ | JNEQ => (Cc::Eq, self.reg(b)),
                        g => {
                            let cc = match g {
                                JEQI | JNEQI => Cc::Eq,
                                JLTI | JNLTI => Cc::Lt,
                                JLEI | JNLEI => Cc::Le,
                                JGTI | JNGTI => Cc::Gt,
                                JGEI | JNGEI => Cc::Ge,
                                _ => return self.deopt(ExitTag::Unsupported),
                            };
                            let k = i.cmp_imm_int();
                            let k = if i.cmp_imm().is_float() {
                                Some(Value::float(k as f64))
                            } else {
                                i32::try_from(k).ok().map(Value::small)
                            };
                            match k.map(|k| self.konst(k)) {
                                Some(k) => (cc, k),
                                None => return self.deopt(ExitTag::Unsupported),
                            }
                        }
                    };
                    let aux = cc as u16 | self.compared(pc, i);
                    if aux & arith::MM != 0 && self.can_stage() {
                        let (yes, no) = match i.generic_op().branch_sense() {
                            Some(false) => (fall, jump),
                            _ => (jump, fall),
                        };
                        return self.compare_mm(cc, aux, x, y, yes, no);
                    }
                    let s = self.state();
                    let c = self.e.emit(Op::Compare, Rep::B1, aux, x.0, y.0, s.0);
                    // No kind the site saw is possible here: it left.
                    if self.e.cur.is_none() {
                        return;
                    }
                    match i.generic_op().branch_sense() {
                        Some(false) => self.br(c, fall, jump),
                        _ => self.br(c, jump, fall),
                    }
                }
                _ => match i.op().unquickened() {
                    GETFIELD | GETTABUP | GETTABUP_REF => self.getfield(i),
                    SELF => self.self_(i),
                    SETFIELD | SETTABUP | SETTABUP_REF => self.setfield(i),
                    _ => self.deopt(ExitTag::Unsupported),
                },
            },
        }
    }

    /// `FORPREP`: after it `R[a]` is the last value the control variable
    /// takes (the limit, in a float loop), `R[a+1]` the step, `R[a+2]` the
    /// variable and `R[a+3]` its copy. The loop's kind is its values' where
    /// they say; this is the one its form and its feedback speculate.
    fn forprep(&mut self, pc: u32, i: Instruction, body: u32, skip: u32) {
        let a = i.a();
        let at = (pc as i64 + i.branch_offset() as i64) as usize;
        let fb_of = |pc: usize| self.proto.feedback.bits(pc);
        let seen = (fb_of(pc as usize) | fb_of(at)) & fb::KINDS;
        let kind = match self.cfg.code[at].op() {
            Bc::FORLOOP_I if seen & !fb::SMALL == 0 => Spec::I32,
            Bc::FORLOOP_F if seen & !(fb::FLOAT | fb::SMALL) == 0 => Spec::F64,
            // The loop never ran: its kind is not known yet.
            Bc::FORLOOP if seen == 0 => return self.deopt(ExitTag::NeverRan),
            _ => return self.deopt(ExitTag::Unsupported),
        };
        let (init, limit, step) = (self.reg(a), self.reg(a + 1), self.reg(a + 2));
        let (state, aux) = (self.state(), kind as u16);
        let start = (self.e).emit(Op::ForStart, Rep::Val, aux, init.0, step.0, state.0);
        let by = (self.e).emit(Op::ForStep, Rep::Val, aux, init.0, step.0, state.0);
        let three = |e: &mut Emitter, op: Op, rep: Rep| {
            let at = e.g.extra.len() as u32;
            e.g.extra.extend([init.0, limit.0, step.0]);
            e.emit(op, rep, aux, at, 3, state.0)
        };
        let last = three(self.e, Op::ForLimit, Rep::Val);
        let past = three(self.e, Op::ForSkip, Rep::B1);
        self.set(a, last);
        self.set(a + 1, by);
        self.set(a + 2, start);
        self.set(a + 3, start);
        self.br(past, skip, body);
    }

    /// `FORLOOP`: around while the loop has more to do, the step taken on
    /// the edge back. `kind` is what its form and feedback speculate.
    fn forloop(&mut self, a: u8, kind: Spec, exit: u32, back: u32) {
        let (state, aux) = (self.state(), kind as u16);
        let (last, step, idx) = (self.reg(a), self.reg(a + 1), self.reg(a + 2));
        let at = self.e.g.extra.len() as u32;
        self.e.g.extra.extend([idx.0, last.0, step.0]);
        let more = self.e.emit(Op::ForMore, Rep::B1, aux, at, 3, state.0);
        match self.e.known(more) {
            Some(true) => {}
            Some(false) => return self.jump(exit),
            None => {
                let edge = self.e.new_block();
                let out = self.target(exit);
                self.e.br(more, edge, out);
                let lp = self.ir_loop(self.bb);
                self.e.begin(edge, lp, 0, BlockFlags::empty());
            }
        }
        let next = self.e.emit(Op::ForNext, Rep::Val, aux, idx.0, step.0, 0);
        self.set(a + 2, next);
        self.set(a + 3, next);
        self.jump(back);
    }
}
