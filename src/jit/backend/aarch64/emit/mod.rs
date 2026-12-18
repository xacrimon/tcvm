//! Allocated `MInst`s to machine code: the allocator's moves, one
//! instruction per `MInst` (`inst`), the edges' move stubs, the dispatch
//! entry, the exit stubs and the region's exit trampoline.

use crate::jit::backend::aarch64::abi::{
    self, BASE, FRAME_SPILLS, INSN, MAX_SPILLS, THREAD, X16, X17,
};
use crate::jit::backend::aarch64::asm::{
    Asm, Cond, Extend, FP, Fpr, Gpr, Label, SP, Shift, Sz, ZR,
};
use crate::jit::backend::aarch64::inst::MOp;
use crate::jit::backend::emit::{
    DirectOut, Emitted, ExitOut, Selected, SiteOut, SiteRep, Src, rotate_loops, thread_jumps,
};
use crate::jit::backend::ra::{Edit, InstOrEdit, Output};
use crate::jit::backend::reg::{Allocation, Block, Inst, PReg, RegClass};
use crate::jit::backend::vcode::{Pin, Remat, VCode};
use crate::jit::bug;
use crate::jit::compile::Bail;
use crate::jit::region::{Loc, SRep, SnapEntry};

mod inst;

/// The address of a routine the code branches to.
macro_rules! addr {
    ($f:path) => {
        $f as *const () as usize
    };
}

/// A `CallDirect`: its instruction and callee (`Selected::direct`), its `bl`
/// and the stub that calls while the callee has no entry.
struct Direct {
    inst: usize,
    callee: u32,
    at: Label,
    stub: Label,
    /// A tail call's branch: no return address, and the stub every one
    /// shares (`abi::known_tail_miss`).
    tail: bool,
}

struct Em<'a> {
    a: Asm,
    v: &'a VCode,
    out: &'a Output,
    frame: u32,
    labels: Vec<Label>,
    /// Where a branch to each block goes (`thread_jumps`).
    dest: Vec<Label>,
    exit_labels: Vec<Label>,
    /// The code's first word, the region pointer (`Region::of_return`).
    region_word: Label,
    /// The moves of the edges that do not fall through: where the stub is,
    /// the branch and its edge, and where the stub goes on to.
    stubs: Vec<(Label, usize, usize, Label)>,
    direct: Vec<Direct>,
    tail_stub: Label,
    /// Each lazy exit's patch point and exit (`MOp::LazyExit`).
    lazy: Vec<(Label, u32)>,
}

fn gpr(p: PReg) -> Gpr {
    debug_assert_eq!(p.class(), RegClass::Int);
    Gpr(p.hw_enc() as u8)
}

fn fpr(p: PReg) -> Fpr {
    debug_assert_eq!(p.class(), RegClass::Float);
    Fpr(p.hw_enc() as u8)
}

/// A spill slot, from the frame pointer.
fn spill_off(slot: usize) -> i32 {
    (FRAME_SPILLS + 8 * slot) as i32
}

/// What a function region's fast entry checks: the slots its frame takes
/// and its parameters.
#[derive(Clone, Copy)]
pub(crate) struct Fast {
    pub(crate) window: u32,
    pub(crate) params: u32,
}

/// `rt` is the runtime's address, which helpers take; `fast` asks for a
/// fast entry.
pub(crate) fn emit(s: &Selected, out: &Output, fast: Option<Fast>) -> Result<Emitted, Bail> {
    if out.num_spillslots > MAX_SPILLS {
        return Err(Bail::TooLarge);
    }
    let mut a = Asm::new();
    let labels: Vec<Label> = (0..s.vcode.blocks.len()).map(|_| a.new_label()).collect();
    let exit_labels: Vec<Label> = (0..s.exits.len()).map(|_| a.new_label()).collect();
    let (dest, skip) = thread_jumps(&s.vcode, out, &labels, |e| exit_labels[e as usize]);
    let mut em = Em {
        labels,
        dest,
        exit_labels,
        region_word: a.new_label(),
        frame: ((FRAME_SPILLS + 8 * out.num_spillslots) as u32).next_multiple_of(16),
        stubs: Vec::new(),
        direct: Vec::new(),
        tail_stub: a.new_label(),
        lazy: Vec::new(),
        v: &s.vcode,
        out,
        a,
    };
    em.a.bind(em.region_word);
    em.a.emit(0);
    em.a.emit(0);
    let kept = |b: &u32| !skip[*b as usize];
    let mut laid: Vec<u32> = s.layout.emit.iter().copied().filter(kept).collect();
    let hot = s.layout.emit[..s.layout.hot]
        .iter()
        .filter(|b| kept(b))
        .count();
    let loops = &s.layout.loops;
    let tops = rotate_loops(&s.vcode, loops, &em.labels, &em.dest, &mut laid, hot);
    if laid[0] != 0 {
        bug!("the entries run on into the entry block");
    }
    let entries = fast.map(|f| em.entries(&f, s.lazy));
    // Each call's return address.
    let mut returns: Vec<(usize, Label)> = Vec::new();
    #[cfg(feature = "tcvm-dev")]
    let cold = em.a.new_label();
    for (at, &b) in laid.iter().enumerate() {
        let next = laid.get(at + 1).map(|&x| em.labels[x as usize]);
        #[cfg(feature = "tcvm-dev")]
        if at == hot {
            em.a.bind(cold);
        }
        // A rotated loop's top, past the jump into its header: padding
        // there never runs.
        if tops.contains(&b) && em.a.after_jump() {
            em.a.align(16);
        }
        em.a.bind(em.labels[b as usize]);
        for ie in out.block_insts_and_edits(&s.vcode, Block::new(b as usize)) {
            match ie {
                InstOrEdit::Edit(e) => em.edit(e),
                InstOrEdit::Inst(i) => {
                    em.inst(i.index(), b as usize, next);
                    let op = MOp::of(s.vcode.insts[i.index()].op);
                    if matches!(op, MOp::CallEntry | MOp::CallDirect | MOp::CallLevel) {
                        let l = em.a.new_label();
                        em.a.bind(l);
                        returns.push((i.index(), l));
                    }
                }
            }
        }
    }
    #[cfg(feature = "tcvm-dev")]
    if hot == laid.len() {
        em.a.bind(cold);
    }
    for k in 0..em.stubs.len() {
        let (stub, i, edge, to) = em.stubs[k];
        em.a.bind(stub);
        for (_, _, e) in out.edge_edits(Inst::new(i), edge) {
            em.edit(e);
        }
        em.a.b(to);
    }
    // Where dispatch enters: through `level_enter`, which returns to
    // `level_land`, on to the entry block.
    let dispatch = em.a.new_label();
    // A region with dependencies: `Region::invalidate` points each entry's
    // first instruction at its dead stub, and a fast entry's at its miss.
    if s.lazy {
        em.a.patch_point(dispatch);
    } else {
        em.a.bind(dispatch);
    }
    // Room for the calls the region stages above its frame's window
    // (`jit_window` grows the stack and enters again).
    let no_room = (s.window != 0).then(|| {
        let l = em.a.new_label();
        (em.a).ldr(Gpr(9), THREAD, crate::jit::layout::THREAD_STACK_END as i32);
        em.a.add_imm(Sz::X, Gpr(10), BASE, 8 * s.window as u64);
        em.a.cmp(Sz::X, Gpr(10), Gpr(9));
        em.a.b_cond(Cond::Hi, l);
        l
    });
    if let Some(f) = &fast {
        em.load_params(f);
    }
    em.a.adr(X16, em.labels[0]);
    em.a.b_far(addr!(abi::level_enter));
    if let Some(l) = no_room {
        em.a.bind(l);
        em.a.ldr_label(INSN, em.region_word);
        em.a.b_far(addr!(crate::jit::jit_window));
    }
    if let (Some(f), Some(e)) = (&fast, &entries) {
        em.entry_stubs(f, e);
    }
    // One stub per exit and the region's exit trampoline, which they share.
    let exit_region = em.a.new_label();
    for k in 0..em.exit_labels.len() {
        em.a.bind(em.exit_labels[k]);
        em.a.movz(Sz::W, X16, k as u16, 0);
        em.a.b(exit_region);
    }
    em.a.align(8);
    em.a.bind(exit_region);
    em.a.ldr_label(X17, em.region_word);
    em.a.orr_shift(Sz::X, X16, X17, X16, Shift::Lsl, 48);
    em.a.b_far(addr!(abi::exit_common));
    // A direct call without an entry to call (`abi::known_miss`, x16 the
    // region and the site's index): the sites go by return address, as the
    // calls were laid out.
    if em.direct.iter().any(|d| d.tail) {
        em.a.bind(em.tail_stub);
        em.a.b_far(addr!(abi::known_tail_miss));
    }
    if em.direct.iter().any(|d| !d.tail) {
        let miss = em.a.new_label();
        for k in 0..em.direct.len() {
            if em.direct[k].tail {
                continue;
            }
            let (inst, stub) = (em.direct[k].inst, em.direct[k].stub);
            let site = returns.iter().position(|r| r.0 == inst);
            let site = site.unwrap_or_else(|| bug!("a direct call without its return address"));
            em.a.bind(stub);
            em.a.movz(Sz::W, X16, site as u16, 0);
            em.a.b(miss);
        }
        em.a.bind(miss);
        em.a.ldr_label(X17, em.region_word);
        em.a.orr_shift(Sz::X, X16, X17, X16, Shift::Lsl, 48);
        em.a.b_far(addr!(abi::known_miss));
    }
    // An invalidated dispatch entry, entered as a handler: the interpreter
    // retires the entry and runs the instruction (`jit_dead_entry`).
    let dead = s.lazy.then(|| {
        let dead = em.a.new_label();
        em.a.bind(dead);
        em.a.ldr_label(INSN, em.region_word);
        em.a.b_far(addr!(crate::jit::jit_dead_entry));
        dead
    });
    let at = |l: Label| em.a.label_offset(l) as u32;
    let sites = (s.calls.iter().enumerate())
        .map(|(k, c)| {
            let ret = returns.iter().find(|r| r.0 == c.inst as usize);
            let ret = ret
                .unwrap_or_else(|| bug!("a call without its return address"))
                .1;
            Ok(SiteOut {
                key: at(ret),
                hdr: c.hdr,
                pc: c.pc,
                level: c.level,
                entries: site_map(s, out, k)?,
            })
        })
        .collect::<Result<_, Bail>>()?;
    let mut lazy: Vec<(u32, u32)> = Vec::new();
    if let Some(dead) = dead {
        lazy.push((at(dispatch), at(dead)));
        if let Some(e) = &entries {
            lazy.push((at(e.regs), at(e.regs_miss)));
            if e.fast != e.regs {
                lazy.push((at(e.fast), at(e.miss)));
            }
        }
    }
    lazy.extend((em.lazy.iter()).map(|&(p, k)| (at(p), at(em.exit_labels[k as usize]))));
    Ok(Emitted {
        lazy,
        fast_entry: entries.as_ref().map(|e| at(e.fast)),
        reg_entry: entries.as_ref().map(|e| at(e.regs)),
        direct: (em.direct.iter())
            .map(|d| DirectOut {
                at: at(d.at),
                stub: at(d.stub),
                callee: s.direct[d.callee as usize],
            })
            .collect(),
        sites,
        entry: at(dispatch),
        #[cfg(feature = "tcvm-dev")]
        cold: at(cold),
        num_spills: out.num_spillslots as u32,
        frame_size: em.frame,
        region_word: at(em.region_word),
        exits: (0..s.exits.len()).map(|k| exit_out(s, out, k)).collect(),
        asm: em.a,
    })
}

/// Call `k`'s site map: each value the allocator found live across it,
/// in its stack slot, and the homes, whose frame slots hold their values.
fn site_map(s: &Selected, out: &Output, k: usize) -> Result<Vec<SnapEntry>, Bail> {
    let c = &s.calls[k];
    let mut entries = Vec::with_capacity(out.site(k).len());
    for &(v, slot) in out.site(k) {
        let (rep, tag) = match s.site_reps[v.vreg()] {
            SiteRep::Rep(rep, tag) => (rep, tag),
            SiteRep::Mixed => {
                return Err(Bail::Unsupported(
                    "a raw pointer of mixed kind across a call",
                ));
            }
            SiteRep::Derived => return Err(Bail::Unsupported("a derived pointer across a call")),
            SiteRep::None => bug!("an operation's temporary across a call"),
        };
        let Some(slot) = slot.as_stack() else {
            bug!("a site value in no stack slot");
        };
        entries.push(SnapEntry {
            reg: if rep == SRep::Obj { tag } else { 0 },
            rep,
            loc: Loc::Spill(slot.index() as u16),
        });
    }
    let homes = &s.homes[c.homes.0 as usize..c.homes.1 as usize];
    entries.extend(homes.iter().map(|&r| SnapEntry {
        reg: r,
        rep: SRep::Val,
        loc: Loc::Slot(r),
    }));
    Ok(entries)
}

/// The runtime record of an exit: each entry's location after allocation.
fn exit_out(s: &Selected, out: &Output, k: usize) -> ExitOut {
    let e = &s.exits[k];
    let allocs = out.inst_allocs(&s.vcode, Inst::new(e.inst as usize));
    let mut consts = Vec::new();
    let mut entries: Vec<SnapEntry> = s.entries[e.at as usize..(e.at + e.len) as usize]
        .iter()
        .map(|&(reg, rep, src)| {
            let loc = match src {
                Src::Const(w) => {
                    consts.push(w);
                    Loc::Const(consts.len() as u32 - 1)
                }
                Src::Operand(k) => {
                    let al = allocs[(e.own + k as u32) as usize];
                    match (al.as_reg(), al.as_stack()) {
                        (Some(p), _) => Loc::Reg(abi::image_index(p)),
                        (_, Some(slot)) => Loc::Spill(slot.index() as u16),
                        _ => bug!("a frame state's value without a location"),
                    }
                }
            };
            SnapEntry { reg, rep, loc }
        })
        .collect();
    let blame = entries.split_off((e.len - e.blame) as usize);
    ExitOut {
        pc: e.pc,
        kind: e.kind,
        tag: e.tag,
        site: e.site,
        blame,
        entries,
        consts,
    }
}

/// Where Lua callers enter a function region, and where the checks there
/// go. Hand-written, as no IR op stands for them; they may use any register
/// but the parameters', since nothing allocated is live yet.
struct Entries {
    /// The arguments in the slots, their count in `INSN`.
    fast: Label,
    /// The first parameters in x0 up, no count.
    regs: Label,
    /// Fewer arguments than parameters; the parameters loaded.
    fill: Label,
    loads: Label,
    /// On to the level's call, from each entry.
    miss: Label,
    regs_miss: Label,
}

impl<'a> Em<'a> {
    /// The fast entry, on into the register entry, on into the body's
    /// frame opening, which is laid out next.
    fn entries(&mut self, f: &Fast, patchable: bool) -> Entries {
        let regs = self.a.new_label();
        let e = Entries {
            fast: if f.params == 0 {
                regs
            } else {
                self.a.new_label()
            },
            regs,
            fill: self.a.new_label(),
            loads: self.a.new_label(),
            miss: self.a.new_label(),
            regs_miss: self.a.new_label(),
        };
        self.a.align(16);
        let bind = |em: &mut Self, l: Label| {
            if patchable {
                em.a.patch_point(l);
            } else {
                em.a.bind(l);
            }
        };
        if f.params > 0 {
            bind(self, e.fast);
            self.a.cmp_imm(Sz::X, INSN, f.params as u64);
            self.a.b_cond(Cond::Lo, e.fill);
            self.a.bind(e.loads);
            self.load_params(f);
        }
        bind(self, e.regs);
        self.a.mov_sp(Gpr(9), SP);
        (self.a).ldr(Gpr(10), THREAD, crate::jit::layout::NATIVE_LIMIT as i32);
        self.a.cmp(Sz::X, Gpr(9), Gpr(10));
        self.a.b_cond(Cond::Lo, e.regs_miss);
        self.window(f, e.regs_miss);
        e
    }

    /// To `miss` where the frame's window is past the committed stack.
    fn window(&mut self, f: &Fast, miss: Label) {
        (self.a).ldr(Gpr(9), THREAD, crate::jit::layout::THREAD_STACK_END as i32);
        self.a.add_imm(Sz::X, Gpr(10), BASE, 8 * f.window as u64);
        self.a.cmp(Sz::X, Gpr(10), Gpr(9));
        self.a.b_cond(Cond::Hi, miss);
    }

    /// The first parameters from their slots to their registers.
    fn load_params(&mut self, f: &Fast) {
        for k in 0..f.params.min(abi::REG_ARGS as u32) {
            self.a.ldr(Gpr(k as u8), BASE, 8 * k as i32);
        }
    }

    /// The entries' code out of the way.
    fn entry_stubs(&mut self, f: &Fast, e: &Entries) {
        if f.params > 0 {
            self.a.bind(e.fill);
            self.window(f, e.miss);
            let more = self.a.new_label();
            self.a.mov_imm(Gpr(9), crate::env::value::NIL);
            self.a.bind(more);
            self.a.str_idx(Gpr(9), BASE, INSN, Extend::Lsl, true);
            self.a.add_imm(Sz::X, INSN, INSN, 1);
            self.a.cmp_imm(Sz::X, INSN, f.params as u64);
            self.a.b_cond(Cond::Lo, more);
            self.a.b(e.loads);
        }
        // The level's call finds the parameters in their slots. One past the
        // committed stack was missing: nil, as the growth makes it again.
        self.a.bind(e.regs_miss);
        for k in 0..f.params.min(abi::REG_ARGS as u32) {
            self.a.str(Gpr(k as u8), BASE, 8 * k as i32);
        }
        self.a.mov_imm(INSN, f.params as u64);
        // A tail call may have brought it here in a dispatch-entered frame.
        self.a.bind(e.miss);
        self.a.b_far(addr!(abi::direct_miss));
    }

    fn allocs(&self, i: usize) -> &[Allocation] {
        self.out.inst_allocs(self.v, Inst::new(i))
    }

    fn r(&self, i: usize, k: usize) -> Gpr {
        match self.allocs(i)[k].as_reg() {
            Some(p) => gpr(p),
            None => bug!("operand {k} of instruction {i} is in no register"),
        }
    }

    fn fr(&self, i: usize, k: usize) -> Fpr {
        match self.allocs(i)[k].as_reg() {
            Some(p) => fpr(p),
            None => bug!("operand {k} of instruction {i} is in no register"),
        }
    }

    fn edit(&mut self, e: &Edit) {
        match *e {
            Edit::Move { from, to } => self.mov(from, to),
            Edit::Remat { to, vreg, .. } => {
                let Some(r) = to.as_reg() else {
                    bug!("a value made again into no register")
                };
                match self.v.remat[vreg.vreg()] {
                    Remat::Int(x) => self.a.mov_imm(gpr(r), x),
                    // The transport register on the way to a stack slot
                    // (`ra::resolve`): the word.
                    Remat::Float(bits) if r.class() == RegClass::Int => {
                        self.a.mov_imm(gpr(r), bits)
                    }
                    Remat::Float(bits) => self.fimm(fpr(r), bits),
                    Remat::Slot(slot) => self.a.ldr(gpr(r), BASE, slot as i32 * 8),
                    Remat::Pinned(Pin::Base) => self.a.mov(gpr(r), BASE),
                    Remat::Pinned(Pin::Thread) => self.a.mov(gpr(r), THREAD),
                    Remat::AndImm { .. } | Remat::None => bug!("{vreg:?} cannot be made again"),
                }
            }
        }
    }

    fn mov(&mut self, from: Allocation, to: Allocation) {
        match (from.as_reg(), to.as_reg(), from.as_stack(), to.as_stack()) {
            (Some(f), Some(t), _, _) => match f.class() {
                RegClass::Int => self.a.mov(gpr(t), gpr(f)),
                _ => self.a.fmov(fpr(t), fpr(f)),
            },
            (Some(f), None, _, Some(s)) => match f.class() {
                RegClass::Int => self.a.str(gpr(f), FP, spill_off(s.index())),
                _ => self.a.str_d(fpr(f), FP, spill_off(s.index())),
            },
            (None, Some(t), Some(s), _) => match t.class() {
                RegClass::Int => self.a.ldr(gpr(t), FP, spill_off(s.index())),
                _ => self.a.ldr_d(fpr(t), FP, spill_off(s.index())),
            },
            _ => bug!("a stack-to-stack move"),
        }
    }

    fn fimm(&mut self, d: Fpr, bits: u64) {
        if bits == 0 {
            self.a.fmov_from_gpr(d, ZR);
        } else if let Some(imm8) = Asm::fmov_imm8(f64::from_bits(bits)) {
            self.a.fmov_imm(d, imm8);
        } else {
            self.a.ldr_lit_f(d, bits);
        }
    }

    /// A branch's targets, with the allocator's moves on its edges: the
    /// edge falling through has them in line after the branch (returned),
    /// any other in a stub that jumps on.
    fn edge_labels(
        &mut self,
        i: usize,
        block: usize,
        next: Option<Label>,
    ) -> ([Label; 2], &'a [(Inst, u8, Edit)]) {
        let succs = self.v.succs(block);
        let mut labels = [self.dest[succs[0].index()], self.dest[succs[1].index()]];
        let mut inline: &'a [(Inst, u8, Edit)] = &[];
        for (k, l) in labels.iter_mut().enumerate() {
            let edits = self.out.edge_edits(Inst::new(i), k);
            if edits.is_empty() {
                continue;
            }
            if Some(*l) == next && inline.is_empty() {
                inline = edits;
                continue;
            }
            let stub = self.a.new_label();
            self.stubs.push((stub, i, k, *l));
            *l = stub;
        }
        (labels, inline)
    }
}
