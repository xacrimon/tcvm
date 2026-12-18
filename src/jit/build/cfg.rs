//! The bytecode side of the builder: blocks, register liveness, dominators, the
//! loop forest, and which blocks have run.

use crate::env::function::{InlineCache, Prototype};
use crate::instruction::{Family, Instruction, Op, TFOR_VARS, UpvalSource};

/// Registers as a bit set (a window has at most 256).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct RegSet(pub(crate) [u64; 4]);

impl RegSet {
    pub(crate) const EMPTY: RegSet = RegSet([0; 4]);

    #[inline]
    pub(crate) fn insert(&mut self, r: usize) {
        self.0[r / 64] |= 1 << (r % 64);
    }

    #[inline]
    pub(crate) fn remove(&mut self, r: usize) {
        self.0[r / 64] &= !(1 << (r % 64));
    }

    #[inline]
    pub(crate) fn contains(&self, r: usize) -> bool {
        self.0[r / 64] >> (r % 64) & 1 != 0
    }

    pub(crate) fn union(&mut self, o: &RegSet) {
        for i in 0..4 {
            self.0[i] |= o.0[i];
        }
    }

    pub(crate) fn minus(&mut self, o: &RegSet) {
        for i in 0..4 {
            self.0[i] &= !o.0[i];
        }
    }

    pub(crate) fn meet(&self, o: &RegSet) -> RegSet {
        RegSet(std::array::from_fn(|i| self.0[i] & o.0[i]))
    }

    /// Without the registers from `r` up.
    pub(crate) fn truncate(&mut self, r: usize) {
        for (i, w) in self.0.iter_mut().enumerate() {
            *w &= match r.saturating_sub(64 * i) {
                n @ 0..64 => (1 << n) - 1,
                _ => u64::MAX,
            };
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        (0..4).flat_map(move |w| {
            let mut bits = self.0[w];
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let t = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(w * 64 + t)
            })
        })
    }
}

/// Registers an instruction reads and writes. `defs` are the registers it
/// writes on every path out of it (kills); `edge_defs` are written on one
/// edge only and kill nothing.
#[derive(Default)]
pub(crate) struct UseDef {
    pub(crate) uses: RegSet,
    pub(crate) defs: RegSet,
}

/// The registers child prototypes capture by reference.
pub(crate) fn captured(proto: &Prototype<'_>) -> RegSet {
    let mut s = RegSet::EMPTY;
    for child in proto.prototypes.iter() {
        s.union(&by_ref(child));
    }
    s
}

/// The parent's registers `child` captures by reference.
fn by_ref(child: &Prototype<'_>) -> RegSet {
    let mut s = RegSet::EMPTY;
    for d in child.upvalue_desc.iter() {
        if let UpvalSource::ParentLocal(r) = d.source
            && !d.by_value
        {
            s.insert(r as usize);
        }
    }
    s
}

/// The registers a cell may be open on before each instruction: from a
/// `CLOSURE` whose child captures one by reference to the `CLOSE` of it.
fn open_in(proto: &Prototype<'_>, code: &[Instruction], blocks: &[BcBlock]) -> Vec<RegSet> {
    let mut open = vec![RegSet::EMPTY; code.len()];
    let mut work = if captured(proto) == RegSet::EMPTY {
        vec![]
    } else {
        vec![0u32]
    };
    let mut seen = vec![false; blocks.len()];
    while let Some(b) = work.pop() {
        let block = &blocks[b as usize];
        seen[b as usize] = true;
        let mut cur = open[block.start as usize];
        for pc in block.start as usize..block.end as usize {
            open[pc] = cur;
            let i = code[pc];
            match i.op() {
                Op::CLOSURE => cur.union(&by_ref(&proto.prototypes[i.d() as usize])),
                Op::CLOSE => cur.truncate(i.a() as usize),
                _ => {}
            }
        }
        for &s in &block.succs {
            let at = &mut open[blocks[s as usize].start as usize];
            let had = *at;
            at.union(&cur);
            if *at != had || !seen[s as usize] {
                work.push(s);
            }
        }
    }
    open
}

/// The to-be-closed variables pending before each instruction: from a `TBC`
/// (or a `TFORPREP`, whose closing value is one where it is not false) to
/// the `CLOSE` of it. `None` where one is pending on one path into a join
/// and not on another, which no test of its value tells apart: scopes nest,
/// so the compiler makes no such code.
fn tbc_in(code: &[Instruction], blocks: &[BcBlock]) -> Option<Vec<RegSet>> {
    let mut pending = vec![RegSet::EMPTY; code.len()];
    if !(code.iter()).any(|i| matches!(i.op(), Op::TBC | Op::TFORPREP)) {
        return Some(pending);
    }
    let mut reached = vec![false; blocks.len()];
    reached[0] = true;
    let mut work = vec![0u32];
    while let Some(b) = work.pop() {
        let block = &blocks[b as usize];
        let mut cur = pending[block.start as usize];
        for pc in block.start as usize..block.end as usize {
            pending[pc] = cur;
            let i = code[pc];
            match i.op() {
                Op::TBC => cur.insert(i.a() as usize),
                Op::TFORPREP => cur.insert(i.a() as usize + 2),
                Op::CLOSE => cur.truncate(i.a() as usize),
                _ => {}
            }
        }
        for &s in &block.succs {
            let at = &mut pending[blocks[s as usize].start as usize];
            if !reached[s as usize] {
                reached[s as usize] = true;
                *at = cur;
                work.push(s);
            } else if *at != cur {
                return None;
            }
        }
    }
    Some(pending)
}

/// The upvalues of `proto` it or a closure made in it assigns. Sound while
/// `SETUPVAL` is a cell's only writer but the frame it is open on (no
/// `debug.setupvalue`, `upvaluejoin` or `setlocal`).
fn assigns(proto: &Prototype<'_>) -> RegSet {
    let mut s = RegSet::EMPTY;
    for i in proto.code.iter().filter(|i| i.op() == Op::SETUPVAL) {
        s.insert(i.b() as usize);
    }
    for child in proto.prototypes.iter() {
        let inner = assigns(child);
        for (k, d) in child.upvalue_desc.iter().enumerate() {
            if let UpvalSource::ParentUpvalue(up) = d.source
                && !d.by_value
                && inner.contains(k)
            {
                s.insert(up as usize);
            }
        }
    }
    s
}

/// The registers of `proto` closures assign.
fn written(proto: &Prototype<'_>) -> RegSet {
    let mut s = RegSet::EMPTY;
    for child in proto.prototypes.iter() {
        let captures = by_ref(child);
        if captures == RegSet::EMPTY {
            continue;
        }
        let inner = assigns(child);
        for (k, d) in child.upvalue_desc.iter().enumerate() {
            if let UpvalSource::ParentLocal(r) = d.source
                && !d.by_value
                && inner.contains(k)
            {
                s.insert(r as usize);
            }
        }
    }
    s
}

pub(crate) fn use_def(proto: &Prototype<'_>, i: Instruction, nregs: usize) -> UseDef {
    let mut ud = UseDef::default();
    let (a, b, c) = (i.a() as usize, i.b() as usize, i.c() as usize);
    let mut u = |r: usize| {
        if r < nregs {
            ud.uses.insert(r);
        }
    };
    let mut d = RegSet::EMPTY;
    let mut def = |r: usize| {
        if r < nregs {
            d.insert(r);
        }
    };
    use Op::*;
    let op = i.op();
    match op {
        MOVE => {
            u(b);
            def(a);
        }
        LOAD | LOADI | GETUPVAL | GETUPVAL_REF | NEWTABLE | LFALSESKIP => def(a),
        LOADNIL => {
            for r in a..a + b {
                def(r);
            }
        }
        SETUPVAL | TBC | ERRNNIL | JT | JF | JEQI | JNEQI | JLTI | JNLTI | JLEI | JNLEI | JGTI
        | JNGTI | JGEI | JNGEI | JEQS | JNEQS | JLTI_F | JNLTI_F | JLEI_F | JNLEI_F | JGTI_F
        | JNGTI_F | JGEI_F | JNGEI_F | RETURN1 => u(a),
        JEQ | JNEQ | JLT | JNLT | JLE | JNLE | JLT_II | JNLT_II | JLE_II | JNLE_II | JEQ_II
        | JNEQ_II => {
            u(a);
            u(b);
        }
        // The destination is written on the jump edge only.
        JTSET | JFSET => u(b),
        GETTABLE => {
            u(b);
            u(c);
            def(a);
        }
        SETTABLE => {
            u(a);
            u(b);
            u(c);
        }
        VARARGGET => {
            u(c);
            def(a);
        }
        UNM | BNOT | NOT | LEN => {
            u(b);
            def(a);
        }
        CONCAT => {
            u(b);
            u(c);
            def(a);
        }
        CALL | CALL_R0 | CALL_R1 | CALLS | CALLS_R0 | CALLS_R1 => {
            if matches!(op, CALLS | CALLS_R0 | CALLS_R1) {
                u(i.e() as usize);
            } else {
                u(a);
            }
            if b == 0 {
                for r in a + 4..nregs {
                    u(r);
                }
            } else {
                for r in a + 4..a + 4 + (b - 1) {
                    u(r);
                }
            }
            // The header clobbers `a..a+4`; the results land from `a`.
            if c == 0 {
                for r in a..nregs {
                    def(r);
                }
            } else {
                for r in a..(a + 4).max(a + c - 1) {
                    def(r);
                }
            }
        }
        TAILCALL => {
            u(a);
            let hi = if b == 0 { nregs } else { a + 4 + b - 1 };
            for r in a + 4..hi {
                u(r);
            }
        }
        RETURN => {
            let hi = if b == 0 { nregs } else { a + b - 1 };
            for r in a..hi {
                u(r);
            }
        }
        FORPREP => {
            for r in a..a + 3 {
                u(r);
            }
            for r in a..a + 4 {
                def(r);
            }
        }
        FORLOOP | FORLOOP_I | FORLOOP_F => {
            for r in a..a + 3 {
                u(r);
            }
        }
        TFORPREP => {
            for r in a..a + 4 {
                u(r);
            }
            for r in a + 2..a + TFOR_VARS as usize + 1 {
                def(r);
            }
        }
        TFORCALL | TFORCALL_NEXT | TFORCALL_IPAIRS => {
            for r in [a, a + 1, a + 2, a + 3, a + TFOR_VARS as usize] {
                u(r);
            }
            for r in a + TFOR_VARS as usize..a + TFOR_VARS as usize + b {
                def(r);
            }
            // The position a walk keeps.
            def(a + 3);
        }
        TFORLOOP => u(a + TFOR_VARS as usize),
        SETLIST => {
            u(a);
            let hi = if b == 0 { nregs } else { a + 1 + b };
            for r in a + 1..hi {
                u(r);
            }
        }
        CLOSURE => {
            let child = &proto.prototypes[i.d() as usize];
            for desc in child.upvalue_desc.iter() {
                // Its own register is never read: a local function that
                // captures itself gets the new closure.
                if let UpvalSource::ParentLocal(r) = desc.source
                    && r as usize != a
                {
                    u(r as usize);
                }
            }
            def(a);
        }
        VARARG => {
            if b == 0 {
                for r in a..nregs {
                    def(r);
                }
            } else {
                for r in a..a + b - 1 {
                    def(r);
                }
            }
        }
        VARARGPREP => {
            if proto.needs_vararg_table {
                def(proto.num_params as usize);
            }
        }
        JMP | JMP_BACK | NOP | STOP | CLOSE | RETURN0 | FUNC | LOOP | JIT_ENTRY | JIT_LOOP => {}
        GETTABUP | GETTABUP_INL | GETTABUP_AUX | GETTABUP_ABSENT | GETTABUP_PROTO
        | GETTABUP_REF => def(a),
        SETTABUP | SETTABUP_INL | SETTABUP_AUX | SETTABUP_TRANS | SETTABUP_ABSENT
        | SETTABUP_REF => u(a),
        GETFIELD | GETFIELD_INL | GETFIELD_AUX | GETFIELD_ABSENT | GETFIELD_PROTO => {
            u(b);
            def(a);
        }
        SELF | SELF_INL | SELF_AUX | SELF_ABSENT | SELF_PROTO => {
            u(b);
            def(a);
            def(a + 4);
        }
        SETFIELD | SETFIELD_INL | SETFIELD_AUX | SETFIELD_TRANS | SETFIELD_ABSENT => {
            u(a);
            u(b);
        }
        _ => match op.info().family {
            Family::RegArith | Family::RegBit => {
                u(b);
                u(c);
                def(a);
            }
            Family::ImmArith | Family::ImmBit => {
                u(b);
                def(a);
            }
            _ => unreachable!("use_def of {op:?}"),
        },
    }
    ud.defs = d;
    ud
}

/// Where control goes after the instruction at `pc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flow {
    Next,
    /// Ends the region path (returns, tail calls).
    End,
    Jump(u32),
    /// Falls through to `pc + 1` or jumps to the target.
    Branch(u32),
    /// `LFALSESKIP`: continues at `pc + 2`.
    Skip,
}

pub(crate) fn flow(code: &[Instruction], pc: u32) -> Flow {
    let i = code[pc as usize];
    let target = |off: i32| (pc as i64 + 1 + off as i64) as u32;
    use Op::*;
    match i.op() {
        JMP | JMP_BACK => Flow::Jump(target(i.branch_offset())),
        RETURN | RETURN0 | RETURN1 | TAILCALL | STOP => Flow::End,
        LFALSESKIP => Flow::Skip,
        TFORPREP => Flow::Jump(target(i.branch_offset())),
        FORPREP | FORLOOP | FORLOOP_I | FORLOOP_F | TFORLOOP => {
            Flow::Branch(target(i.branch_offset()))
        }
        op if op.branch_sense().is_some()
            || matches!(op.info().family, Family::CmpReg | Family::CmpImm) =>
        {
            Flow::Branch(target(i.branch_offset()))
        }
        _ => Flow::Next,
    }
}

pub(crate) struct BcBlock {
    pub(crate) start: u32,
    /// One past the last instruction.
    pub(crate) end: u32,
    pub(crate) succs: Vec<u32>,
    pub(crate) preds: Vec<u32>,
}

/// A natural loop of the bytecode CFG.
pub(crate) struct Loop {
    pub(crate) header: u32,
    /// Blocks of the loop, the header included.
    pub(crate) body: Vec<bool>,
    pub(crate) parent: Option<usize>,
    pub(crate) depth: u32,
}

pub(crate) struct Cfg {
    /// The code with JIT words replaced by their originals.
    pub(crate) code: Vec<Instruction>,
    pub(crate) nregs: usize,
    pub(crate) blocks: Vec<BcBlock>,
    pub(crate) block_of: Vec<u32>,
    /// Registers live into each instruction.
    pub(crate) live_in: Vec<RegSet>,
    /// Registers a cell may be open on before each instruction, live there.
    pub(crate) open_in: Vec<RegSet>,
    /// Registers closures assign, so that a call may change them.
    pub(crate) written: RegSet,
    /// To-be-closed variables pending before each instruction, live there.
    pub(crate) tbc_in: Vec<RegSet>,
    /// `TAILCALL`s of the function itself, jumps to its start (pc 1, past
    /// `FUNC`) for a function region.
    pub(crate) self_tails: Vec<u32>,
    pub(crate) loops: Vec<Loop>,
    /// The innermost loop of each block.
    pub(crate) loop_of: Vec<Option<usize>>,
    /// Blocks whose recording sites all lack a record.
    pub(crate) never_ran: Vec<bool>,
}

#[derive(Debug)]
pub(crate) enum CfgError {
    Irreducible,
    /// A to-be-closed variable pending on some paths into a join only.
    MixedClose,
}

/// Whether the site at `pc` left a record of running, or `None` when it is not
/// a recording site.
fn recorded(proto: &Prototype<'_>, i: Instruction, pc: usize) -> Option<bool> {
    let op = i.op();
    let info = op.info();
    let bits = proto.feedback.bits(pc);
    match info.family {
        Family::RegArith | Family::RegBit | Family::ImmArith | Family::ImmBit => {
            let generic = i.generic_op();
            let (misses, locked) = i.adaptive();
            Some(op != generic || misses > 0 || locked || bits != 0)
        }
        Family::Field => Some(true),
        _ => match op {
            Op::GETFIELD | Op::SETFIELD | Op::GETTABUP | Op::SETTABUP | Op::SELF => {
                let (w, _) = proto.feedback.slot(pc)?;
                let ic = proto.feedback.cache(w).get();
                Some(!matches!(ic, InlineCache::Empty) || bits != 0)
            }
            _ => None,
        },
    }
}

impl Cfg {
    pub(crate) fn build(
        proto: &Prototype<'_>,
        code: Vec<Instruction>,
        entry_pc: u32,
        self_tails: Vec<u32>,
    ) -> Result<Cfg, CfgError> {
        let flow = |code: &[Instruction], pc: u32| {
            if self_tails.contains(&pc) {
                Flow::Jump(1)
            } else {
                flow(code, pc)
            }
        };
        let n = code.len();
        let nregs = proto.max_stack_size as usize;
        // Leaders.
        let mut leader = vec![false; n + 1];
        leader[0] = true;
        leader[entry_pc as usize] = true;
        for pc in 0..n as u32 {
            match flow(&code, pc) {
                Flow::Next => {}
                Flow::End => leader[pc as usize + 1] = true,
                Flow::Jump(t) => {
                    leader[t as usize] = true;
                    leader[pc as usize + 1] = true;
                }
                Flow::Branch(t) => {
                    leader[t as usize] = true;
                    leader[pc as usize + 1] = true;
                }
                Flow::Skip => {
                    leader[(pc as usize + 2).min(n)] = true;
                    leader[pc as usize + 1] = true;
                }
            }
        }
        let mut blocks = Vec::new();
        let mut block_of = vec![0u32; n];
        let mut start = 0;
        for pc in 1..=n {
            if leader[pc] || pc == n {
                let id = blocks.len() as u32;
                block_of[start..pc].fill(id);
                blocks.push(BcBlock {
                    start: start as u32,
                    end: pc as u32,
                    succs: Vec::new(),
                    preds: Vec::new(),
                });
                start = pc;
            }
        }
        for b in 0..blocks.len() {
            let last = blocks[b].end - 1;
            let succs = match flow(&code, last) {
                Flow::Next => vec![last + 1],
                Flow::End => vec![],
                Flow::Jump(t) => vec![t],
                Flow::Branch(t) => vec![last + 1, t],
                Flow::Skip => vec![last + 2],
            };
            let succs: Vec<u32> = succs
                .into_iter()
                .filter(|&pc| (pc as usize) < n)
                .map(|pc| block_of[pc as usize])
                .collect();
            for &s in &succs {
                blocks[s as usize].preds.push(b as u32);
            }
            blocks[b].succs = succs;
        }

        // Liveness over the whole function. An open register is used
        // everywhere: it must have a value at every join on the way. So is
        // a pending to-be-closed variable, which the end of its scope reads.
        let open_in = open_in(proto, &code, &blocks);
        let tbc_in = tbc_in(&code, &blocks).ok_or(CfgError::MixedClose)?;
        let nb = blocks.len();
        let uds: Vec<UseDef> = code.iter().map(|&i| use_def(proto, i, nregs)).collect();
        let mut live_in_b = vec![RegSet::EMPTY; nb];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..nb).rev() {
                let mut cur = RegSet::EMPTY;
                for &s in &blocks[b].succs {
                    cur.union(&live_in_b[s as usize]);
                }
                for pc in (blocks[b].start..blocks[b].end).rev() {
                    let ud = &uds[pc as usize];
                    cur.minus(&ud.defs);
                    cur.union(&ud.uses);
                    cur.union(&open_in[pc as usize]);
                    cur.union(&tbc_in[pc as usize]);
                }
                if cur != live_in_b[b] {
                    live_in_b[b] = cur;
                    changed = true;
                }
            }
        }
        let mut live_in = vec![RegSet::EMPTY; n];
        for block in &blocks {
            let mut cur = RegSet::EMPTY;
            for &s in &block.succs {
                cur.union(&live_in_b[s as usize]);
            }
            for pc in (block.start..block.end).rev() {
                let ud = &uds[pc as usize];
                cur.minus(&ud.defs);
                cur.union(&ud.uses);
                cur.union(&open_in[pc as usize]);
                cur.union(&tbc_in[pc as usize]);
                live_in[pc as usize] = cur;
            }
        }

        // Dominators from pc 0.
        let (rpo, order) = rpo_of(&blocks, 0, None);
        let mut idom = vec![u32::MAX; nb];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = u32::MAX;
                for &p in &blocks[b as usize].preds {
                    if idom[p as usize] == u32::MAX {
                        continue;
                    }
                    new = if new == u32::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (new, p);
                        while x != y {
                            while order[x as usize] > order[y as usize] {
                                x = idom[x as usize];
                            }
                            while order[y as usize] > order[x as usize] {
                                y = idom[y as usize];
                            }
                        }
                        x
                    };
                }
                if new != u32::MAX && idom[b as usize] != new {
                    idom[b as usize] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: u32, mut b: u32| -> bool {
            loop {
                if a == b {
                    return true;
                }
                if idom[b as usize] == b || idom[b as usize] == u32::MAX {
                    return false;
                }
                b = idom[b as usize];
            }
        };

        // Natural loops; a retreating edge to a non-dominator is irreducible.
        let mut loops: Vec<Loop> = Vec::new();
        for &b in &rpo {
            for &s in &blocks[b as usize].succs {
                if order[s as usize] <= order[b as usize] {
                    if !dominates(s, b) {
                        return Err(CfgError::Irreducible);
                    }
                    let li = match loops.iter().position(|l| l.header == s) {
                        Some(li) => li,
                        None => {
                            let mut body = vec![false; nb];
                            body[s as usize] = true;
                            loops.push(Loop {
                                header: s,
                                body,
                                parent: None,
                                depth: 0,
                            });
                            loops.len() - 1
                        }
                    };
                    let mut stack = vec![b];
                    while let Some(x) = stack.pop() {
                        if loops[li].body[x as usize] {
                            continue;
                        }
                        loops[li].body[x as usize] = true;
                        for &p in &blocks[x as usize].preds {
                            if order[p as usize] != usize::MAX {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
        // Nesting: the parent is the smallest strictly larger loop holding the header.
        let sizes: Vec<usize> = loops
            .iter()
            .map(|l| l.body.iter().filter(|&&x| x).count())
            .collect();
        for i in 0..loops.len() {
            let mut best: Option<usize> = None;
            for j in 0..loops.len() {
                if i != j
                    && loops[j].body[loops[i].header as usize]
                    && sizes[j] > sizes[i]
                    && best.is_none_or(|k| sizes[j] < sizes[k])
                {
                    best = Some(j);
                }
            }
            loops[i].parent = best;
        }
        for i in 0..loops.len() {
            let mut d = 0;
            let mut p = loops[i].parent;
            while let Some(j) = p {
                d += 1;
                p = loops[j].parent;
            }
            loops[i].depth = d;
        }
        let mut loop_of: Vec<Option<usize>> = vec![None; nb];
        for (b, slot) in loop_of.iter_mut().enumerate() {
            let mut best: Option<usize> = None;
            for (i, l) in loops.iter().enumerate() {
                if l.body[b] && best.is_none_or(|k| sizes[i] < sizes[k]) {
                    best = Some(i);
                }
            }
            *slot = best;
        }

        // What ran.
        let mut ran = vec![false; nb];
        let mut has_site = vec![false; nb];
        for (b, blk) in blocks.iter().enumerate() {
            for pc in blk.start..blk.end {
                if let Some(r) = recorded(proto, code[pc as usize], pc as usize) {
                    has_site[b] = true;
                    ran[b] |= r;
                }
            }
        }
        ran[block_of[entry_pc as usize] as usize] = true;
        let seeds: Vec<u32> = (0..nb as u32).filter(|&b| ran[b as usize]).collect();
        for b in seeds {
            let mut x = b;
            while idom[x as usize] != u32::MAX {
                ran[x as usize] = true;
                if idom[x as usize] == x {
                    break;
                }
                x = idom[x as usize];
            }
        }
        let never_ran: Vec<bool> = (0..nb).map(|b| !ran[b] && has_site[b]).collect();

        Ok(Cfg {
            code,
            nregs,
            blocks,
            block_of,
            live_in,
            open_in,
            written: written(proto),
            tbc_in,
            self_tails,
            loops,
            loop_of,
            never_ran,
        })
    }
}

/// RPO of the blocks reachable from `entry`, and each block's position in it
/// (`usize::MAX` when unreachable). Where `within` is given, a block outside
/// it is reached but its successors are not followed.
pub(crate) fn rpo_of(
    blocks: &[BcBlock],
    entry: u32,
    within: Option<&[bool]>,
) -> (Vec<u32>, Vec<usize>) {
    let n = blocks.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack: Vec<(u32, usize)> = vec![(entry, 0)];
    seen[entry as usize] = true;
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let succs = match within {
            Some(w) if !w[b as usize] => &[][..],
            _ => &blocks[b as usize].succs[..],
        };
        if *i < succs.len() {
            let s = succs[*i];
            *i += 1;
            if !seen[s as usize] {
                seen[s as usize] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    let mut order = vec![usize::MAX; n];
    for (i, &b) in post.iter().enumerate() {
        order[b as usize] = i;
    }
    (post, order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lua::Lua;

    /// The first function made in `src`, analysed.
    fn analyse(src: &str, check: impl Fn(&Prototype<'_>, &Cfg)) {
        let mut lua = Lua::new();
        lua.enter(|ctx| {
            let chunk = ctx.load(src, Some("=c")).expect("loads");
            let proto = chunk.as_lua().expect("a Lua function").proto.prototypes[0];
            let cfg = Cfg::build(&proto, proto.code.iter().collect(), 0, Vec::new());
            check(&proto, &cfg.expect("reducible"));
        });
    }

    fn at(cfg: &Cfg, op: Op, nth: usize) -> usize {
        let mut pcs = (0..cfg.code.len()).filter(|&pc| cfg.code[pc].op() == op);
        pcs.nth(nth).unwrap_or_else(|| panic!("{op:?} {nth}"))
    }

    #[test]
    fn registers_truncate() {
        let mut all = RegSet([u64::MAX; 4]);
        all.truncate(70);
        assert_eq!(all, RegSet([u64::MAX, 63, 0, 0]));
        all.truncate(64);
        assert_eq!(all, RegSet([u64::MAX, 0, 0, 0]));
        all.truncate(0);
        assert_eq!(all, RegSet::EMPTY);
    }

    /// A to-be-closed variable is pending, and live, from its `TBC` to the
    /// `CLOSE` of its scope, on every path: through a `break`, a `goto`
    /// back over its declaration and a `repeat`'s condition. A generic
    /// `for`'s closing value is one from `TFORPREP` on.
    #[test]
    fn pending_from_tbc_to_close() {
        let src = "local function f(g, n)
              local a <close> = g()
              for i = 1, n do
                local b <close> = g(i)
                if i == 3 then break end
                g(b)
              end
              repeat
                local c <close> = g()
                ::again::
                local d <close> = g(c)
                if g(d) then goto again end
              until g(c, d)
              for k in g() do g(k) end
              return n
            end";
        analyse(src, |_, cfg| {
            let pending = |pc: usize| cfg.tbc_in[pc].iter().collect::<Vec<_>>();
            let tbc = |nth: usize| at(cfg, Op::TBC, nth);
            let reg = |nth: usize| cfg.code[tbc(nth)].a() as usize;
            let (a, b, c, d) = (reg(0), reg(1), reg(2), reg(3));
            assert_eq!(pending(tbc(0)), []);
            assert_eq!(pending(tbc(0) + 1), [a]);
            assert_eq!(pending(tbc(1) + 1), [a, b]);
            assert_eq!(pending(tbc(2)), [a]);
            assert_eq!(pending(tbc(3)), [a, c]);
            assert_eq!(pending(tbc(3) + 1), [a, c, d]);
            let prep = at(cfg, Op::TFORPREP, 0);
            let closing = cfg.code[prep].a() as usize + 2;
            assert_eq!(pending(prep), [a]);
            assert_eq!(pending(at(cfg, Op::TFORCALL, 0)), [a, closing]);
            let ret = at(cfg, Op::RETURN, 0);
            assert_eq!(pending(ret), [a]);
            assert!(cfg.live_in[ret].contains(a));
            // Every `CLOSE` ends a scope that is pending there.
            for pc in (0..cfg.code.len()).filter(|&pc| cfg.code[pc].op() == Op::CLOSE) {
                let from = cfg.code[pc].a() as usize;
                assert!(pending(pc).iter().any(|&r| r >= from), "CLOSE at {pc}");
                assert!(pending(pc + 1).iter().all(|&r| r < from), "after {pc}");
            }
        });
    }

    /// A register is open from the closure to the close of its scope.
    #[test]
    fn open_from_closure_to_close() {
        let src = "local function f(g, n)
              local a = 1
              for i = 1, n do
                local x = i
                g(function() x = x + a end)
                x = 2
              end
              a = 3
              g(a)
            end";
        analyse(src, |_, cfg| {
            let open = |pc: usize| cfg.open_in[pc].iter().collect::<Vec<_>>();
            let made = at(cfg, Op::CLOSURE, 0);
            let close = at(cfg, Op::CLOSE, 0);
            // `a` (2) and `x`, above the loop's registers.
            assert_eq!(open(close).len(), 2);
            assert_eq!(open(close)[0], 2);
            assert_eq!(open(close + 1), [2]);
            // Around the loop `a` may be open before the closure is made.
            assert_eq!(open(made), [2]);
            assert_eq!(open(2), []);
            let written: Vec<usize> = cfg.written.iter().collect();
            assert_eq!(written, [open(close)[1]]);
        });
    }

    /// An assignment by a closure of the closure counts.
    #[test]
    fn written_by_an_inner_closure() {
        let src = "local function f()
              local a, b = 1, 1
              a, b = 2, 2
              return function()
                return function() a = 3 end, function() return b end
              end
            end";
        analyse(src, |proto, cfg| {
            assert_eq!(captured(proto).iter().collect::<Vec<_>>(), [0, 1]);
            assert_eq!(cfg.written.iter().collect::<Vec<_>>(), [0]);
        });
    }

    /// A register open on one path into a join is live on the other, up to
    /// where it is written, so that the joins there keep its value.
    #[test]
    fn open_registers_are_live_on_every_path() {
        let src = "local function t(a, b, g)
              local x = 0
              if a then g(function() x = x + 1 return x end)
              else if b then x = 1 end g() end
              g()
            end";
        analyse(src, |_, cfg| {
            let set = at(cfg, Op::LOADI, 0);
            for pc in set + 1..at(cfg, Op::RETURN, 0) + 1 {
                // Written again at the next.
                if pc != at(cfg, Op::LOADI, 1) {
                    assert!(cfg.live_in[pc].contains(3), "x at {pc}");
                }
            }
        });
    }

    /// A local function that captures itself does not read its register.
    #[test]
    fn own_register_is_not_live() {
        let src = "local function f(n)
              local function fact(k) if k < 2 then return 1 end return k * fact(k - 1) end
              return fact(n)
            end";
        analyse(src, |_, cfg| {
            let pc = at(cfg, Op::CLOSURE, 0);
            assert!(!cfg.live_in[pc].contains(1));
        });
    }
}
