//! A call's rewrite. A known Lua callee of fixed arity is
//! called at its register entry, its first parameters in registers. Any
//! other callee has its arguments in its slots: a native is called through
//! its adapter (`abi::native_adapter`), a Lua function of fixed arity at its
//! prototype's fast entry where there is one, and everything else by a
//! level's call of the header (`vm::ops::call::enter`), which takes any
//! callee. Each gives the first result, the count and the results pointer
//! (`Op::Result`).
//!
//! A call is not a terminator: it returns to the next instruction, and its
//! paths meet in an ordinary join. Calls sharing a return block would need
//! the allocator's moves between a call and its results.

use super::emit::{Emitter, Join};
use super::fields::Field;
use super::ops::{Cc, Heaps, Op};
use super::sites::{CallSite, Known, KnownLua};
use super::types::{Rep, TypeSet};
use super::{Inst, Val};
use crate::env::value::Value;
use crate::instruction::Instruction;
use crate::jit::backend::target::abi;
use crate::vm::frame::HDR;

/// What a call's paths share.
#[derive(Clone, Copy)]
struct Parts {
    site: CallSite,
    base: Val,
    /// The argument count.
    count: Val,
    fs: Val,
}

impl Parts {
    /// The header's slot.
    fn a(&self) -> u32 {
        self.site.a as u32
    }

    /// Whether the readers take all three results, not the first alone.
    fn all(&self) -> bool {
        self.site.c == 0 || self.site.c > 2
    }
}

impl Emitter {
    pub(super) fn call_rewrite(&mut self, i: &Inst) -> Val {
        let site = self.sites.calls[i.aux as usize];
        let fs = Val(i.c);
        let run: Vec<Val> = self.g.run(i.a, i.b).iter().map(|&x| Val(x)).collect();
        let callee = run[0];
        let args = &run[1..];
        let cell = match site.known {
            Known::None => Val::NONE,
            // Known by its prototype: the pointer the builder's check gave.
            Known::Lua(KnownLua { cell: 0, .. }) => self.unboxed(callee, TypeSet::FUN),
            Known::Native(c) | Known::Lua(KnownLua { cell: c, .. }) => self.k64(Rep::Ptr, c),
        };
        let a = site.a as u32;
        let base = self.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        if let Known::Lua(k) = site.known
            && !k.vararg
            && site.b != 0
            // A missing parameter past the frame's window is the fast
            // entry's to fill.
            && (k.params <= abi::REG_ARGS
                || args.len() >= k.params as usize
                || a + HDR as u32 + k.params as u32 <= self.slots)
        {
            let count = Val::NONE;
            let p = Parts {
                site,
                base,
                count,
                fs,
            };
            let r = self.call_direct(&p, i.aux, k, cell, args);
            self.results.push(r);
            return r[0];
        }
        for (k, &v) in args.iter().enumerate() {
            let slot = a + HDR as u32 + k as u32;
            self.emit(Op::SlotStore, Rep::None, slot as u16, v.0, 0, 0);
        }
        let count = if site.b != 0 {
            self.k64(Rep::I64, site.b as u64 - 1)
        } else {
            self.count_to_top(base, a + HDR as u32)
        };
        let p = Parts {
            site,
            base,
            count,
            fs,
        };
        let mut on = self.new_join::<3>();
        // Every test that fails goes to one level's call.
        let mut slow = self.new_join::<0>();
        match site.known {
            Known::Native(_) => {
                self.header(&p, Field::HdrCell, cell);
                let r = self.call_native(&p);
                self.results.push(r);
                return r[0];
            }
            Known::Lua(k) if !k.vararg => {
                self.header(&p, Field::HdrCell, cell);
                let proto = self.k64(Rep::Ptr, k.proto);
                self.call_fast(&p, proto, &mut on);
            }
            Known::Lua(_) => self.leave(&mut slow, []),
            Known::None => self.call_unknown(&p, callee, &mut on, &mut slow),
        }
        // Whatever the fast path does not take: a level's call of the header.
        if self.join(slow).is_some() {
            self.emit(Op::SlotStore, Rep::None, a as u16, callee.0, 0, 0);
            let ret = self.k64(Rep::I64, crate::vm::abi::handler_bits(abi::ret_to_native));
            self.header(&p, Field::HdrRet, ret);
            self.header(&p, Field::HdrCaller, base);
            let after = self.code + (site.pc as u64 + 1) * size_of::<Instruction>() as u64;
            let after = self.k64(Rep::I64, after);
            self.header(&p, Field::HdrPc, after);
            let k = self.k64(Rep::I64, 8 * a as u64);
            let hdr = self.op2(Op::Add, Rep::I64, base, k);
            let t = self.emit(Op::CallLevel, Rep::Val, a as u16, count.0, hdr.0, fs.0);
            let r = self.call_results(t, p.all());
            self.leave(&mut on, r);
        }
        let r = self.join(on).unwrap_or([Val::NONE; 3]);
        self.results.push(r);
        r[0]
    }

    /// Store a word of the header the call writes.
    fn header(&mut self, p: &Parts, f: Field, v: Val) {
        self.emit(Op::Store, Rep::None, f as u16, p.base.0, v.0, p.a());
    }

    /// The call of known callee `k`, closure `cell`, at its register entry
    /// (`abi::known_miss` while it has none): the first parameters in
    /// registers, the rest in the callee's slots, missing ones nil.
    fn call_direct(
        &mut self,
        p: &Parts,
        site: u16,
        k: KnownLua,
        cell: Val,
        args: &[Val],
    ) -> [Val; 3] {
        let nil = self.k64(Rep::Val, Value::nil().to_raw());
        let mut regs = Vec::with_capacity(abi::REG_ARGS as usize);
        for j in 0..k.params as usize {
            let v = args.get(j).copied().unwrap_or(nil);
            if j < abi::REG_ARGS as usize {
                regs.push(v.0);
            } else {
                let slot = p.a() + HDR as u32 + j as u32;
                self.emit(Op::SlotStore, Rep::None, slot as u16, v.0, 0, 0);
            }
        }
        self.header(p, Field::HdrCell, cell);
        let flags = self.k64(Rep::I64, 0);
        self.header(p, Field::HdrRet, flags);
        let at = self.g.extra.len() as u32;
        let n = regs.len() as u32;
        self.g.extra.extend(regs);
        let t = self.emit(Op::CallDirect, Rep::Val, site, at, n, p.fs.0);
        self.call_results(t, p.all())
    }

    /// The call of a callee the builder knows nothing of, a level's call of
    /// the header its `slow`.
    fn call_unknown(&mut self, p: &Parts, callee: Val, on: &mut Join<3>, slow: &mut Join<0>) {
        let is_fn = self.emit(Op::IsType, Rep::B1, TypeSet::FUN.bits(), callee.0, 0, 0);
        let fun = self.fork_or_leave(is_fn, false, slow, []);
        if !self.arm(fun) {
            return;
        }
        let f = self.proved(is_fn, true, callee, TypeSet::FUN);
        let f = self.unboxed(f, TypeSet::FUN);
        // Word 0 for either arm; the level's call writes it again.
        self.header(p, Field::HdrCell, f);
        let kind = self.load(Field::FnKind, f, 0);
        let zero = self.k32(Rep::I32, 0);
        let fixed = self.cmp(Op::Cmp, Cc::Eq, kind, zero);
        let (lua, other) = self.fork(fixed, false, false);
        if self.arm(lua) {
            let proto = self.load(Field::FnProto, f, 0);
            self.call_fast(p, proto, on);
        }
        if self.arm(other) {
            // A vararg Lua function (1) goes to the level; a native, whose
            // byte is its niche, to its entry.
            let one = self.k32(Rep::I32, 1);
            let native = self.cmp(Op::Cmp, Cc::Ne, kind, one);
            let n = self.fork_or_leave(native, false, slow, []);
            if self.arm(n) {
                let r = self.call_native(p);
                self.leave(on, r);
            }
        }
    }

    /// The call of `proto`'s fast entry: never null, as a prototype without
    /// a region has `abi::direct_miss` there, which goes on in a level.
    fn call_fast(&mut self, p: &Parts, proto: Val, on: &mut Join<3>) {
        let entry = self.load(Field::ProtoFast, proto, 0);
        let flags = self.k64(Rep::I64, 0);
        self.header(p, Field::HdrRet, flags);
        let r = self.call_entry(p, entry);
        self.leave(on, r);
    }

    /// A tail call's rewrite: the callee's parameters laid out in the
    /// frame's own place, word 0 its cell, and on to its entry. Nothing here
    /// can fail: the stores overwrite the registers a leave would restore.
    pub(super) fn tail_rewrite(&mut self, i: &Inst) -> Val {
        let site = self.sites.calls[i.aux as usize];
        let run: Vec<Val> = self.g.run(i.a, i.b).iter().map(|&x| Val(x)).collect();
        let (callee, args) = (run[0], &run[1..]);
        let base = self.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let known = match site.known {
            Known::Lua(k) if !k.vararg => Some(k),
            Known::None => None,
            _ => crate::jit::bug!("a tail call of {:?}", site.known),
        };
        let cell = match known {
            Some(KnownLua { cell: c, .. }) if c != 0 => self.k64(Rep::Ptr, c),
            _ => self.unboxed(callee, TypeSet::FUN),
        };
        if let Some(k) = known
            && site.b != 0
            && (k.params <= abi::REG_ARGS
                || args.len() >= k.params as usize
                || k.params as u32 <= self.slots)
        {
            let nil = self.k64(Rep::Val, Value::nil().to_raw());
            let mut regs = Vec::with_capacity(abi::REG_ARGS as usize);
            for j in 0..k.params as usize {
                let v = args.get(j).copied().unwrap_or(nil);
                if j < abi::REG_ARGS as usize {
                    regs.push(v.0);
                } else {
                    self.emit(Op::SlotStore, Rep::None, j as u16, v.0, 0, 0);
                }
            }
            self.emit(
                Op::Store,
                Rep::None,
                Field::FrameCell as u16,
                base.0,
                cell.0,
                0,
            );
            let at = self.g.extra.len() as u32;
            let n = regs.len() as u32;
            self.g.extra.extend(regs);
            return self.emit(Op::TailDirect, Rep::None, i.aux, at, n, 0);
        }
        for (j, &v) in args.iter().enumerate() {
            self.emit(Op::SlotStore, Rep::None, j as u16, v.0, 0, 0);
        }
        self.emit(
            Op::Store,
            Rep::None,
            Field::FrameCell as u16,
            base.0,
            cell.0,
            0,
        );
        let proto = match known {
            Some(k) => self.k64(Rep::Ptr, k.proto),
            None => self.load(Field::FnProto, cell, 0),
        };
        let entry = self.load(Field::ProtoFast, proto, 0);
        if site.b != 0 {
            let count = self.k64(Rep::I64, args.len() as u64);
            return self.emit(Op::TailEntry, Rep::None, 0, entry.0, count.0, 0);
        }
        // The arguments up to `top` are in their slots, above where they
        // go: an ascending copy. Everything else is read before it.
        let from = site.a as u32 + HDR as u32;
        let count = self.count_to_top(base, from);
        let shift = self.k64(Rep::I64, from as u64);
        let one = self.k64(Rep::I64, 1);
        let first = self.k64(Rep::I64, args.len() as u64);
        let item = Field::StackItem as u16;
        let (lp, [at]) = self.loop_open(Heaps::SLOT | Heaps::FRAME, Val(i.c), [first]);
        let more = self.cmp(Op::Cmp, Cc::Lt, at, count);
        let (body, done) = self.fork(more, false, false);
        if self.arm(body) {
            let src = self.op2(Op::Add, Rep::I64, at, shift);
            let v = self.emit(Op::LoadIdx, Rep::Val, item, base.0, src.0, u32::MAX);
            self.emit(Op::StoreIdx, Rep::None, item, base.0, at.0, v.0);
            let next = self.op2(Op::Add, Rep::I64, at, one);
            self.loop_back(lp, [next]);
        }
        if self.arm(done) {
            return self.emit(Op::TailEntry, Rep::None, 0, entry.0, count.0, 0);
        }
        Val::NONE
    }

    /// The call of a native: every one's entry is the adapter, which writes
    /// word 1.
    fn call_native(&mut self, p: &Parts) -> [Val; 3] {
        let entry = self.k64(Rep::Ptr, abi::native_adapter as *const () as u64);
        self.call_entry(p, entry)
    }

    fn call_entry(&mut self, p: &Parts, entry: Val) -> [Val; 3] {
        let a = p.a() as u16;
        let t = self.emit(Op::CallEntry, Rep::Val, a, entry.0, p.count.0, p.fs.0);
        self.call_results(t, p.all())
    }

    /// Call `t`'s results: the first, and where `all`, the count and the
    /// results pointer; none otherwise, which the join passes on as none.
    fn call_results(&mut self, t: Val, all: bool) -> [Val; 3] {
        if !all {
            return [t, Val::NONE, Val::NONE];
        }
        let n = self.emit(Op::Result, Rep::I64, 1, t.0, 0, 0);
        let at = self.emit(Op::Result, Rep::Ptr, 2, t.0, 0, 0);
        [t, n, at]
    }

    /// The count of the values from slot `from` up to the thread's `top`.
    pub(crate) fn count_to_top(&mut self, base: Val, from: u32) -> Val {
        let thread = self.emit(Op::Thread, Rep::Ptr, 0, 0, 0, 0);
        let top = self.load(Field::ThreadTop, thread, 0);
        let stack = self.load(Field::ThreadStack, thread, 0);
        let bytes = self.op2(Op::Sub, Rep::I64, base, stack);
        let three = self.k64(Rep::I64, 3);
        let index = self.op2(Op::Shr, Rep::I64, bytes, three);
        let from = self.k64(Rep::I64, from as u64);
        let start = self.op2(Op::Add, Rep::I64, index, from);
        self.op2(Op::Sub, Rep::I64, top, start)
    }
}
