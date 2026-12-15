//! A call's rewrite (section 4.5): the arguments to their slots, then the
//! callee's fast entry where it is a Lua function of fixed arity with one,
//! the native adapter (`abi::native_adapter`) where it is a native, else a
//! level's call of the header (`vm::ops::call::enter`), which takes any
//! callee. Each gives the first result, the count and the results pointer
//! (`Op::Result`).

use super::emit::Emitter;
use super::fields::Field;
use super::ops::{Cc, Op};
use super::types::{Rep, TypeSet};
use super::{Inst, Val};
use crate::instruction::Instruction;
use crate::vm::frame::HDR;

impl Emitter {
    pub(super) fn call_rewrite(&mut self, i: &Inst) -> Val {
        let site = self.sites.calls[i.aux as usize];
        let fs = Val(i.c);
        let run: Vec<Val> = self.g.run(i.a, i.b).iter().map(|&x| Val(x)).collect();
        let (callee, args) = (run[0], &run[1..]);
        let a = site.a as u32;
        for (k, &v) in args.iter().enumerate() {
            self.emit(
                Op::SlotStore,
                Rep::None,
                (a + 4 + k as u32) as u16,
                v.0,
                0,
                0,
            );
        }
        let base = self.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let count = if site.b != 0 {
            self.k64(Rep::I64, site.b as u64 - 1)
        } else {
            self.count_to_top(base, a + HDR as u32)
        };
        // The results this call's readers take: the first alone, or all three.
        let all = site.c == 0 || site.c > 2;
        // Every native's entry is the adapter.
        let adapter = crate::jit::backend::target::abi::native_adapter as *const () as u64;
        // A native the builder guarded: its cell is a constant.
        if site.native_cell != 0 {
            let cell = self.k64(Rep::Ptr, site.native_cell);
            self.emit(
                Op::Store,
                Rep::None,
                Field::HdrCell as u16,
                base.0,
                cell.0,
                a,
            );
            let entry = self.k64(Rep::Ptr, adapter);
            let t = self.emit(Op::CallEntry, Rep::Val, a as u16, entry.0, count.0, fs.0);
            let [first, n, at] = self.results(t, all);
            self.results.push([first, n, at]);
            return first;
        }
        let mut on = self.new_join::<3>();
        // Every test that fails goes to one level's call.
        let mut slow = self.new_join::<0>();
        let is_fn = self.emit(Op::IsType, Rep::B1, TypeSet::FUN.bits(), callee.0, 0, 0);
        let fun = self.fork_or_leave(is_fn, false, &mut slow, []);
        if self.arm(fun) {
            let f = self.proved(is_fn, true, callee, TypeSet::FUN);
            let p = self.unboxed(f, TypeSet::FUN);
            // Word 0 for either arm; the level's call writes it again.
            self.emit(Op::Store, Rep::None, Field::HdrCell as u16, base.0, p.0, a);
            let kind = self.load(Field::FnKind, p, 0);
            let zero = self.k32(Rep::I32, 0);
            let fixed = self.cmp(Op::Cmp, Cc::Eq, kind, zero);
            let (lua, other) = self.fork(fixed, false, false);
            if self.arm(lua) {
                let proto = self.load(Field::FnProto, p, 0);
                let entry = self.load(Field::ProtoFast, proto, 0);
                let null = self.k64(Rep::I64, 0);
                let has = self.cmp(Op::Cmp, Cc::Ne, entry, null);
                let fast = self.fork_or_leave(has, false, &mut slow, []);
                if self.arm(fast) {
                    let flags = self.k64(Rep::I64, 0);
                    self.emit(
                        Op::Store,
                        Rep::None,
                        Field::HdrRet as u16,
                        base.0,
                        flags.0,
                        a,
                    );
                    let t = self.emit(Op::CallEntry, Rep::Val, a as u16, entry.0, count.0, fs.0);
                    let r = self.results(t, all);
                    self.leave(&mut on, r);
                }
            }
            if self.arm(other) {
                // A vararg Lua function (1) goes to the level; a native, whose
                // byte is its niche, to its entry. Word 1 is the adapter's.
                let one = self.k32(Rep::I32, 1);
                let native = self.cmp(Op::Cmp, Cc::Ne, kind, one);
                let n = self.fork_or_leave(native, false, &mut slow, []);
                if self.arm(n) {
                    let entry = self.k64(Rep::Ptr, adapter);
                    let t = self.emit(Op::CallEntry, Rep::Val, a as u16, entry.0, count.0, fs.0);
                    let r = self.results(t, all);
                    self.leave(&mut on, r);
                }
            }
        }
        // Whatever the fast path does not take: a level's call of the header.
        if self.join(slow).is_some() {
            self.emit(Op::SlotStore, Rep::None, a as u16, callee.0, 0, 0);
            let ret = crate::jit::backend::target::abi::ret_to_native;
            let ret = self.k64(Rep::I64, crate::vm::abi::handler_bits(ret));
            self.emit(Op::Store, Rep::None, Field::HdrRet as u16, base.0, ret.0, a);
            self.emit(
                Op::Store,
                Rep::None,
                Field::HdrCaller as u16,
                base.0,
                base.0,
                a,
            );
            let after = self.code + (site.pc as u64 + 1) * size_of::<Instruction>() as u64;
            let after = self.k64(Rep::I64, after);
            self.emit(
                Op::Store,
                Rep::None,
                Field::HdrPc as u16,
                base.0,
                after.0,
                a,
            );
            let k = self.k64(Rep::I64, 8 * a as u64);
            let hdr = self.op2(Op::Add, Rep::I64, base, k);
            let t = self.emit(Op::CallLevel, Rep::Val, a as u16, count.0, hdr.0, fs.0);
            let r = self.results(t, all);
            self.leave(&mut on, r);
        }
        let [first, n, at] = self.join(on).unwrap_or([Val::NONE; 3]);
        self.results.push([first, n, at]);
        first
    }

    /// Call `t`'s results: the first, and where `all`, the count and the
    /// results pointer; none otherwise, which the join passes on as none.
    fn results(&mut self, t: Val, all: bool) -> [Val; 3] {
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
