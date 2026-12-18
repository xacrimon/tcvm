//! A vararg function's own bytecodes. Its frame's extras lie below its
//! header (`vm::frame`), `d` slots above its function slot: word 0's top
//! bits, which the frame never changes.

use super::Builder;
use crate::env::value::Value;
use crate::instruction::Instruction;
use crate::jit::ir::Val;
use crate::jit::ir::fields::Field;
use crate::jit::ir::ops::{Cc, ExitTag, Heaps, Helper, Op};
use crate::jit::ir::types::{Rep, TypeSet};
use crate::vm::frame::HDR;

impl<'gc> Builder<'_, 'gc> {
    /// The frame's vararg count and its base.
    fn extras(&mut self) -> (Val, Val) {
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let w = self.e.load(Field::FrameWord, base, 0);
        let k = self.e.k64(Rep::I64, 48);
        let d = self.e.op2(Op::Shr, Rep::I64, w, k);
        let fixed = self
            .e
            .k64(Rep::I64, (HDR + self.proto.num_params as usize) as u64);
        (self.e.op2(Op::Sub, Rep::I64, d, fixed), base)
    }

    /// Extra `k`, a count: read where there is one, else nil. The word read
    /// for one that is missing is the frame's own, below its base.
    fn extra(&mut self, nv: Val, base: Val, k: Val) -> Val {
        let below = self.e.k64(Rep::I64, HDR as u64);
        let at = self.e.op2(Op::Sub, Rep::I64, k, below);
        let at = self.e.op2(Op::Sub, Rep::I64, at, nv);
        let item = Field::StackItem as u16;
        let v = (self.e).emit(Op::LoadIdx, Rep::Val, item, base.0, at.0, u32::MAX);
        let has = self.e.cmp(Op::Cmp, Cc::Lo, k, nv);
        let nil = self.e.k64(Rep::Val, Value::nil().to_raw());
        self.e.emit(Op::Select, Rep::Val, 0, has.0, v.0, nil.0)
    }

    /// `VARARGPREP`: the frame is laid out; a function that names its
    /// varargs as a table gets it in `R[np]`. The collector is checked here
    /// in every vararg function: one that allocates only through cold
    /// helpers, called by a native that never checks, would never collect.
    pub(super) fn varargprep(&mut self, pc: u32) {
        if self.proto.needs_vararg_table {
            let np = self.proto.num_params;
            let t = self.e.call(Helper::VarargTable, np as u32, &[]);
            self.set(np, t);
        }
        let after = self.state_at(pc + 1);
        let tag = ExitTag::Gc as u16;
        self.e.emit(Op::GcCheck, Rep::None, tag, after.0, 0, 0);
    }

    /// `VARARG a b`: `b - 1` extras, nil past the last, into `R[a..]`; or
    /// all of them, copied by a loop, and `top` past them, the frame leaving
    /// where the stack must grow for them. From the vararg table, the
    /// interpreter's.
    pub(super) fn vararg(&mut self, i: Instruction) {
        let (a, b) = (i.a(), i.b());
        if self.proto.needs_vararg_table {
            return self.deopt(ExitTag::Leave);
        }
        if b == 0 {
            let s = self.state();
            let (nv, base) = self.extras();
            let thread = self.e.emit(Op::Thread, Rep::Ptr, 0, 0, 0, 0);
            let three = self.e.k64(Rep::I64, 3);
            let first = self.e.k64(Rep::I64, a as u64);
            let last = self.e.op2(Op::Add, Rep::I64, nv, first);
            let end = self.e.load(Field::ThreadStackEnd, thread, 0);
            let room = self.e.op2(Op::Sub, Rep::I64, end, base);
            let room = self.e.op2(Op::Shr, Rep::I64, room, three);
            let fits = self.e.cmp(Op::Cmp, Cc::Le, last, room);
            let tag = ExitTag::Leave as u16;
            (self.e).emit(Op::Guard, Rep::None, tag, fits.0, s.0, u32::MAX);
            let stack = self.e.load(Field::ThreadStack, thread, 0);
            let index = self.e.op2(Op::Sub, Rep::I64, base, stack);
            let index = self.e.op2(Op::Shr, Rep::I64, index, three);
            let top = self.e.op2(Op::Add, Rep::I64, index, last);
            let field = Field::ThreadTop as u16;
            (self.e).emit(Op::Store, Rep::None, field, thread.0, top.0, 0);
            // The extras end at the header and `R[a]` is at or above the
            // base: the ranges do not overlap.
            let below = self.e.k64(Rep::I64, HDR as u64);
            let from = self.e.op2(Op::Add, Rep::I64, nv, below);
            let (zero, one) = (self.e.k64(Rep::I64, 0), self.e.k64(Rep::I64, 1));
            let item = Field::StackItem as u16;
            // Opened before the loop: what follows is outside it.
            let mut on = self.e.new_join::<0>();
            let (lp, [k]) = self.e.loop_open(Heaps::SLOT | Heaps::FRAME, s, [zero]);
            let more = self.e.cmp(Op::Cmp, Cc::Lt, k, nv);
            let (body, done) = self.e.fork(more, false, false);
            if self.e.arm(body) {
                let src = self.e.op2(Op::Sub, Rep::I64, k, from);
                let v = (self.e).emit(Op::LoadIdx, Rep::Val, item, base.0, src.0, u32::MAX);
                let dst = self.e.op2(Op::Add, Rep::I64, k, first);
                (self.e).emit(Op::StoreIdx, Rep::None, item, base.0, dst.0, v.0);
                let next = self.e.op2(Op::Add, Rep::I64, k, one);
                self.e.loop_back(lp, [next]);
            }
            if self.e.arm(done) {
                self.e.leave(&mut on, []);
            }
            if self.e.join(on).is_none() {
                return;
            }
            // What landed is in the slots, up to `top`.
            let after = self.cfg.live_in[self.pc as usize + 1];
            for r in after.iter().filter(|&r| r >= a as usize) {
                let x = self.e.emit(Op::SlotLoad, Rep::Val, r as u16, 0, 0, 0);
                self.set(r as u8, x);
            }
            self.open_top = Some(a);
            return;
        }
        let (nv, base) = self.extras();
        for k in 0..b - 1 {
            let ki = self.e.k64(Rep::I64, k as u64);
            let v = self.extra(nv, base, ki);
            self.set(a + k, v);
        }
    }

    /// `VARARGGET a _ c`: `R[a]` the vararg `R[c]` names: by a small
    /// integer the extra or nil, else as `vararg_get` answers.
    pub(super) fn varargget(&mut self, i: Instruction) {
        let (a, c) = (i.a(), i.c());
        let key = self.reg(c);
        let f = self.e.fact(key);
        let v = if !f.pending() && TypeSet::SMALL.contains(f.set) {
            let k = self.e.unboxed(key, TypeSet::SMALL);
            let k = self.e.op1(Op::SExt32, Rep::I64, k);
            let one = self.e.k64(Rep::I64, 1);
            let k = self.e.op2(Op::Sub, Rep::I64, k, one);
            let (nv, base) = self.extras();
            self.extra(nv, base, k)
        } else {
            self.e.call(Helper::VarargGet, 0, &[key])
        };
        self.set(a, v);
    }
}
