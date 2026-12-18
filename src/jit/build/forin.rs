//! The generic `for`. `TFORPREP` speculates the form the interpreter last
//! gave the loop's `TFORCALL` word, under the guards that make it that form
//! again; each step guards what it reads, so a region entered inside the
//! loop needs nothing else. The position (`R[a+3]`) is an ordinary
//! register: the loop's parameter typing keeps it unboxed.

use super::Builder;
use crate::env::value::Value;
use crate::instruction::{Instruction, Op as Bc, TFOR_VARS};
use crate::jit::ir::Val;
use crate::jit::ir::fields::Field;
use crate::jit::ir::ops::{Cc, ExitTag, Heaps, Helper, Op};
use crate::jit::ir::sites::Known;
use crate::jit::ir::types::{Rep, TypeSet};
use crate::vm::ops::control::TFOR_IPAIRS;

/// The first position past a table's array part (`env::table::POS_PART_SHIFT`).
const PAST_ARRAY: u32 = 1 << crate::env::table::POS_PART_SHIFT;

impl<'gc> Builder<'_, 'gc> {
    fn nil(&mut self) -> Val {
        self.e.k64(Rep::Val, Value::nil().to_raw())
    }

    fn small(&mut self, k: i32) -> Val {
        self.e.k64(Rep::Val, Value::small(k).to_raw())
    }

    /// Leave with `tag` unless `v` is the constant `k`.
    fn guard_is(&mut self, v: Val, k: Val, tag: ExitTag, state: Val) {
        let same = self.e.cmp(Op::Cmp, Cc::Eq, v, k);
        (self.e).emit(Op::Guard, Rep::None, tag as u16, same.0, state.0, u32::MAX);
    }

    /// `TFORPREP`, as `op_tforprep` leaves the registers for the form the
    /// `TFORCALL` at `to` has: a walk by position needs the iterator and a
    /// table state it was chosen for; any other iterator is called. A value
    /// to close leaves.
    pub(super) fn tforprep(&mut self, pc: u32, i: Instruction, to: u32) {
        let a = i.a();
        let (iter, st, control, closing) = (
            self.reg(a),
            self.reg(a + 1),
            self.reg(a + 2),
            self.reg(a + 3),
        );
        let s = self.state();
        let at = (pc as i64 + 1 + i.branch_offset() as i64) as usize;
        let word = self.cfg.code[at];
        if word.generic_op() != Bc::TFORCALL {
            return self.deopt(ExitTag::Unsupported);
        }
        let closes = self.e.emit(Op::Truthy, Rep::B1, 0, closing.0, 0, 0);
        let tag = ExitTag::Leave as u16;
        (self.e).emit(Op::GuardNot, Rep::None, tag, closes.0, s.0, u32::MAX);
        let pos = match word.op() {
            Bc::TFORCALL_NEXT => {
                let next = self.konst(Value::function(self.ctx.next_fn()));
                self.guard_is(iter, next, ExitTag::Const, s);
                let nil = self.nil();
                self.guard_is(control, nil, ExitTag::Type, s);
                self.e.check_type(st, TypeSet::TAB, ExitTag::Type, s);
                self.small(0)
            }
            Bc::TFORCALL_IPAIRS => {
                let step = self.konst(Value::function(self.ctx.ipairs_iter()));
                self.guard_is(iter, step, ExitTag::Const, s);
                self.e.check_type(st, TypeSet::TAB, ExitTag::Type, s);
                self.small(TFOR_IPAIRS)
            }
            _ => self.nil(),
        };
        if self.e.cur.is_none() {
            return;
        }
        self.set(a + TFOR_VARS, control);
        self.set(a + 2, closing);
        self.set(a + 3, pos);
        self.jump(to);
    }

    /// The loop variables a step gives: the key and the value, then nil.
    fn set_vars(&mut self, i: Instruction, key: Val, value: Val) {
        let (a, count) = (i.a(), i.b());
        let vars = a + TFOR_VARS;
        self.set(vars, key);
        if count > 1 {
            self.set(vars + 1, value);
        }
        for k in 2..count {
            let nil = self.nil();
            self.set(vars + k, nil);
        }
    }

    /// A `TFORCALL` by the form its word has.
    pub(super) fn tforcall(&mut self, i: Instruction) {
        match i.op() {
            Bc::TFORCALL_NEXT => self.tfor_next(i),
            Bc::TFORCALL_IPAIRS => self.tfor_ipairs(i),
            _ => self.tfor_call(i),
        }
    }

    /// The `next` step by position: the array part here, the first item
    /// that is not nil from the position on; the other parts by
    /// `TforNext`, through the frame's slots. The end leaves the key nil.
    fn tfor_next(&mut self, i: Instruction) {
        let (a, count) = (i.a(), i.b());
        let s = self.state();
        let (tv, pv) = (self.reg(a + 1), self.reg(a + 3));
        let t = self.e.check_type(tv, TypeSet::TAB, ExitTag::Type, s);
        let p = self.e.check_type(pv, TypeSet::SMALL, ExitTag::Type, s);
        let past = self.e.k32(Rep::I32, PAST_ARRAY);
        let one = self.e.k32(Rep::I32, 1);
        let in_array = self.e.cmp(Op::Cmp, Cc::Lo, p, past);
        // The key, the value and the position after.
        let mut done = self.e.new_join::<3>();
        // On by the helper, from this position.
        let mut rest = self.e.new_join::<1>();
        let scan = self.e.fork_or_leave(in_array, false, &mut rest, [pv]);
        if self.e.arm(scan) {
            let n = self.e.load(Field::ASize, t, 0);
            let arr = self.e.load(Field::Array, t, 0);
            let (lp, [k]) = self.e.loop_open(Heaps::empty(), s, [p]);
            let more = self.e.cmp(Op::Cmp, Cc::Lo, k, n);
            let (body, end) = self.e.fork(more, false, false);
            if self.e.arm(body) {
                let at = self.e.op1(Op::ZExt32, Rep::I64, k);
                let item = Field::Item as u16;
                let v = (self.e).emit(Op::LoadIdx, Rep::Val, item, arr.0, at.0, u32::MAX);
                let next = self.e.op2(Op::Add, Rep::I32, k, one);
                let nil = self.e.is_nil(v);
                let (skip, hit) = self.e.fork(nil, false, false);
                if self.e.arm(skip) {
                    self.e.loop_back(lp, [next]);
                }
                if self.e.arm(hit) {
                    let key = self.e.op1(Op::BoxI32, Rep::Val, k);
                    let pos = self.e.op1(Op::BoxI32, Rep::Val, next);
                    self.e.leave(&mut done, [key, v, pos]);
                }
            }
            if self.e.arm(end) {
                let from = self.small(PAST_ARRAY as i32);
                self.e.leave(&mut rest, [from]);
            }
        }
        if let Some([from]) = self.e.join(rest) {
            // The helper reads the state and the position in their slots
            // and writes the position and the variables there.
            (self.e).emit(Op::SlotStore, Rep::None, a as u16 + 1, tv.0, 0, 0);
            (self.e).emit(Op::SlotStore, Rep::None, a as u16 + 3, from.0, 0, 0);
            let imm = a as u32 | (count as u32) << 8;
            let r = self.e.call(Helper::TforNext, imm, &[]);
            let fail = self.e.k64(Rep::I64, crate::jit::ir::ops::HELPER_FAIL_VAL);
            let ok = self.e.cmp(Op::Cmp, Cc::Ne, r, fail);
            let tag = ExitTag::Type as u16;
            (self.e).emit(Op::Guard, Rep::None, tag, ok.0, s.0, u32::MAX);
            let load = |b: &mut Self, r: u8| b.e.emit(Op::SlotLoad, Rep::Val, r as u16, 0, 0, 0);
            let key = load(self, a + TFOR_VARS);
            let value = if count > 1 {
                load(self, a + TFOR_VARS + 1)
            } else {
                key
            };
            let pos = load(self, a + 3);
            self.e.leave(&mut done, [key, value, pos]);
        }
        if let Some([key, value, pos]) = self.e.join(done) {
            self.set_vars(i, key, value);
            self.set(a + 3, pos);
        }
    }

    /// The `ipairs` step: the next index's item in the array part; past
    /// it, or on a nil there, `TforIpairs`, which fails for the interpreter
    /// where `__index` may answer. A nil value ends the loop.
    fn tfor_ipairs(&mut self, i: Instruction) {
        let a = i.a();
        let s = self.state();
        let (tv, pv, cv) = (self.reg(a + 1), self.reg(a + 3), self.reg(a + TFOR_VARS));
        let t = self.e.check_type(tv, TypeSet::TAB, ExitTag::Type, s);
        let mark = self.small(TFOR_IPAIRS);
        self.guard_is(pv, mark, ExitTag::Type, s);
        let c = self.e.check_type(cv, TypeSet::SMALL, ExitTag::Type, s);
        let one = self.e.k32(Rep::I32, 1);
        let tag = ExitTag::Overflow as u16;
        let k = self.e.emit(Op::AddOvf, Rep::I32, tag, c.0, one.0, s.0);
        let key = self.e.op1(Op::BoxI32, Rep::Val, k);
        let n = self.e.load(Field::ASize, t, 0);
        let inside = self.e.cmp(Op::Cmp, Cc::Lo, k, n);
        let mut done = self.e.new_join::<2>();
        let mut rest = self.e.new_join::<0>();
        let scan = self.e.fork_or_leave(inside, false, &mut rest, []);
        if self.e.arm(scan) {
            let arr = self.e.load(Field::Array, t, 0);
            let at = self.e.op1(Op::ZExt32, Rep::I64, k);
            let item = Field::Item as u16;
            let v = (self.e).emit(Op::LoadIdx, Rep::Val, item, arr.0, at.0, u32::MAX);
            let nil = self.e.is_nil(v);
            let (none, hit) = self.e.fork(nil, false, false);
            if self.e.arm(none) {
                self.e.leave(&mut rest, []);
            }
            if self.e.arm(hit) {
                self.e.leave(&mut done, [key, v]);
            }
        }
        if self.e.join(rest).is_some() {
            let v = self.e.helped(Helper::TforIpairs, 0, &[tv, key], s);
            let end = self.e.is_nil(v);
            let nil = self.nil();
            let key = self.e.emit(Op::Select, Rep::Val, 0, end.0, nil.0, key.0);
            self.e.leave(&mut done, [key, v]);
        }
        if let Some([key, value]) = self.e.join(done) {
            self.set_vars(i, key, value);
        }
    }

    /// Any other iterator: `R[a](R[a+1], R[a+4])`, staged above the window
    /// as `tforcall_generic` stages it, its results the variables.
    fn tfor_call(&mut self, i: Instruction) {
        let (a, count) = (i.a(), i.b());
        if !self.can_stage() || count == 0 {
            return self.deopt(ExitTag::Unsupported);
        }
        let vars = a + TFOR_VARS;
        let (f, st, control) = (self.reg(a), self.reg(a + 1), self.reg(vars));
        let known = self.constant_callee(f).unwrap_or(Known::None);
        self.store_shared();
        let mut after = self.cfg.live_in[self.pc as usize + 1];
        for r in vars..vars + count {
            after.remove(r as usize);
        }
        let v = self.staged_call(f, known, &[st, control], count, after);
        if self.e.cur.is_none() {
            return;
        }
        self.reload_shared();
        self.set(vars, v);
        if count > 1 {
            let n = self.e.emit(Op::Result, Rep::I64, 1, v.0, 0, 0);
            let at = self.e.emit(Op::Result, Rep::Ptr, 2, v.0, 0, 0);
            let nil = self.nil();
            for k in 1..count {
                // A word past the results is inside the stack.
                let ki = self.e.k64(Rep::I64, k as u64);
                let item = Field::StackItem as u16;
                let x = (self.e).emit(Op::LoadIdx, Rep::Val, item, at.0, ki.0, u32::MAX);
                let has = self.e.cmp(Op::Cmp, Cc::Gt, n, ki);
                let r = self.e.emit(Op::Select, Rep::Val, 0, has.0, x.0, nil.0);
                self.set(vars + k, r);
            }
        }
    }

    /// `TFORLOOP`: back while the first variable is not nil.
    pub(super) fn tforloop(&mut self, i: Instruction, exit: u32, back: u32) {
        let v = self.reg(i.a() + TFOR_VARS);
        let end = self.e.is_nil(v);
        self.br(end, exit, back);
    }
}
