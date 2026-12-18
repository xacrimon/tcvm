//! To-be-closed variables. The thread's list is kept by helpers
//! (`TbcPush`, `TbcPop`); which variables are pending where a scope ends is
//! known per pc (`Cfg::tbc_in`), so its `CLOSE` or `RETURN` calls each
//! `__close` as a staged call, innermost first. A false value was never
//! listed, and is told by testing it again: the variable is constant.

use super::Builder;
use crate::env::MetamethodBits;
use crate::jit::ir::Val;
use crate::jit::ir::ops::{ExitTag, Helper, Op};
use crate::jit::ir::types::Rep;

impl<'gc> Builder<'_, 'gc> {
    /// `TBC` of `R[r]`, which holds `v`: listed unless false. A value with
    /// no function `__close` leaves at `state` (the interpreter raises, or
    /// takes a callable). The unwinder reads the value from its slot.
    pub(super) fn tbc(&mut self, r: u8, v: Val, state: Val) {
        let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
        let mut on = self.e.new_join::<0>();
        let arm = self.e.fork_or_leave(t, false, &mut on, []);
        if self.e.arm(arm) {
            self.metamethod(MetamethodBits::CLOSE, v, v, state);
            self.e.emit(Op::SlotStore, Rep::None, r as u16, v.0, 0, 0);
            self.e.call(Helper::TbcPush, r as u32, &[]);
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, []);
            }
        }
        self.e.join(on);
    }

    /// Before a `RETURN` of the results up to `top`: no variable is
    /// pending but a false one, or the frame leaves. The call of a
    /// `__close` would be staged above the results, where the window's
    /// check gives no room.
    pub(super) fn none_pending(&mut self) {
        let pending = self.cfg.tbc_in[self.pc as usize];
        for r in pending.iter() {
            let (v, s) = (self.reg(r as u8), self.state());
            let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
            let tag = ExitTag::Leave as u16;
            (self.e).emit(Op::GuardNot, Rep::None, tag, t.0, s.0, u32::MAX);
        }
    }

    /// Close the variables pending from `R[a]` up, before the `CLOSE` or
    /// `RETURN` being emitted closes its cells. Each is looked up before it
    /// leaves the list, so that the interpreter raises for one that cannot
    /// be called; every exit is at the state before the instruction, which
    /// runs again and finds the rest.
    pub(super) fn close_pending(&mut self, a: u8) {
        let pending = self.cfg.tbc_in[self.pc as usize];
        let mut regs: Vec<usize> = pending.iter().filter(|&r| r >= a as usize).collect();
        if regs.is_empty() {
            return;
        }
        if !self.can_stage() {
            return self.deopt(ExitTag::Leave);
        }
        regs.reverse();
        for r in regs {
            let s = self.state_at(self.pc);
            let v = self.reg(r as u8);
            self.store_shared();
            let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
            let mut on = self.e.new_join::<0>();
            let arm = self.e.fork_or_leave(t, false, &mut on, []);
            if self.e.arm(arm) {
                let (f, known) = self.metamethod(MetamethodBits::CLOSE, v, v, s);
                self.e.call(Helper::TbcPop, r as u32, &[]);
                let after = self.live(self.pc);
                self.staged_call(f, known, &[v], 0, after);
                if !self.e.cur.is_none() {
                    self.reload_shared();
                    let again = self.state_at(self.pc);
                    let tag = ExitTag::Lazy as u16;
                    self.e.emit(Op::LazyExit, Rep::None, tag, again.0, 0, 0);
                    self.e.leave(&mut on, []);
                }
            }
            if self.e.join(on).is_none() {
                break;
            }
            self.reload_shared();
        }
        (self.lazy_after, self.state) = (false, Val::NONE);
    }
}
