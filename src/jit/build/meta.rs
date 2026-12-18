//! Metamethod calls. Only `Op::Call` calls Lua: where a site's record says a
//! metamethod ran, the builder forks on the operand that has it and writes
//! the call as the interpreter stages it (`vm::ops::meta::stage_mm`), above
//! the frame's window, which the region's entries check with room for one
//! (`STAGED`). The generic op keeps the other arm.

use super::{Builder, Dep};
use crate::env::MetamethodBits;
use crate::jit::build::cfg::RegSet;
use crate::jit::ir::ops::{Cc, ExitKind, ExitTag, Helper, Op};
use crate::jit::ir::sites::{CallSite, Known};
use crate::jit::ir::types::{Rep, TypeSet};
use crate::jit::ir::{HOME, SHARED, Val};
use crate::vm::frame::HDR;

/// The slots a staged call takes past the window before its callee's entry
/// checks its own: the header and at most three arguments (`__newindex`).
pub(crate) const STAGED: u32 = HDR as u32 + 3;

impl<'gc> Builder<'_, 'gc> {
    /// Whether a call can be staged above the frame's window: the header's
    /// slot and the arguments' have slot numbers.
    pub(super) fn can_stage(&self) -> bool {
        self.proto.max_stack_size as u32 + STAGED <= 255
    }

    /// The metamethod `bit` of `x`, else of `y`, as the interpreter finds
    /// it (`binop_metamethod`), and what a call of it knows: a constant on
    /// the class's dependency where `x` is a table whose class is known to
    /// have a function there; else looked up, a value that is no function
    /// leaving with `Mm` (the interpreter raises, or calls a callable).
    pub(super) fn metamethod(
        &mut self,
        bit: MetamethodBits,
        x: Val,
        y: Val,
        state: Val,
    ) -> (Val, Known) {
        let rec = self.e.fact(x).shape;
        if rec != 0 {
            let rec = rec as u32 - 1;
            let class = self.shapes[rec as usize].mt_cache();
            if let Some(c) = class.filter(|c| !c.is_stale() && !c.is_volatile()) {
                let m = c.mm(bit);
                if let Some(known) = self.function(m) {
                    let at = self.deps.len() as u32;
                    self.depend(Dep::Class(c, bit));
                    self.e.sites.use_deps((at, 1));
                    self.e.sites.use_shape(rec);
                    return (self.konst(m), known);
                }
            }
        }
        self.looked_up(bit, x, y, state)
    }

    /// The metamethod `bit` of `x` or `y` by the helper.
    fn looked_up(&mut self, bit: MetamethodBits, x: Val, y: Val, state: Val) -> (Val, Known) {
        let f = self.e.call(Helper::Mm, bit.bits(), &[x, y]);
        self.e.check_type(f, TypeSet::FUN, ExitTag::Mm, state);
        (f, Known::None)
    }

    /// Call `f` with `args`, staged above the window, for `results` results:
    /// the first, or nil; the others by `Op::Result`. `after` is the registers that outlive the call.
    /// The registers a cell may be open on are in their slots already
    /// (`store_shared`), and are read again where the arms meet
    /// (`reload_shared`): the builder's registers are not an arm's.
    pub(super) fn staged_call(
        &mut self,
        f: Val,
        known: Known,
        args: &[Val],
        results: u8,
        after: RegSet,
    ) -> Val {
        let a = self.proto.max_stack_size;
        let Some(site) = self.e.sites.call(CallSite {
            a,
            b: args.len() as u8 + 1,
            c: 1 + results,
            pc: self.pc,
            known,
        }) else {
            self.e.bail(crate::jit::compile::Bail::TooLarge);
            return Val::NONE;
        };
        let open = self.cfg.open_in[self.pc as usize];
        let entries: Vec<(u32, Val)> = (after.iter())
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
        self.e.g.extra.push(f.0);
        self.e.g.extra.extend(args.iter().map(|v| v.0));
        let n = args.len() as u32 + 1;
        let v = self.e.emit(Op::Call, Rep::Val, site, at, n, fs.0);
        self.lazy_after = true;
        v
    }

    /// Before the fork of an arm that calls: the registers a cell may be
    /// open on go to their slots, for the closures the call may run.
    pub(super) fn store_shared(&mut self) {
        self.store_open(0);
    }

    /// Where the arms met: a register a closure may have assigned is read
    /// from its slot again.
    pub(super) fn reload_shared(&mut self) {
        let open = self.cfg.open_in[self.pc as usize];
        for r in open.meet(&self.cfg.written).iter() {
            let x = self.e.emit(Op::SlotLoad, Rep::Val, r as u16, 0, 0, 0);
            self.set(r as u8, x);
        }
    }

    /// The registers live after the instruction being emitted but `def`,
    /// which it writes.
    pub(super) fn live_after(&self, def: Option<u8>) -> RegSet {
        let mut live = self.cfg.live_in[self.pc as usize + 1];
        if let Some(r) = def {
            live.remove(r as usize);
        }
        live
    }

    /// `R[a] = x op y` at a site whose form says a metamethod `bit` ran, of
    /// the table that was `args[side]`, `args` the operands as written:
    /// that arm calls it, the other is the generic op with `aux`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn arith_mm(
        &mut self,
        a: u8,
        [x, y]: [Val; 2],
        args: [Val; 2],
        side: usize,
        bit: MetamethodBits,
        op: Op,
        aux: u16,
    ) {
        let s = self.state();
        self.store_shared();
        let t = args[side];
        let is = (self.e).emit(Op::IsType, Rep::B1, TypeSet::TAB.bits(), t.0, 0, 0);
        // Cold where the site also ran its own kinds.
        let plain = aux >> crate::jit::ir::arith::SEEN_SHIFT[0] != 0;
        let mut on = self.e.new_join::<1>();
        let (table, other) = self.e.fork(is, plain, false);
        if self.e.arm(table) {
            let tp = self.e.proved(is, true, t, TypeSet::TAB);
            let (px, py) = if side == 0 {
                (tp, args[1])
            } else {
                (args[0], tp)
            };
            let (f, known) = self.metamethod(bit, px, py, s);
            let after = self.live_after(Some(a));
            let v = self.staged_call(f, known, &args, 1, after);
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, [v]);
            }
        }
        if self.e.arm(other) {
            let v = if op == Op::Unm {
                self.e.emit(op, Rep::Val, aux, x.0, s.0, 0)
            } else {
                self.e.emit(op, Rep::Val, aux, x.0, y.0, s.0)
            };
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, [v]);
            }
        }
        if let Some([v]) = self.e.join(on) {
            self.reload_shared();
            self.set(a, v);
        }
    }

    /// `R[a] = x .. y` at a site that saw `__concat`: called where either
    /// operand is a table, as the interpreter asks for it only then.
    pub(super) fn concat_mm(&mut self, a: u8, x: Val, y: Val) {
        let s = self.state();
        self.store_shared();
        let mut on = self.e.new_join::<1>();
        let mut mm = self.e.new_join::<0>();
        let tx = (self.e).emit(Op::IsType, Rep::B1, TypeSet::TAB.bits(), x.0, 0, 0);
        let (xt, xo) = self.e.fork(tx, false, false);
        if self.e.arm(xt) {
            self.e.leave(&mut mm, []);
        }
        if self.e.arm(xo) {
            let ty = (self.e).emit(Op::IsType, Rep::B1, TypeSet::TAB.bits(), y.0, 0, 0);
            let (yt, yo) = self.e.fork(ty, false, false);
            if self.e.arm(yt) {
                self.e.leave(&mut mm, []);
            }
            if self.e.arm(yo) {
                let v = self.e.emit(Op::Concat, Rep::Val, 0, x.0, y.0, s.0);
                if !self.e.cur.is_none() {
                    self.e.leave(&mut on, [v]);
                }
            }
        }
        if self.e.join(mm).is_some() {
            let (f, known) = self.looked_up(MetamethodBits::CONCAT, x, y, s);
            let after = self.live_after(Some(a));
            let v = self.staged_call(f, known, &[x, y], 1, after);
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, [v]);
            }
        }
        if let Some([v]) = self.e.join(on) {
            self.reload_shared();
            self.set(a, v);
        }
    }

    /// `R[a] = #x` at a site that saw `__len`: the function it names is
    /// called; without one, the length as ever.
    pub(super) fn len_mm(&mut self, a: u8, x: Val) {
        let s = self.state();
        self.store_shared();
        let f = self.e.call(Helper::Mm, MetamethodBits::LEN.bits(), &[x, x]);
        let is = (self.e).emit(Op::IsType, Rep::B1, TypeSet::FUN.bits(), f.0, 0, 0);
        let mut on = self.e.new_join::<1>();
        let (has, none) = self.e.fork(is, false, false);
        if self.e.arm(has) {
            let fp = self.e.proved(is, true, f, TypeSet::FUN);
            let after = self.live_after(Some(a));
            let v = self.staged_call(fp, Known::None, &[x, x], 1, after);
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, [v]);
            }
        }
        if self.e.arm(none) {
            let v = self.e.lower(Op::Len, Rep::Val, 0, x.0, s.0, 0);
            if !self.e.cur.is_none() {
                self.e.leave(&mut on, [v]);
            }
        }
        if let Some([v]) = self.e.join(on) {
            self.reload_shared();
            self.set(a, v);
        }
    }

    /// A compare at a site that saw a metamethod, `yes` the bytecode block
    /// it goes to where it holds. `__lt` and `__le` are the left operand's,
    /// a table (the operands swapped for `>` and `>=`); `__eq` is asked of
    /// two tables that are not one. The call's lazy exit is on each
    /// outcome's edge: running the compare again would call again.
    pub(super) fn compare_mm(&mut self, cc: Cc, aux: u16, x: Val, y: Val, yes: u32, no: u32) {
        let s = self.state();
        self.store_shared();
        let (bit, l, r) = match cc {
            Cc::Lt => (MetamethodBits::LT, x, y),
            Cc::Le => (MetamethodBits::LE, x, y),
            Cc::Gt => (MetamethodBits::LT, y, x),
            Cc::Ge => (MetamethodBits::LE, y, x),
            _ => (MetamethodBits::EQ, x, y),
        };
        let eq = bit == MetamethodBits::EQ;
        let mut out = self.e.new_join::<1>();
        let mut generic = self.e.new_join::<0>();
        let tab = TypeSet::TAB.bits();
        let tl = (self.e).emit(Op::IsType, Rep::B1, tab, l.0, 0, 0);
        let mut arm = self.e.fork_or_leave(tl, false, &mut generic, []);
        let mut open = self.e.arm(arm);
        if open && eq {
            let tr = (self.e).emit(Op::IsType, Rep::B1, tab, r.0, 0, 0);
            arm = self.e.fork_or_leave(tr, false, &mut generic, []);
            open = self.e.arm(arm);
            if open {
                let ne = self.e.cmp(Op::Cmp, Cc::Ne, l, r);
                arm = self.e.fork_or_leave(ne, false, &mut generic, []);
                open = self.e.arm(arm);
            }
        }
        if open {
            let lp = self.e.proved(tl, true, l, TypeSet::TAB);
            let f = if eq {
                // No `__eq`: different tables are not equal.
                let f = self.e.call(Helper::Mm, bit.bits(), &[lp, r]);
                let nil = self.e.is_nil(f);
                let (none, has) = self.e.fork(nil, false, false);
                if self.e.arm(none) {
                    let k = self.e.k32(Rep::B1, 0);
                    self.e.leave(&mut out, [k]);
                }
                if self.e.arm(has) {
                    self.e.check_type(f, TypeSet::FUN, ExitTag::Mm, s);
                    Some((f, Known::None))
                } else {
                    None
                }
            } else {
                Some(self.metamethod(bit, lp, r, s))
            };
            if let Some((f, known)) = f {
                let after = self.cfg.live_in[self.pc as usize];
                let v = self.staged_call(f, known, &[l, r], 1, after);
                if !self.e.cur.is_none() {
                    // For the exits' states here; again where the arms meet.
                    self.reload_shared();
                    let t = self.e.emit(Op::Truthy, Rep::B1, 0, v.0, 0, 0);
                    let (holds, fails) = self.e.fork(t, false, false);
                    for (arm, to, k) in [(holds, yes, 1), (fails, no, 0)] {
                        if self.e.arm(arm) {
                            let at = self.state_at(self.flow[to as usize].start);
                            let tag = ExitTag::Lazy as u16;
                            self.e.emit(Op::LazyExit, Rep::None, tag, at.0, 1, 0);
                            let k = self.e.k32(Rep::B1, k);
                            self.e.leave(&mut out, [k]);
                        }
                    }
                }
            }
        }
        self.lazy_after = false;
        if self.e.join(generic).is_some() {
            let c = self.e.emit(Op::Compare, Rep::B1, aux, x.0, y.0, s.0);
            if !self.e.cur.is_none() {
                self.e.leave(&mut out, [c]);
            }
        }
        if let Some([c]) = self.e.join(out) {
            self.reload_shared();
            self.br(c, yes, no);
        }
    }
}
