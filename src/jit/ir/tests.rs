//! The emitter on hand-built graphs.

use std::cell::{RefCell, RefMut};

use super::emit::Emitter;
use super::ops::{Cc, ExitKind, ExitTag, Heaps, Op};
use super::table::{Key, NONE, Snap, Table};
use super::types::{Rep, TypeSet};
use super::verify::verify;
use super::{Block, BlockFlags, HOME, Inst, Loop, SHARED, Val};
use crate::jit::compile::Bail;

/// An emitter with its entry block open, behind a cell so that calls nest.
struct T {
    e: RefCell<Emitter>,
    /// An empty frame state at pc 0.
    fs: Val,
}

fn start(lowered: bool) -> T {
    let mut e = Emitter::default();
    e.reset(lowered);
    let b = e.new_block();
    assert!(e.begin(b, Loop::NONE, 0, BlockFlags::empty()));
    let fs = e.frame_state(0, ExitKind::Before, Val::NONE, &[]);
    T {
        e: RefCell::new(e),
        fs,
    }
}

impl T {
    fn e(&self) -> RefMut<'_, Emitter> {
        self.e.borrow_mut()
    }

    fn emit(&self, op: Op, rep: Rep, aux: u16, a: Val, b: Val, c: Val) -> Val {
        self.e().emit(op, rep, aux, a.0, b.0, c.0)
    }

    fn op1(&self, op: Op, rep: Rep, a: Val) -> Val {
        self.e().op1(op, rep, a)
    }

    fn i32(&self, op: Op, a: Val, b: Val) -> Val {
        self.e().op2(op, Rep::I32, a, b)
    }

    fn f64(&self, op: Op, a: Val, b: Val) -> Val {
        self.e().op2(op, Rep::F64, a, b)
    }

    fn cmp(&self, op: Op, cc: Cc, a: Val, b: Val) -> Val {
        self.e().cmp(op, cc, a, b)
    }

    fn k(&self, n: i32) -> Val {
        self.e().k32(Rep::I32, n as u32)
    }

    fn kf(&self, x: f64) -> Val {
        self.e().kf64(x)
    }

    fn slot(&self, r: u16) -> Val {
        self.emit(Op::SlotLoad, Rep::Val, r, Val(0), Val(0), Val(0))
    }

    fn check(&self, v: Val, set: TypeSet, tag: ExitTag) -> Val {
        self.e().check_type(v, set, tag, self.fs)
    }

    /// Register `r` as a checked small integer.
    fn small(&self, r: u16) -> Val {
        self.check(self.slot(r), TypeSet::SMALL, ExitTag::Type)
    }

    /// An op that leaves to the frame state, which is its last operand.
    fn exiting(&self, op: Op, rep: Rep, tag: ExitTag, a: Val, b: Val) -> Val {
        self.emit(op, rep, tag as u16, a, b, self.fs)
    }

    fn is_type(&self, v: Val, set: TypeSet) -> Val {
        self.emit(Op::IsType, Rep::B1, set.bits(), v, Val(0), Val(0))
    }

    fn states(&self, pc: u32, kind: ExitKind, entries: &[(u32, Val)]) -> Val {
        self.e().frame_state(pc, kind, Val::NONE, entries)
    }

    fn inst(&self, v: Val) -> Inst {
        *self.e().g.inst(v)
    }

    fn op(&self, v: Val) -> Op {
        self.inst(v).op
    }

    fn ki(&self, v: Val) -> Option<i64> {
        self.e().ki(v)
    }

    fn set(&self, v: Val) -> TypeSet {
        self.e().fact(v).set
    }

    fn known(&self, v: Val) -> Option<bool> {
        self.e().known(v)
    }

    fn len(&self) -> usize {
        self.e().g.insts.len()
    }

    fn block(&self, b: Block) {
        assert!(self.e().begin(b, Loop::NONE, 0, BlockFlags::empty()));
    }

    /// Branch on `c` to two new blocks, which are to meet in a third.
    fn diamond(&self, c: Val) -> [Block; 3] {
        let mut e = self.e();
        let b = [e.new_block(), e.new_block(), e.new_block()];
        e.br(c, b[0], b[1]);
        b
    }

    fn jump(&self, to: Block) {
        self.e().jump(to)
    }

    /// Return nothing.
    fn ret(&self) {
        let mut e = self.e();
        let nil = e.k64(Rep::Val, crate::env::value::NIL);
        let zero = e.k64(Rep::I64, 0);
        let base = e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        e.emit(Op::Ret, Rep::None, 0, nil.0, zero.0, base.0);
    }

    /// End the graph and verify it.
    fn done(&self) -> String {
        self.ret();
        let e = self.e();
        if let Err(why) = verify(&e.g, e.lowered) {
            panic!("{why}\n{}", e.g.print());
        }
        e.g.print()
    }
}

#[test]
fn integer_rules() {
    use Op::*;
    let t = start(false);
    let (x, y) = (t.small(0), t.small(1));
    assert_eq!(t.i32(Add, t.k(2), t.k(3)), t.k(5));
    assert_eq!(t.i32(Add, x, t.k(0)), x);
    assert_eq!(t.i32(Add, t.k(0), x), x);
    assert_eq!(t.i32(Sub, x, x), t.k(0));
    assert_eq!(t.i32(Mul, x, t.k(1)), x);
    assert_eq!(t.i32(Mul, x, t.k(0)), t.k(0));
    assert_eq!(t.i32(And, x, t.k(-1)), x);
    assert_eq!(t.i32(Or, x, t.k(-1)), t.k(-1));
    assert_eq!(t.i32(And, x, x), x);
    assert_eq!(t.i32(Shl, x, t.k(32)), x);
    // Commutative operands are ordered, so either order is one value.
    let sum = t.i32(Add, x, y);
    assert_eq!(t.op(sum), Add);
    assert_eq!(t.i32(Add, y, x), sum);
    assert_eq!(t.i32(Mul, x, t.k(2)), t.i32(Add, x, x));
    let not = t.i32(Xor, x, t.k(-1));
    assert_eq!(t.op(not), Not);
    assert_eq!(t.op1(Not, Rep::I32, not), x);
    let neg = t.i32(Mul, x, t.k(-1));
    assert_eq!(t.op(neg), Neg);
    assert_eq!(t.i32(Add, y, neg), t.i32(Sub, y, x));
    // x - 3 is x + -3, and (x + -3) + 5 is x + 2.
    let d = t.i32(Sub, x, t.k(3));
    assert_eq!(d, t.i32(Add, x, t.k(-3)));
    assert_eq!(t.i32(Add, d, t.k(5)), t.i32(Add, x, t.k(2)));
    // Shifts fold with the machine's count; a division that would trap stays.
    assert_eq!(t.i32(Shl, t.k(1), t.k(33)), t.k(2));
    assert_eq!(t.i32(Shr, t.k(-1), t.k(31)), t.k(1));
    assert_eq!(t.i32(Sar, t.k(-1), t.k(31)), t.k(-1));
    assert_eq!(t.op(t.i32(SDiv, t.k(i32::MIN), t.k(-1))), SDiv);
    assert_eq!(t.op(t.i32(SDiv, x, t.k(0))), SDiv);
    assert_eq!(t.i32(SDiv, t.k(-7), t.k(2)), t.k(-3));
    assert_eq!(t.i32(UDiv, t.k(-1), t.k(2)), t.k(i32::MAX));
    // 64-bit: a multiply by a power of two is a shift.
    let w = t.op1(SExt32, Rep::I64, x);
    let k8 = t.e().k64(Rep::I64, 8);
    let sh = t.e().op2(Mul, Rep::I64, w, k8);
    assert_eq!((t.op(sh), t.ki(Val(t.inst(sh).b))), (Shl, Some(3)));
    assert_eq!(t.op1(Trunc32, Rep::I32, w), x);
    // Compares: constants go right, equal operands decide.
    let c = t.cmp(Cmp, Cc::Lt, t.k(4), x);
    let i = t.inst(c);
    assert_eq!(
        (Cc::of(i.aux), Val(i.a), t.ki(Val(i.b))),
        (Cc::Gt, x, Some(4))
    );
    assert_eq!(t.known(t.cmp(Cmp, Cc::Le, x, x)), Some(true));
    assert_eq!(t.known(t.cmp(Cmp, Cc::Lo, t.k(1), t.k(-1))), Some(true));
    assert_eq!(t.known(t.cmp(Cmp, Cc::Lt, t.k(1), t.k(-1))), Some(false));
    t.done();
}

#[test]
fn checked_and_floor_rules() {
    use Op::*;
    let t = start(false);
    let x = t.small(0);
    let ovf = |op, a, b| t.exiting(op, Rep::I32, ExitTag::Overflow, a, b);
    assert_eq!(t.op(ovf(AddOvf, t.k(i32::MAX), t.k(1))), AddOvf);
    assert_eq!(ovf(AddOvf, t.k(1), t.k(2)), t.k(3));
    assert_eq!(ovf(MulOvf, x, t.k(1)), x);
    // A dominated identical checked op is the first one, whatever its exit.
    let s = ovf(AddOvf, x, t.k(1));
    let other = t.states(1, ExitKind::Before, &[]);
    assert_eq!(
        t.emit(AddOvf, Rep::I32, ExitTag::Overflow as u16, x, t.k(1), other),
        s
    );
    let floor = |op, a, b| t.ki(t.exiting(op, Rep::I32, ExitTag::Raises, t.k(a), t.k(b)));
    assert_eq!(floor(DivFloor, -7, 2), Some(-4));
    assert_eq!(floor(DivFloor, 7, -2), Some(-4));
    assert_eq!(floor(DivFloor, -7, -2), Some(3));
    assert_eq!(floor(DivFloor, 6, -2), Some(-3));
    assert_eq!(floor(ModFloor, -7, 2), Some(1));
    assert_eq!(floor(ModFloor, 7, -2), Some(-1));
    assert_eq!(floor(ModFloor, -7, -2), Some(-1));
    assert_eq!(floor(ModFloor, 6, -2), Some(0));
    assert_eq!(floor(DivFloor, 1, 0), None);
    assert_eq!(floor(DivFloor, i32::MIN, -1), None);
    let q = t.exiting(DivFloor, Rep::I32, ExitTag::Raises, x, t.k(8));
    let r = t.exiting(ModFloor, Rep::I32, ExitTag::Raises, x, t.k(8));
    assert_eq!((t.op(q), t.op(r)), (Sar, And));
    assert_eq!(
        t.op(t.exiting(DivFloor, Rep::I32, ExitTag::Raises, x, t.k(-1))),
        NegOvf
    );
    t.done();
}

#[test]
fn float_and_boxing_rules() {
    use Op::*;
    let t = start(false);
    let slot0 = t.slot(0);
    let x = t.check(slot0, TypeSet::SMALL, ExitTag::Type);
    let v = t.slot(1);
    let f = t.check(v, TypeSet::FLOAT, ExitTag::Type);
    assert_eq!(t.inst(f).rep, Rep::F64);
    assert_eq!(t.f64(FMul, f, t.kf(2.0)), t.f64(FAdd, f, f));
    assert_eq!(t.f64(FDiv, f, t.kf(2.0)), t.f64(FMul, f, t.kf(0.5)));
    assert_eq!(t.op(t.f64(FDiv, f, t.kf(3.0))), FDiv);
    // No NaN is made at compile time.
    assert_eq!(t.op(t.f64(FDiv, t.kf(0.0), t.kf(0.0))), FDiv);
    assert_eq!(t.f64(FAdd, t.kf(2.0), t.kf(0.5)), t.kf(2.5));
    let neg = t.op1(FNeg, Rep::F64, f);
    assert_eq!(t.op1(FNeg, Rep::F64, neg), f);
    assert_eq!(t.op1(FAbs, Rep::F64, neg), t.op1(FAbs, Rep::F64, f));
    let xf = t.op1(IToF, Rep::F64, x);
    assert_eq!(t.op1(FFloor, Rep::F64, xf), xf);
    // A small integer against an integral float compares as integers.
    let i = t.inst(t.cmp(FCmp, Cc::Lt, t.kf(2.0), xf));
    assert_eq!(
        (i.op, Cc::of(i.aux), Val(i.a), t.ki(Val(i.b))),
        (Cmp, Cc::Gt, x, Some(2))
    );
    assert_eq!(t.op(t.cmp(FCmp, Cc::Lt, xf, t.kf(0.5))), FCmp);
    // Boxes cancel; a box of what was unboxed is the value.
    assert_eq!(t.op1(BoxF64, Rep::Val, f), v);
    assert_eq!(t.op1(BoxI32, Rep::Val, x), slot0);
    let twice = t.i32(Add, x, x);
    let boxed = t.op1(BoxI32, Rep::Val, twice);
    assert_eq!((t.op(boxed), t.set(boxed)), (BoxI32, TypeSet::SMALL));
    assert_eq!(t.check(boxed, TypeSet::SMALL, ExitTag::Type), twice);
    let seven = t.op1(BoxI32, Rep::Val, t.k(7));
    assert_eq!(t.inst(seven).k64(), crate::env::Value::small(7).to_raw());
    assert_eq!(t.set(seven), TypeSet::SMALL);
    assert_eq!(t.op1(UnboxI64, Rep::I64, seven), t.e().k64(Rep::I64, 7));
    assert_eq!(t.set(t.op1(BoxF64, Rep::Val, t.kf(1.5))), TypeSet::FLOAT);
    let aux = TypeSet::NUM.bits() | (ExitTag::Type as u16) << TypeSet::BITS;
    assert_eq!(
        t.emit(ToF64, Rep::F64, aux, boxed, t.fs, Val(0)),
        t.op1(IToF, Rep::F64, twice)
    );
    assert_eq!(t.emit(ToF64, Rep::F64, aux, v, t.fs, Val(0)), f);
    t.done();
}

#[test]
fn numbering_follows_dominance() {
    use Op::*;
    let t = start(false);
    let (x, y) = (t.small(0), t.small(1));
    let above = t.i32(Sub, x, y);
    let [left, right, join] = t.diamond(t.cmp(Cmp, Cc::Lt, x, y));
    t.block(left);
    let in_left = t.i32(Add, x, y);
    assert_eq!(t.i32(Add, x, y), in_left);
    assert_eq!(t.i32(Sub, x, y), above);
    t.jump(join);
    t.block(right);
    let in_right = t.i32(Add, x, y);
    assert_ne!(in_right, in_left);
    t.jump(join);
    t.block(join);
    let p = t.e().param(Rep::I32, None, &[in_left, in_right]);
    let in_join = t.i32(Add, x, y);
    assert!(in_join != in_left && in_join != in_right);
    assert_eq!(t.i32(Sub, x, y), above);
    assert_eq!(t.op(t.i32(Add, p, x)), Add);
    t.done();
}

#[test]
#[should_panic(expected = "out of place")]
fn parameters_come_first() {
    let t = start(false);
    let x = t.small(0);
    let [left, right, join] = t.diamond(t.cmp(Op::Cmp, Cc::Lt, x, t.k(0)));
    t.block(left);
    t.jump(join);
    t.block(right);
    t.jump(join);
    t.block(join);
    t.i32(Op::Add, x, t.k(1));
    t.e().param(Rep::I32, None, &[x, x]);
}

#[test]
fn type_facts() {
    let t = start(false);
    let v = t.slot(0);
    let is_tab = t.is_type(v, TypeSet::TAB);
    assert_eq!(t.op(is_tab), Op::IsType);
    let [yes, no, join] = t.diamond(is_tab);
    t.block(yes);
    // Typed by the branch: the pointer is good from here on only.
    assert_eq!((t.set(v), t.known(is_tab)), (TypeSet::TAB, Some(true)));
    // The pointer is of what the branch proved, which is made once.
    let p = t.check(v, TypeSet::TAB, ExitTag::Type);
    let proved = Val(t.inst(p).a);
    assert_eq!((t.op(p), t.op(proved)), (Op::UnboxPtr, Op::Proved));
    assert_eq!(
        (t.inst(proved).a, t.inst(proved).c, t.inst(proved).aux),
        (is_tab.0, v.0, TypeSet::TAB.bits())
    );
    assert_eq!(t.set(proved), TypeSet::TAB);
    let n = t.len();
    assert_eq!(t.check(v, TypeSet::TAB, ExitTag::Type), p);
    assert_eq!(t.len(), n);
    assert_eq!(
        t.emit(Op::BoxPtr, Rep::Val, TypeSet::TAB.bits(), p, Val(0), Val(0)),
        v
    );
    t.jump(join);
    t.block(no);
    assert_eq!(
        (t.set(v), t.known(is_tab)),
        (TypeSet::ANY - TypeSet::TAB, Some(false))
    );
    // A check, then a second one, which is the first; the fact holds after.
    let n = t.check(v, TypeSet::SMALL, ExitTag::Type);
    assert_eq!(t.op(n), Op::CheckType);
    assert_eq!(t.check(v, TypeSet::SMALL, ExitTag::Arg), n);
    assert_eq!(t.set(v), TypeSet::SMALL);
    assert_eq!(t.known(t.is_type(v, TypeSet::NUM)), Some(true));
    assert_eq!(t.known(t.is_type(v, TypeSet::STR)), Some(false));
    let before = t.len();
    assert_eq!(t.check(v, TypeSet::NUM, ExitTag::Type), v);
    assert_eq!(t.len(), before);
    t.jump(join);
    t.block(join);
    // What both arms know, and no more.
    assert_eq!(
        (t.set(v), t.known(is_tab)),
        (TypeSet::TAB | TypeSet::SMALL, None)
    );
    let again = t.check(v, TypeSet::SMALL, ExitTag::Type);
    assert!(again != n && t.op(again) == Op::CheckType);
    t.done();
}

#[test]
fn guards_and_known_conditions() {
    let t = start(false);
    let (x, y) = (t.small(0), t.small(1));
    let c = t.cmp(Op::Cmp, Cc::Lo, x, y);
    let guard = |op, pass: Val| {
        let rep = if pass.is_none() { Rep::None } else { Rep::I32 };
        t.emit(op, rep, ExitTag::Bounds as u16, c, t.fs, pass)
    };
    // The checked index is the guard's result; an equal guard is that one.
    let checked = guard(Op::Guard, x);
    assert!(checked != x && t.op(checked) == Op::Guard);
    assert_eq!(guard(Op::Guard, x), checked);
    // Without a result, a guard on a known condition is nothing.
    let before = t.len();
    guard(Op::Guard, Val::NONE);
    assert_eq!(t.len(), before);
    // One that always leaves stays.
    guard(Op::GuardNot, Val::NONE);
    assert_eq!(t.len(), before + 1);
    assert_eq!(t.emit(Op::Select, Rep::I32, 0, c, x, y), x);
    // A branch on it is a jump: the other arm gets no edge and never opens.
    let [taken, dead, _] = t.diamond(c);
    assert_eq!(t.op(Val(t.len() as u32 - 1)), Op::Jump);
    assert!(!t.e().begin(dead, Loop::NONE, 0, BlockFlags::empty()));
    t.block(taken);
    t.done();
}

#[test]
fn loop_parameters_and_frame_states() {
    let t = start(false);
    let n = t.small(0);
    let zero = t.k(0);
    let (head, body, exit, lp) = {
        let mut e = t.e();
        let (head, body, exit) = (e.new_block(), e.new_block(), e.new_block());
        e.jump(head);
        let lp = e.new_loop(head, Loop::NONE, Heaps::empty(), t.fs);
        assert!(e.begin(head, lp, 1, BlockFlags::LOOP_HEADER));
        (head, body, exit, lp)
    };
    let i = t.e().param(Rep::I32, None, &[zero]);
    let more = t.cmp(Op::Cmp, Cc::Lt, i, n);
    t.e().br(more, body, exit);
    assert!(t.e().begin(body, lp, 0, BlockFlags::empty()));
    let boxed = t.op1(Op::BoxI32, Rep::Val, i);
    let entries = [(HOME, t.slot(0)), (2, boxed)];
    let state = t.states(4, ExitKind::Before, &entries);
    // An equal state is the same one and leaves nothing behind.
    let extra = t.e().g.extra.len();
    assert_eq!(t.states(4, ExitKind::Before, &entries), state);
    assert_eq!(t.e().g.extra.len(), extra);
    assert_ne!(t.states(4, ExitKind::After, &entries), state);
    let next = t.emit(
        Op::AddOvf,
        Rep::I32,
        ExitTag::Overflow as u16,
        i,
        t.k(1),
        state,
    );
    let k = t.e().next_pred(head);
    t.e().set_input(i, k, next);
    t.jump(head);
    t.block(exit);
    // The loop's value leaves through a parameter of the exit block.
    let out = t.e().param(Rep::I32, None, &[i]);
    t.op1(Op::BoxI32, Rep::Val, out);
    assert_eq!(
        t.done(),
        "\
b0:
  v0 = framestate.before pc0
  v1: val = slotload r0
  v2: i32 = checktype.small!type v1 v0
  v3: i32 = k32 0
  v4 = jump b1
b1: <- b0 b2 l0 header
  v5: i32 = param v3 v12
  v6: b1 = cmp.lt v5 v2
  v7 = br v6 b2 b3
b2: <- b1 l0
  v8: val = boxi32 v5
  v9 = framestate.before pc4 r0=*v1 r2=v5
  v10 = framestate.after pc4 r0=*v1 r2=v5
  v11: i32 = k32 1
  v12: i32 = addovf!overflow v5 v11 v9
  v13 = jump b1
b3: <- b1
  v14: i32 = param v5
  v15: val = boxi32 v14
  v16: val = k64 0xfffffffe00000000
  v17: i64 = k64 0x0
  v18: ptr = base
  v19 = ret v16 v17 v18
"
    );
}

#[test]
fn memory() {
    use super::fields::Field;
    let t = start(false);
    let table = |r| t.check(t.slot(r), TypeSet::TAB, ExitTag::Type);
    let (a, b) = (table(0), table(1));
    let load = |f: Field, base: Val, k: u32| {
        let rep = Field::info(f as u16).rep;
        t.emit(Op::Load, rep, f as u16, base, Val::NONE, Val(k))
    };
    let store = |f: Field, base: Val, v: Val, k: u32| {
        t.emit(Op::Store, Rep::None, f as u16, base, v, Val(k))
    };
    // A load again is the load; a slot is read once.
    let x = load(Field::Inline, a, 0);
    assert_eq!(load(Field::Inline, a, 0), x);
    assert_eq!(t.slot(0), t.slot(0));
    // A store to another slot leaves it, one to the same slot of any table
    // does not, and the stored value is what a load there gives.
    let seven = t.op1(Op::BoxI32, Rep::Val, t.k(7));
    store(Field::Inline, b, seven, 1);
    assert_eq!(load(Field::Inline, a, 0), x);
    assert_eq!(load(Field::Inline, b, 1), seven);
    store(Field::Inline, b, seven, 0);
    assert_ne!(load(Field::Inline, a, 0), x);
    // A store of what is there is nothing.
    let n = t.len();
    store(Field::Inline, b, seven, 0);
    assert_eq!(t.len(), n);
    // Heaps are apart: a named store leaves the array's size.
    let size = load(Field::ASize, a, 0);
    store(Field::Inline, a, seven, 2);
    assert_eq!(load(Field::ASize, a, 0), size);
    // What a slot holds is what was stored there, until a branch's arms
    // disagree.
    t.emit(Op::SlotStore, Rep::None, 3, seven, Val(0), Val(0));
    assert_eq!(t.slot(3), seven);
    assert!(t.e().slot_holds(3, seven));
    let [left, right, join] = t.diamond(t.cmp(Op::Cmp, Cc::Lt, t.small(4), t.k(0)));
    t.block(left);
    t.emit(Op::SlotStore, Rep::None, 3, x, Val(0), Val(0));
    t.jump(join);
    t.block(right);
    t.jump(join);
    t.block(join);
    assert!(!t.e().slot_holds(3, seven));
    assert_eq!(load(Field::Inline, b, 1), seven);
    t.done();
}

#[test]
fn snapshot_table() {
    let mut t = Table::default();
    let (a, b, c) = (Key::reg(0), Key::reg(1), Key::fact(7));
    t.start(&[]);
    t.set(a, 1);
    t.set(c, 5);
    let root = t.seal();
    t.start(&[root]);
    t.set(a, 2);
    t.set(b, 9);
    let left = t.seal();
    t.start(&[root]);
    assert_eq!((t.get(a), t.get(b), t.get(c)), (1, NONE, 5));
    t.set(b, 9);
    t.set(c, 6);
    let right = t.seal();
    // At the join the ancestor's values stand, and each changed key lists
    // what the predecessors hold.
    t.start(&[left, right]);
    assert_eq!((t.get(a), t.get(b), t.get(c)), (1, NONE, 5));
    let mut seen: Vec<(Key, Vec<u32>)> = (0..t.merges())
        .map(|i| (t.merge(i).0, t.merge(i).1.to_vec()))
        .collect();
    seen.sort_by_key(|(k, _)| (k.is_fact(), k.index()));
    assert_eq!(seen, [(a, vec![2, 1]), (b, vec![9, 9]), (c, vec![5, 6])]);
    assert_eq!((t.pred_value(a, 0), t.pred_value(a, 1)), (2, 1));
    t.set(b, 9);
    let join = t.seal();
    t.start(&[left]);
    assert_eq!((t.get(a), t.get(b), t.get(c)), (2, 9, 5));
    t.start(&[join]);
    assert_eq!((t.get(a), t.get(b), t.get(c)), (1, 9, 5));
    t.start(&[Snap::ROOT]);
    assert_eq!((t.get(a), t.get(b), t.get(c)), (NONE, NONE, NONE));
}

#[test]
fn verifier_rejects() {
    let t = start(false);
    let x = t.small(0);
    let s = t.i32(Op::Add, x, x);
    t.done();
    let mut e = t.e();
    // A use that is not before its user.
    e.g.insts[s.idx()].b = s.0;
    assert!(
        verify(&e.g, false)
            .unwrap_err()
            .contains("does not dominate")
    );
    e.g.insts[s.idx()].b = x.0;
    // An operand of the wrong representation.
    e.g.insts[s.idx()].b = t.fs.0;
    assert!(verify(&e.g, false).unwrap_err().contains("breaks its form"));
    e.g.insts[s.idx()].b = x.0;
    // A high-level op where only low-level ones may be.
    assert!(verify(&e.g, true).unwrap_err().contains("high-level"));
    drop(e);
    // An unbox that nothing justifies.
    let t = start(false);
    t.op1(Op::UnboxPtr, Rep::Ptr, t.slot(0));
    t.ret();
    let e = t.e();
    assert!(verify(&e.g, false).unwrap_err().contains("unchecked unbox"));
    drop(e);
    // What a branch proved, outside the branch, and in its other arm.
    for wrong in [0, 1] {
        let t = start(false);
        let v = t.slot(0);
        let is_tab = t.is_type(v, TypeSet::TAB);
        if wrong == 0 {
            t.e().proved(is_tab, true, v, TypeSet::TAB);
        }
        let [yes, no, join] = t.diamond(is_tab);
        t.block(yes);
        t.jump(join);
        t.block(no);
        if wrong == 1 {
            t.e().proved(is_tab, true, v, TypeSet::TAB);
        }
        t.jump(join);
        t.block(join);
        t.ret();
        let e = t.e();
        assert!(
            verify(&e.g, false)
                .unwrap_err()
                .contains("not under the branch")
        );
    }
}

#[test]
fn proved_values() {
    let not_tab = TypeSet::ANY - TypeSet::TAB;
    let t = start(false);
    let v = t.slot(0);
    // The false arm of a test for everything but a table: a table.
    let other = t.is_type(v, not_tab);
    let [yes, no, join] = t.diamond(other);
    t.block(yes);
    t.jump(join);
    t.block(no);
    let p = t.check(v, TypeSet::TAB, ExitTag::Type);
    let proved = t.inst(Val(t.inst(p).a));
    assert_eq!((t.op(p), proved.op), (Op::UnboxPtr, Op::Proved));
    assert_eq!(proved.aux, TypeSet::TAB.bits() | super::ops::SET_ARM);
    t.jump(join);
    t.block(join);
    // Each arm of a second test proves it; past their join nothing names
    // one branch, and the check is made again.
    let is_tab = t.is_type(v, TypeSet::TAB);
    let [yes, no, join] = t.diamond(is_tab);
    t.block(yes);
    t.jump(join);
    t.block(no);
    t.check(v, TypeSet::TAB, ExitTag::Type);
    t.jump(join);
    t.block(join);
    assert_eq!(t.set(v), TypeSet::TAB);
    let again = t.check(v, TypeSet::TAB, ExitTag::Type);
    assert_eq!(t.op(again), Op::CheckType);
    t.done();
    // A constant condition is a folded branch's: the value as something
    // else types it, here its own definition.
    let t = start(false);
    let x = t.op1(Op::BoxI32, Rep::Val, t.i32(Op::Add, t.small(0), t.k(1)));
    let yes = t.e().k32(Rep::B1, 1);
    assert_eq!(t.e().proved(yes, true, x, TypeSet::SMALL), x);
    t.done();
}

#[test]
fn arms_and_joins() {
    use super::fields::Field;
    let t = start(false);
    let (x, y) = (t.small(0), t.small(1));
    let table = t.check(t.slot(2), TypeSet::TAB, ExitTag::Type);
    let load = |k: u32| {
        t.emit(
            Op::Load,
            Rep::Val,
            Field::Inline as u16,
            table,
            Val::NONE,
            Val(k),
        )
    };
    let (kept, lost) = (load(0), load(1));
    let c = t.cmp(Op::Cmp, Cc::Lt, x, y);
    // Two arms: one value they agree on, one they do not; a store in one.
    let mut e = t.e();
    let mut join = e.new_join::<2>();
    let (yes, no) = e.fork(c, false, true);
    assert!(e.arm(yes));
    let a = e.op2(Op::Add, Rep::I32, x, y);
    e.leave(&mut join, [x, a]);
    assert!(e.arm(no));
    let seven = e.k32(Rep::I32, 7);
    let boxed = e.op1(Op::BoxI32, Rep::Val, seven);
    e.emit(
        Op::Store,
        Rep::None,
        Field::Inline as u16,
        table.0,
        boxed.0,
        1,
    );
    e.leave(&mut join, [x, y]);
    let [same, differ] = e.join(join).expect("both arms came");
    drop(e);
    assert_eq!(same, x);
    assert_eq!(t.op(differ), Op::Param);
    assert_eq!(t.e().g.inputs(differ), [a.0, y.0]);
    // What both arms left of memory stays; what one wrote does not.
    assert_eq!(load(0), kept);
    assert_ne!(load(1), lost);
    // An arm that leaves the region brings nothing, and a known condition
    // leaves an arm nothing reaches.
    let mut e = t.e();
    let mut join = e.new_join::<1>();
    let (yes, no) = e.fork(c, true, false);
    assert!(e.arm(yes));
    e.emit(Op::Deopt, Rep::None, ExitTag::Type as u16, t.fs.0, 0, 0);
    assert!(e.arm(no));
    e.leave(&mut join, [y]);
    assert_eq!(e.join(join), Some([y]));
    let never = e.k32(Rep::B1, 0);
    let mut join = e.new_join::<1>();
    let cold = e.fork_or_leave(never, true, &mut join, [x]);
    assert!(!e.arm(cold));
    assert_eq!(e.join(join), Some([x]));
    drop(e);
    // `unless` over them: the cold arm, then on.
    let n = t.e().g.blocks.len();
    let c = t.cmp(Op::Cmp, Cc::Gt, x, y);
    t.e().unless(c, |e| {
        e.emit(Op::Deopt, Rep::None, ExitTag::Type as u16, t.fs.0, 0, 0);
    });
    assert_eq!(t.e().g.blocks.len(), n + 2);
    t.done();
}

#[test]
fn loops_of_their_own() {
    use super::fields::Field;
    let t = start(false);
    let n = t.small(0);
    let table = t.check(t.slot(1), TypeSet::TAB, ExitTag::Type);
    let load = |f: Field| {
        let rep = Field::info(f as u16).rep;
        t.emit(Op::Load, rep, f as u16, table, Val::NONE, Val(0))
    };
    let (size, named) = (load(Field::ASize), load(Field::Inline));
    let zero = t.k(0);
    let one = t.k(1);
    // Count to `n`, leaving two ways for one join: at the end, and early.
    let mut e = t.e();
    let mut out = e.new_join::<1>();
    let (lp, [i]) = e.loop_open(Heaps::FIELD, t.fs, [zero]);
    assert_eq!(e.g.op(i), Op::Param);
    let more = e.cmp(Op::Cmp, Cc::Lt, i, n);
    let body = e.fork_or_leave(more, false, &mut out, [i]);
    assert!(e.arm(body));
    let early = e.cmp(Op::Cmp, Cc::Eq, i, one);
    let (stop, on) = e.fork(early, true, false);
    assert!(e.arm(stop));
    e.leave(&mut out, [i]);
    assert!(e.arm(on));
    let next = e.op2(Op::Add, Rep::I32, i, one);
    e.loop_back(lp, [next]);
    // The loop's value leaves through a parameter, kept though its inputs
    // are one value: the loop-closed form.
    let [last] = e.join(out).expect("the exits came");
    drop(e);
    assert!(last != i && t.op(last) == Op::Param);
    assert_eq!(t.e().g.inputs(last), [i.0, i.0]);
    assert_eq!(t.e().g.inputs(i), [zero.0, next.0]);
    // What the loop was said to write is unknown past its header; the
    // rest stands.
    assert_eq!(load(Field::ASize), size);
    assert_ne!(load(Field::Inline), named);
    t.op1(Op::BoxI32, Rep::Val, last);
    t.done();
}

/// The slots a call's state names keep what they hold, but for a shared
/// one's, which the callee may have assigned through a cell.
#[test]
fn shared_slots_are_read_again_behind_a_call() {
    let t = start(true);
    let (x, y) = (t.slot(0), t.slot(1));
    let state = t.states(3, ExitKind::Before, &[(HOME, x), (1 | SHARED, y)]);
    let (n, w) = {
        let mut e = t.e();
        (e.k64(Rep::I64, 0), e.k64(Rep::I64, 8))
    };
    t.emit(Op::CallLevel, Rep::Val, 4, n, w, state);
    assert_eq!(t.slot(0), x);
    let again = t.slot(1);
    assert_ne!(again, y);
    assert!(t.e().slot_holds(1, again) && !t.e().slot_holds(1, y));
    t.done();
    // Only a call's state says so: an exit has nothing to make of it.
    let t = start(true);
    let state = t.states(3, ExitKind::Before, &[(SHARED, t.slot(0))]);
    let c = t.k(1);
    let c = t.cmp(Op::Cmp, Cc::Eq, c, t.op1(Op::Trunc32, Rep::I32, t.slot(1)));
    t.emit(Op::Guard, Rep::None, 0, c, state, Val::NONE);
    t.ret();
    let e = t.e();
    assert!(verify(&e.g, true).unwrap_err().contains("a call's state"));
}

/// `NewClosure`: each upvalue stored by what it is, the closure itself where
/// `aux` says, and compared while the prototype compares.
#[test]
fn closures_are_made_and_filled() {
    let make = |aux: u16| {
        let t = start(true);
        let v = t.slot(0);
        let base = t.emit(Op::Base, Rep::Ptr, 0, Val(0), Val(0), Val(0));
        let f = {
            let mut e = t.e();
            let p = e.k64(Rep::I64, 64);
            let cell = e.load(super::fields::Field::ThreadStack, base, 0);
            let at = e.g.extra.len() as u32;
            e.g.extra.extend([p.0, v.0, cell.0]);
            e.lower(Op::NewClosure, Rep::Val, aux, at, 3, 0)
        };
        assert_eq!(t.set(f), TypeSet::FUN);
        let stores: Vec<(u16, u32, bool)> = (t.e().g.insts.iter())
            .filter(|i| i.op == Op::Store)
            .map(|i| (i.aux, i.c, i.b == f.0))
            .collect();
        let helpers = (t.e().g.insts.iter())
            .filter(|i| i.op == Op::CallHelper)
            .count();
        t.done();
        (stores, helpers)
    };
    let (val, cell) = (
        super::fields::Field::Upval as u16,
        super::fields::Field::UpvalCell as u16,
    );
    let plain = vec![(val, 0, false), (cell, 1, false)];
    assert_eq!(make(0), (plain.clone(), 1));
    assert_eq!(make(super::ops::COMPARED), (plain, 2));
    let own = vec![(val, 0, false), (val, 1, true), (cell, 2, false)];
    assert_eq!(make(2), (own, 1));
}

#[test]
fn table_columns() {
    use super::ops::{FactOf, Mem, OPS};
    let facts: Vec<(&str, FactOf)> = (OPS.iter())
        .filter(|o| o.fact != FactOf::Rep)
        .map(|o| (o.name, o.fact))
        .collect();
    assert_eq!(
        facts,
        [
            ("K64", FactOf::Konst),
            ("KObj", FactOf::AuxSet),
            ("Load", FactOf::Field),
            ("LoadIdx", FactOf::Field),
            ("Select", FactOf::JoinBC),
            ("BoxI32", FactOf::Set(TypeSet::SMALL)),
            ("BoxF64", FactOf::Set(TypeSet::FLOAT)),
            ("BoxPtr", FactOf::AuxSet),
            ("UnboxPtr", FactOf::HeapA),
            ("Guard", FactOf::PassC),
            ("GuardNot", FactOf::PassC),
            ("Proved", FactOf::MeetC),
            ("CallHelper", FactOf::Helper),
            ("CheckType", FactOf::AuxSet),
            ("BoxI64", FactOf::Set(TypeSet::INT)),
            ("NewTable", FactOf::Set(TypeSet::TAB)),
            ("NewClosure", FactOf::Set(TypeSet::FUN)),
            ("Arith", FactOf::Leaves),
            ("Unm", FactOf::Leaves),
            ("Concat", FactOf::Set(TypeSet::STR)),
            ("Len", FactOf::Set(TypeSet::INT)),
        ]
    );
    let mem: Vec<(&str, Mem)> = (OPS.iter())
        .filter(|o| o.mem != Mem::No)
        .map(|o| (o.name, o.mem))
        .collect();
    assert_eq!(
        mem,
        [
            ("Load", Mem::Load),
            ("Store", Mem::Store),
            ("LoadIdx", Mem::LoadIdx),
            ("StoreIdx", Mem::StoreIdx),
            ("SlotLoad", Mem::SlotLoad),
            ("SlotStore", Mem::SlotStore),
        ]
    );
    // The ops a copy has an arm of its own for.
    let own: Vec<&str> = (OPS.iter())
        .filter(|o| !o.flags.contains(super::ops::Flags::PLAIN))
        .map(|o| o.name)
        .collect();
    assert_eq!(
        own,
        [
            "FrameState",
            "Param",
            "Jump",
            "Br",
            "CallHelper",
            "Call",
            "CallEntry",
            "CallDirect",
            "CallLevel",
            "TailCall",
            "TailEntry",
            "TailDirect",
            "Result",
            "NewClosure",
            "Arith",
            "Unm",
            "Compare",
            "SetIndex",
            "ForLimit",
            "ForSkip",
            "ForMore"
        ]
    );
    let tab: Vec<&str> = (super::ops::HELPERS.iter())
        .filter(|h| h.fact != TypeSet::ANY)
        .map(|h| h.name)
        .collect();
    assert_eq!(
        tab,
        [
            "ArithCoerce",
            "Unm",
            "BNot",
            "Len",
            "Concat",
            "NewClosure",
            "BoxInt",
            "NewTable",
            "RawLen"
        ]
    );
}

/// How many instructions of `op` the graph has.
fn count(t: &T, op: Op) -> usize {
    t.e().g.insts.iter().filter(|i| i.op == op).count()
}

/// The unit ops with no blocks, each as the sequence its rule gives in a
/// low-level graph.
#[test]
fn unit_ops_lower_in_line() {
    use Op::*;
    let t = start(true);
    let tag = ExitTag::Type as u16;
    let none = Val(0);
    let x = t.check(t.slot(0), TypeSet::FLOAT, ExitTag::Type);
    let y = t.check(t.slot(1), TypeSet::FLOAT, ExitTag::Type);
    // An exact conversion: the conversion, checked by converting back.
    let i = t.emit(FToIExact, Rep::I32, tag, x, t.fs, none);
    let (g, n) = (t.inst(i), t.inst(Val(t.inst(i).c)));
    assert_eq!((g.op, g.rep, n.op, n.a), (Guard, Rep::I32, FToI, x.0));
    let same = t.inst(Val(g.a));
    assert_eq!((same.op, t.op(Val(same.a)), same.b), (FCmp, IToF, x.0));
    // To 64 bits, also below 2^63.
    let l = t.emit(FToLExact, Rep::I64, tag, y, t.fs, none);
    let both = t.inst(Val(t.inst(l).a));
    assert_eq!(
        (t.op(l), both.op, t.op(Val(t.inst(l).c))),
        (Guard, And, FToL)
    );
    let below = t.inst(Val(both.b));
    assert_eq!(
        (below.op, t.e().kf(Val(below.b))),
        (FCmp, Some(2f64.powi(63)))
    );
    // A 64-bit integer that is its low half extended.
    let l = Val(t.inst(l).c);
    let narrow = t.emit(LToI, Rep::I32, tag, l, t.fs, none);
    let (g, low) = (t.inst(narrow), t.inst(Val(t.inst(narrow).c)));
    assert_eq!((g.op, low.op, low.a), (Guard, Trunc32, l.0));
    let fits = t.inst(Val(g.a));
    assert_eq!((fits.op, t.op(Val(fits.a)), fits.b), (Cmp, SExt32, l.0));
    // The absolute value: the minimum leaves, the rest is a select.
    let s = t.small(2);
    let abs = t.emit(AbsOvf, Rep::I32, ExitTag::Overflow as u16, s, t.fs, none);
    let sel = t.inst(abs);
    assert_eq!(
        (sel.op, t.op(Val(sel.b)), t.op(Val(sel.c))),
        (Select, Neg, Guard)
    );
    // Float floor division and modulo.
    let q = t.f64(FIDiv, x, y);
    assert_eq!((t.op(q), t.op(Val(t.inst(q).a))), (FFloor, FDiv));
    let m = t.f64(FMod, x, y);
    let call = t.inst(m);
    assert_eq!(
        (call.op, call.aux),
        (CallHelper, super::ops::Helper::FMod as u16)
    );
    // Lua's shifts: each way where its count is in range, else zero; the
    // `I32` form over the 64-bit one, leaving where the result is wider.
    let by = t.small(3);
    let (shl, shr) = (count(&t, Shl), count(&t, Shr));
    let wide = t.emit(LuaShl, Rep::I64, tag, l, l, Val::NONE);
    let (outer, inner) = (t.inst(wide), t.inst(Val(t.inst(wide).c)));
    assert_eq!(
        (outer.op, t.op(Val(outer.b)), inner.op),
        (Select, Shl, Select)
    );
    assert_eq!((t.op(Val(inner.b)), t.ki(Val(inner.c))), (Shr, Some(0)));
    let right = t.emit(LuaShr, Rep::I64, tag, l, l, Val::NONE);
    assert_eq!(t.op(Val(t.inst(right).b)), Shr);
    let small = t.emit(LuaShl, Rep::I32, tag, s, by, t.fs);
    assert_eq!((t.op(small), t.inst(small).rep), (Guard, Rep::I32));
    assert_eq!((count(&t, Shl) - shl, count(&t, Shr) - shr), (3, 3));
    // A table from its template, and the collector's check.
    let template = t.e().k64(Rep::I64, 0x1000);
    let table = t.op1(NewTable, Rep::Val, template);
    assert_eq!((t.op(table), t.set(table)), (CallHelper, TypeSet::TAB));
    let check = t.emit(GcCheck, Rep::None, ExitTag::Gc as u16, t.fs, none, none);
    let below = t.inst(Val(t.inst(check).a));
    assert_eq!(
        (t.op(check), below.op, t.op(Val(below.a))),
        (Guard, Cmp, Load)
    );
    // A boxed integer's payload.
    let big = t.check(t.slot(4), TypeSet::BIGINT, ExitTag::Type);
    assert_eq!(t.op(big), UnboxPtr);
    let boxed = t.emit(BoxPtr, Rep::Val, TypeSet::BIGINT.bits(), big, none, none);
    let payload = t.op1(UnboxI64, Rep::I64, boxed);
    let load = t.inst(payload);
    assert_eq!(
        (load.op, load.aux),
        (Load, super::fields::Field::BoxedInt as u16)
    );
    t.done();
}

/// The unit ops that take arms, through `lower`.
#[test]
fn unit_ops_rewrite() {
    use Op::*;
    let lower =
        |t: &T, op: Op, rep: Rep, aux: u16, a: Val, b: Val| t.e().lower(op, rep, aux, a.0, b.0, 0);
    let none = Val(0);
    // The barrier: the header's test, and the helper in a cold arm.
    let t = start(true);
    let table = t.check(t.slot(0), TypeSet::TAB, ExitTag::Type);
    lower(&t, Barrier, Rep::None, 0, table, none);
    assert_eq!((count(&t, Br), count(&t, CallHelper)), (1, 1));
    t.done();
    // A 64-bit integer boxed: small where it fits, else the helper.
    let t = start(true);
    let x = t.check(t.slot(0), TypeSet::FLOAT, ExitTag::Type);
    let l = t.op1(FToL, Rep::I64, x);
    let boxed = lower(&t, BoxI64, Rep::Val, 0, l, none);
    let ins = t.e().g.inputs(boxed).to_vec();
    let ins: Vec<Op> = ins.iter().map(|&v| t.op(Val(v))).collect();
    assert_eq!((t.op(boxed), ins), (Param, vec![BoxI32, CallHelper]));
    assert_eq!(t.set(boxed), TypeSet::INT);
    // An integer unboxed: each kind in its arm, read as what the branch
    // proved.
    let (brs, proved) = (count(&t, Br), count(&t, Proved));
    let wide = lower(&t, UnboxI64, Rep::I64, 0, boxed, none);
    let ins = t.e().g.inputs(wide).to_vec();
    let ins: Vec<Op> = ins.iter().map(|&v| t.op(Val(v))).collect();
    assert_eq!((t.op(wide), ins), (Param, vec![SExt32, Load]));
    assert_eq!((count(&t, Br) - brs, count(&t, Proved) - proved), (1, 2));
    // A number as a float: an arm per kind, the last one untested.
    let float = t.op1(BoxF64, Rep::Val, x);
    let which = t.cmp(FCmp, Cc::Lt, x, x);
    let v = t.emit(Select, Rep::Val, 0, which, boxed, float);
    assert_eq!(t.set(v), TypeSet::NUM);
    let (brs, proved) = (count(&t, Br), count(&t, Proved));
    let aux = TypeSet::NUM.bits() | (ExitTag::Type as u16) << TypeSet::BITS;
    let f = lower(&t, ToF64, Rep::F64, aux, v, t.fs);
    let ins = t.e().g.inputs(f).to_vec();
    let ins: Vec<Op> = ins.iter().map(|&v| t.op(Val(v))).collect();
    assert_eq!((t.op(f), ins), (Param, vec![UnboxF64, IToF, LToF]));
    assert_eq!((count(&t, Br) - brs, count(&t, Proved) - proved), (2, 3));
    assert_eq!(count(&t, Deopt), 0);
    t.done();
    // Only the kinds the set takes, and a last arm that leaves for a value
    // the fact still allows outside it.
    let t = start(true);
    let v = t.slot(0);
    let ints = TypeSet::INT.bits() | (ExitTag::Type as u16) << TypeSet::BITS;
    let f = lower(&t, ToF64, Rep::F64, ints, v, t.fs);
    assert_eq!(t.e().g.inputs(f).len(), 2);
    assert_eq!((count(&t, Br), count(&t, Deopt)), (2, 1));
    t.done();
}

/// A repeat of a barrier or of the collector's check, with no allocation
/// between, is the first one.
#[test]
fn barriers_and_checks_repeat() {
    use Op::*;
    let t = start(false);
    let table = t.check(t.slot(0), TypeSet::TAB, ExitTag::Type);
    let (heap, number) = (t.slot(1), t.op1(BoxI32, Rep::Val, t.small(2)));
    t.e().barrier(table, number);
    assert_eq!(count(&t, Barrier), 0);
    t.e().barrier(table, heap);
    t.e().barrier(table, heap);
    assert_eq!(count(&t, Barrier), 1);
    let check = |t: &T| t.emit(GcCheck, Rep::None, ExitTag::Gc as u16, t.fs, Val(0), Val(0));
    check(&t);
    check(&t);
    assert_eq!(count(&t, GcCheck), 1);
    let template = t.e().k64(Rep::I64, 0x1000);
    t.op1(NewTable, Rep::Val, template);
    t.e().barrier(table, heap);
    check(&t);
    assert_eq!((count(&t, Barrier), count(&t, GcCheck)), (2, 2));
    t.done();
}

#[test]
#[should_panic(expected = "high-level")]
fn a_rewrite_is_not_a_rule() {
    let t = start(true);
    let table = t.check(t.slot(0), TypeSet::TAB, ExitTag::Type);
    t.emit(Op::Barrier, Rep::None, 0, table, Val(0), Val(0));
}

/// An array access through its rewrite: the table and key checks, the
/// bounds guard, the load, and the cold arm a nil takes, whose class is
/// read as what its branch proved.
#[test]
fn index_rewrite() {
    let t = start(true);
    let (recv, key) = (t.slot(0), t.slot(1));
    let v = (t.e()).lower(
        Op::GetIndex,
        Rep::Val,
        super::access::ARRAY,
        recv.0,
        key.0,
        t.fs.0,
    );
    assert_eq!(t.op(v), Op::LoadIdx);
    let e = t.e();
    let has = |op: Op| e.g.insts.iter().filter(|i| i.op == op).count();
    assert_eq!((has(Op::Br), has(Op::Proved), has(Op::GetIndex)), (2, 1, 0));
    assert!(e.g.blocks.len() > 1 && e.cur != Block(0));
    drop(e);
    t.done();
}

#[test]
#[should_panic(expected = "high-level")]
fn emit_runs_no_rewrite() {
    let t = start(true);
    let (recv, key) = (t.slot(0), t.slot(1));
    t.emit(
        Op::GetIndex,
        Rep::Val,
        super::access::ARRAY,
        recv,
        key,
        t.fs,
    );
}

#[test]
#[should_panic(expected = "breaks its form")]
fn operand_representations_are_checked() {
    let t = start(false);
    t.i32(Op::Add, t.small(0), t.kf(1.0));
}

#[test]
#[should_panic(expected = "high-level")]
fn low_level_graphs_take_no_high_level_ops() {
    let t = start(true);
    t.op1(Op::UnboxI64, Rep::I64, t.slot(0));
}

#[test]
fn a_bail_is_sticky() {
    let t = start(false);
    let x = t.small(0);
    t.e().bail(Bail::TooLarge);
    t.e().bail(Bail::Useless);
    let n = t.len();
    t.i32(Op::Add, x, x);
    assert_eq!((t.len(), t.e().bail), (n, Some(Bail::TooLarge)));
}

mod fields {
    use super::super::sites::{Case, FieldSite, Form};
    use super::super::types::{Fact, FactFlags};
    use super::*;
    use crate::env::shape::Kind;
    use crate::env::table::SlotLoc;
    use crate::env::value::Value;
    use crate::jit::layout::T_INLINE;

    fn inline(k: u32) -> SlotLoc {
        SlotLoc::from_raw(T_INLINE as u32 + 8 * k)
    }

    fn case(shape: u64, form: Form) -> Case {
        Case {
            shape,
            rec: 0,
            form,
            classed: false,
            loc: inline(0),
            kind: Kind::ANY,
            expect: 0,
            ty: crate::jit::ir::sites::SlotType::ANY,
            to: 0,
            to_rec: 0,
            walk: crate::jit::ir::sites::Walk::NONE,
        }
    }

    fn site(t: &T, cases: &[Case]) -> u16 {
        let mut all = [case(0, Form::Helper); 4];
        all[..cases.len()].copy_from_slice(cases);
        // Every shape unstable, a class read at run time.
        for c in &mut all[..cases.len()] {
            c.rec = t.e().sites.shapes.len() as u32;
            c.to_rec = c.rec;
            t.e().sites.shapes.push(crate::jit::ir::sites::ShapeRec {
                word: c.shape,
                stable: false,
                class: if c.classed { 0x9000 } else { 0 },
                volatile: true,
                has: crate::env::MetamethodBits::empty(),
                dep: 0,
            });
        }
        let s = FieldSite {
            key: 0,
            n: cases.len() as u8,
            cases: all,
            string: crate::jit::ir::sites::Walk::NONE,
            constant: crate::jit::ir::sites::Walk::NONE,
            pinned: false,
            result: Fact::ANY,
            call: false,
        };
        t.e().sites.field(s).unwrap()
    }

    fn get(t: &T, site: u16, recv: Val) -> Val {
        (t.e()).lower(Op::GetField, Rep::Val, site, recv.0, t.fs.0, 0)
    }

    fn set(t: &T, site: u16, recv: Val, v: Val) {
        (t.e()).lower(Op::SetField, Rep::None, site, recv.0, v.0, t.fs.0);
    }

    fn inputs(t: &T, v: Val) -> Vec<Op> {
        let ins = t.e().g.inputs(v).to_vec();
        ins.iter().map(|&x| t.op(Val(x))).collect()
    }

    /// The op of the table an access went through.
    fn base(t: &T, load: Val) -> Op {
        t.op(Val(t.inst(load).a))
    }

    #[test]
    fn loads() {
        use Op::*;
        // One shape: straight-line, the slot read through the shape guard.
        let t = start(true);
        let recv = t.slot(0);
        let v = get(&t, site(&t, &[case(0x100, Form::Own)]), recv);
        assert_eq!((t.op(v), base(&t, v)), (Load, Guard));
        assert_eq!(t.inst(Val(t.inst(v).a)).aux, ExitTag::Shape as u16);
        assert_eq!((count(&t, Br), t.e().g.blocks.len()), (0, 1));
        assert_eq!(t.e().sites.kept, [0x100]);
        // The same table again: no second guard, the same base, and the
        // slot's load is the first one.
        let guards = count(&t, Guard);
        let again = get(&t, site(&t, &[case(0x100, Form::Own)]), recv);
        assert_eq!((again, count(&t, Guard)), (v, guards));
        t.done();
        // Under a class a nil goes to the helper, in a cold arm.
        let t = start(true);
        let own = Case {
            classed: true,
            ..case(0x100, Form::Own)
        };
        let v = get(&t, site(&t, &[own]), t.slot(0));
        assert_eq!((t.op(v), inputs(&t, v)), (Param, vec![Load, CallHelper]));
        assert_eq!(count(&t, Br), 1);
        t.done();
        // A key the shape lacks: nil, or under a class what the helper finds.
        let t = start(true);
        let v = get(&t, site(&t, &[case(0x100, Form::Absent)]), t.slot(0));
        assert_eq!(t.inst(v).k64(), crate::env::value::NIL);
        let classed = Case {
            classed: true,
            ..case(0x200, Form::Absent)
        };
        let v = get(&t, site(&t, &[classed]), t.slot(1));
        assert_eq!((t.op(v), count(&t, Br)), (CallHelper, 0));
        t.done();
    }

    #[test]
    fn several_shapes() {
        use Op::*;
        // Two shapes: an arm, read as what its branch proved, then the
        // last under the guard that leaves for a third.
        let t = start(true);
        let spilled = Case {
            loc: SlotLoc::from_raw(1 << 31 | 16),
            ..case(0x200, Form::Own)
        };
        let v = get(&t, site(&t, &[case(0x100, Form::Own), spilled]), t.slot(0));
        assert_eq!((t.op(v), inputs(&t, v)), (Param, vec![Load, Load]));
        let ins = t.e().g.inputs(v).to_vec();
        assert_eq!(base(&t, Val(ins[0])), Proved);
        // The spilled slot is read from the spill array, read through the guard.
        let spill = Val(t.inst(Val(ins[1])).a);
        assert_eq!((t.op(spill), base(&t, spill)), (Load, Guard));
        assert_eq!((count(&t, Br), count(&t, Proved)), (1, 1));
        assert_eq!(t.e().sites.kept, [0x100, 0x200]);
        t.done();
        // No case: the helper, for any receiver.
        let t = start(true);
        let v = get(&t, site(&t, &[]), t.slot(0));
        assert_eq!(
            (t.op(v), count(&t, Load), count(&t, Br)),
            (CallHelper, 0, 0)
        );
        assert!(t.e().sites.kept.is_empty());
        t.done();
        // A receiver that is no table takes the helper too.
        let t = start(true);
        let s = t.small(0);
        let boxed = t.op1(BoxI32, Rep::Val, s);
        let v = get(&t, site(&t, &[case(0x100, Form::Own)]), boxed);
        assert_eq!(t.op(v), CallHelper);
        t.done();
    }

    /// The compares of an upper word against a kind's arc.
    fn arcs(t: &T) -> usize {
        let e = t.e();
        let arc = |i: &&Inst| i.op == Op::Cmp && matches!(Cc::of(i.aux), Cc::Ls | Cc::Hi);
        e.g.insts.iter().filter(arc).count()
    }

    #[test]
    fn stores() {
        use Op::*;
        // A slot that takes anything: the barrier and the store, which a
        // load then reads.
        let t = start(true);
        let (recv, v) = (t.slot(0), t.slot(1));
        let own = site(&t, &[case(0x100, Form::Own)]);
        set(&t, own, recv, v);
        assert_eq!((count(&t, Store), arcs(&t), count(&t, Br)), (1, 0, 1));
        assert_eq!(get(&t, own, recv), v);
        t.done();
        // A kind: one compare of the upper word, none for a value known
        // to fit (which is no heap object: no barrier either).
        let t = start(true);
        let ints = Case {
            kind: Kind::NONE.widened(Value::small(3)),
            ..case(0x100, Form::Own)
        };
        let recv = t.slot(0);
        let before = count(&t, Guard);
        set(&t, site(&t, &[ints]), recv, t.slot(1));
        assert_eq!((arcs(&t), count(&t, Br)), (1, 1));
        assert!(count(&t, Guard) > before);
        let s = t.small(2);
        let small = t.op1(BoxI32, Rep::Val, s);
        let before = count(&t, Guard);
        set(&t, site(&t, &[ints]), recv, small);
        assert_eq!((arcs(&t), count(&t, Br), count(&t, Guard)), (1, 1, before));
        t.done();
        // A slot tracking a shape: a table is tested for it, in an arm of
        // the kind's compare unless the value is known to be one.
        let t = start(true);
        let tracking = Case {
            expect: 0x300,
            ..ints
        };
        let recv = t.slot(0);
        set(&t, site(&t, &[tracking]), recv, t.slot(1));
        // The kind's arm, and the barrier's.
        assert_eq!((arcs(&t), count(&t, Br)), (1, 2));
        let table = t.slot(2);
        t.check(table, TypeSet::TAB, ExitTag::Type);
        set(&t, site(&t, &[tracking]), recv, table);
        assert_eq!((arcs(&t), count(&t, Br)), (1, 3));
        // The tracked shape is not one the region keeps.
        assert_eq!(t.e().sites.kept, [0x100]);
        t.done();
        // Under a class read at run time, `__newindex` is looked for where
        // the slot is nil: that arm, and the barrier's.
        let t = start(true);
        let classed = Case {
            classed: true,
            ..case(0x100, Form::Own)
        };
        set(&t, site(&t, &[classed]), t.slot(0), t.slot(1));
        assert_eq!((count(&t, Br), count(&t, Store)), (2, 1));
        t.done();
    }

    #[test]
    fn transitions() {
        use Op::*;
        let add = Case {
            to: 0x200,
            ..case(0x100, Form::Transition)
        };
        // The value, then the shape; a nil skips both.
        let t = start(true);
        let recv = t.slot(0);
        set(&t, site(&t, &[add]), recv, t.slot(1));
        // The nil's arm, and the barrier's.
        assert_eq!((count(&t, Br), count(&t, Store)), (2, 2));
        assert_eq!(t.e().sites.kept, [0x100, 0x200]);
        t.done();
        let t = start(true);
        let recv = t.slot(0);
        let s = t.small(1);
        let v = t.op1(BoxI32, Rep::Val, s);
        set(&t, site(&t, &[add]), recv, v);
        assert_eq!((count(&t, Br), count(&t, Store)), (0, 2));
        // The table is of the new shape from here: its next access tests
        // nothing.
        let guards = count(&t, Guard);
        let next = Case {
            loc: inline(1),
            to: 0x300,
            ..case(0x200, Form::Transition)
        };
        set(&t, site(&t, &[next]), recv, v);
        assert_eq!((count(&t, Guard), count(&t, Store)), (guards, 4));
        t.done();
    }

    /// A receiver whose type is not final leaves the op as it is.
    #[test]
    fn pending_receivers_wait() {
        let t = start(false);
        let first = t.slot(0);
        let head = {
            let mut e = t.e();
            let head = e.new_block();
            e.jump(head);
            let lp = e.new_loop(head, Loop::NONE, Heaps::ALL, t.fs);
            assert!(e.begin(head, lp, 1, BlockFlags::LOOP_HEADER));
            head
        };
        let pending = Fact {
            set: TypeSet::ANY,
            flags: FactFlags::PENDING,
            shape: 0,
        };
        let recv = t.e().param(Rep::Val, Some(pending), &[first]);
        let v = get(&t, site(&t, &[case(0x100, Form::Own)]), recv);
        assert_eq!((t.op(v), t.e().g.blocks.len()), (Op::GetField, 2));
        let k = t.e().next_pred(head);
        t.e().set_input(recv, k, v);
        t.jump(head);
    }
}

mod lengths_and_loops {
    use super::super::forloop::kind_of;
    use super::super::types::{Fact, FactFlags};
    use super::*;
    use crate::env::value::Value;
    use crate::jit::build::Spec;

    fn inputs(t: &T, v: Val) -> Vec<Op> {
        let ins = t.e().g.inputs(v).to_vec();
        ins.iter().map(|&x| t.op(Val(x))).collect()
    }

    fn len(t: &T, v: Val) -> Val {
        t.e().lower(Op::Len, Rep::Val, 0, v.0, t.fs.0, 0)
    }

    #[test]
    fn concat_is_its_helper() {
        let t = start(true);
        let v = t.emit(Op::Concat, Rep::Val, 0, t.slot(0), t.slot(1), t.fs);
        assert_eq!((t.op(v), t.set(v)), (Op::CallHelper, TypeSet::STR));
        assert_eq!(count(&t, Op::Guard), 1);
        t.done();
    }

    #[test]
    fn lengths() {
        use Op::*;
        // A string: one load.
        let t = start(true);
        let s = t.slot(0);
        t.check(s, TypeSet::STR, ExitTag::Type);
        let n = len(&t, s);
        assert_eq!(
            (t.op(n), count(&t, Br), count(&t, CallHelper)),
            (BoxI32, 0, 0)
        );
        t.done();
        // A table: the class's test, then the hint's six branches, their
        // indices and the hash part read as what the branches proved; the
        // search where the hint does not name the border.
        let t = start(true);
        let table = t.slot(0);
        t.check(table, TypeSet::TAB, ExitTag::Type);
        let n = len(&t, table);
        let lengths = vec![BoxI32, BoxI32, BoxI32, CallHelper];
        assert_eq!((t.op(n), inputs(&t, n)), (Param, lengths));
        assert_eq!((count(&t, Br), count(&t, Proved)), (7, 4));
        assert_eq!((count(&t, LoadIdx), count(&t, CallHelper)), (2, 1));
        t.done();
        // Anything: a string, a table, or the helper's.
        let t = start(true);
        let n = len(&t, t.slot(0));
        assert_eq!(
            (t.op(n), inputs(&t, n)),
            (Param, vec![BoxI32, Param, CallHelper])
        );
        assert_eq!((count(&t, Br), count(&t, CallHelper)), (9, 2));
        assert_eq!(t.set(n), TypeSet::INT);
        t.done();
    }

    fn small(t: &T, k: i32) -> Val {
        t.e().k64(Rep::Val, Value::small(k).to_raw())
    }

    /// The four preparation ops of start `x`, limit `n` and step `s`.
    fn prep(t: &T, kind: Spec, x: Val, n: Val, s: Val) -> [Val; 4] {
        let aux = kind as u16;
        let three = |op: Op, rep: Rep| {
            let mut e = t.e();
            let at = e.g.extra.len() as u32;
            e.g.extra.extend([x.0, n.0, s.0]);
            e.emit(op, rep, aux, at, 3, t.fs.0)
        };
        [
            t.emit(Op::ForStart, Rep::Val, aux, x, s, t.fs),
            t.emit(Op::ForStep, Rep::Val, aux, x, s, t.fs),
            three(Op::ForLimit, Rep::Val),
            three(Op::ForSkip, Rep::B1),
        ]
    }

    #[test]
    fn loop_kinds() {
        use Spec::{F64, I32};
        assert_eq!(kind_of(Some(I32), Some(I32), F64), I32);
        assert_eq!(kind_of(Some(I32), Some(F64), I32), F64);
        assert_eq!(kind_of(Some(F64), Some(I32), I32), F64);
        assert_eq!(kind_of(None, Some(I32), F64), F64);
        assert_eq!(kind_of(Some(F64), None, I32), I32);
    }

    #[test]
    fn loop_preparation() {
        use Op::*;
        // An integer loop by a constant 1: the limit is the last value and
        // one compare says whether it runs.
        let t = start(true);
        let [x, s, last, skip] = prep(&t, Spec::I32, t.slot(0), t.slot(1), small(&t, 1));
        assert_eq!((t.set(x), t.op(skip)), (TypeSet::SMALL, Cmp));
        assert_eq!(
            (t.inst(s).k64(), count(&t, SDiv), count(&t, Select)),
            (Value::small(1).to_raw(), 0, 0)
        );
        assert_eq!(t.set(last), TypeSet::SMALL);
        t.done();
        // By a step not known: it is checked not zero, the last value
        // computed, the side chosen.
        let t = start(true);
        let [_, s, last, skip] = prep(&t, Spec::I32, t.slot(0), t.slot(1), t.slot(2));
        assert_eq!(
            (t.set(s), t.op(last), t.op(skip)),
            (TypeSet::SMALL, BoxI32, Select)
        );
        assert_eq!(count(&t, SDiv), 1);
        let slow = |i: &&Inst| i.op == Guard && i.aux == ExitTag::Raises as u16;
        assert_eq!(t.e().g.insts.iter().filter(slow).count(), 1);
        t.done();
        // A float loop: what is known a small integer converts, the rest
        // is checked a float.
        let t = start(true);
        let [x, s, limit, skip] = prep(&t, Spec::F64, t.slot(0), t.slot(1), small(&t, 1));
        assert_eq!(
            (t.set(x), t.set(limit), t.op(skip)),
            (TypeSet::FLOAT, TypeSet::FLOAT, FCmp)
        );
        // The constant step is the float it converts to.
        assert_eq!((t.set(s), count(&t, IToF)), (TypeSet::FLOAT, 0));
        t.done();
        // The values decide where they can: a float start makes a float
        // loop of an integer speculation.
        let t = start(true);
        let f = t.check(t.slot(0), TypeSet::FLOAT, ExitTag::Type);
        let start_ = t.op1(BoxF64, Rep::Val, f);
        let [x, ..] = prep(&t, Spec::I32, start_, t.slot(1), small(&t, 2));
        assert_eq!(x, start_);
        t.done();
    }

    /// `ForMore` of counter `i`, last value or limit `n` and step `s`, then
    /// `ForNext`.
    fn step(t: &T, kind: Spec, i: Val, n: Val, s: Val) -> [Val; 2] {
        let aux = kind as u16;
        let more = {
            let mut e = t.e();
            let at = e.g.extra.len() as u32;
            e.g.extra.extend([i.0, n.0, s.0]);
            e.emit(Op::ForMore, Rep::B1, aux, at, 3, t.fs.0)
        };
        [more, t.emit(Op::ForNext, Rep::Val, aux, i, s, Val(0))]
    }

    #[test]
    fn loop_steps() {
        use Op::*;
        // A region entered at the loop's body: nothing types the three, so
        // each is checked as the speculated kind, once.
        let t = start(true);
        let [more, next] = step(&t, Spec::I32, t.slot(0), t.slot(1), t.slot(2));
        assert_eq!(
            (t.op(more), t.set(next), count(&t, Guard)),
            (Cmp, TypeSet::SMALL, 3)
        );
        assert_eq!(count(&t, Add), 1);
        t.done();
        // The step's kind is the loop's, whatever is speculated: a float
        // loop steps once, for the test and for the next value.
        let t = start(true);
        let f = |r: u16| {
            let x = t.check(t.slot(r), TypeSet::FLOAT, ExitTag::Type);
            t.op1(BoxF64, Rep::Val, x)
        };
        let [more, next] = step(&t, Spec::I32, f(0), f(1), f(2));
        assert_eq!((t.op(more), t.set(next)), (Select, TypeSet::FLOAT));
        assert_eq!((count(&t, FAdd), count(&t, Guard)), (1, 3));
        t.done();
    }

    /// Operands whose type is not final leave the ops as they are.
    #[test]
    fn pending_loops_wait() {
        let t = start(false);
        let first = t.slot(0);
        let head = {
            let mut e = t.e();
            let head = e.new_block();
            e.jump(head);
            let lp = e.new_loop(head, Loop::NONE, Heaps::ALL, t.fs);
            assert!(e.begin(head, lp, 1, BlockFlags::LOOP_HEADER));
            head
        };
        let pending = Fact {
            set: TypeSet::ANY,
            flags: FactFlags::PENDING,
            shape: 0,
        };
        let x = t.e().param(Rep::Val, Some(pending), &[first]);
        let ops = prep(&t, Spec::I32, x, t.slot(1), small(&t, 1));
        let got = ops.map(|v| t.op(v));
        assert_eq!(got, [Op::ForStart, Op::ForStep, Op::ForLimit, Op::ForSkip]);
        assert!(t.e().fact(ops[0]).pending());
        let k = t.e().next_pred(head);
        t.e().set_input(x, k, ops[0]);
        t.jump(head);
    }
}

mod arithmetic {
    use super::super::analyse::Analysis;
    use super::super::arith::{self, BIG, FLOAT, MM, OVERFLOWED, SEEN_SHIFT, SMALL, STR, STRINGS};
    use super::super::copy::Copy;
    use super::super::types::{Fact, FactFlags};
    use super::*;
    use crate::instruction::ArithKind as K;

    fn aux(kind: K, a: u8, b: u8) -> u16 {
        kind as u16 | (a as u16) << SEEN_SHIFT[0] | (b as u16) << SEEN_SHIFT[1]
    }

    fn arith(t: &T, aux: u16, a: Val, b: Val) -> Val {
        t.e().lower(Op::Arith, Rep::Val, aux, a.0, b.0, t.fs.0)
    }

    /// Register `r` as a value known a small integer or a float.
    fn number(t: &T, r: u16) -> Val {
        let (s, f) = (small(t, r), float(t, r + 8));
        let c = t.cmp(Op::Cmp, Cc::Eq, t.slot(r + 4), t.slot(r + 5));
        let v = t.emit(Op::Select, Rep::Val, 0, c, s, f);
        assert_eq!(t.set(v), TypeSet::SMALL | TypeSet::FLOAT);
        v
    }

    fn small(t: &T, r: u16) -> Val {
        let s = t.small(r);
        t.op1(Op::BoxI32, Rep::Val, s)
    }

    fn float(t: &T, r: u16) -> Val {
        let f = t.check(t.slot(r), TypeSet::FLOAT, ExitTag::Type);
        t.op1(Op::BoxF64, Rep::Val, f)
    }

    #[test]
    fn single_kinds_are_one_op() {
        use Op::*;
        let both = |k: u8| (k, k);
        for (kind, (a, b), op, set) in [
            (K::Add, both(SMALL), AddOvf, TypeSet::SMALL),
            (K::Add, both(FLOAT), FAdd, TypeSet::FLOAT),
            (K::Mul, (SMALL, FLOAT), FMul, TypeSet::FLOAT),
            (K::Div, both(SMALL), FDiv, TypeSet::FLOAT),
            (K::BAnd, both(SMALL), And, TypeSet::SMALL),
            (K::IDiv, both(FLOAT), FFloor, TypeSet::FLOAT),
        ] {
            let t = start(true);
            let r = arith(&t, aux(kind, a, b), t.slot(0), t.slot(1));
            assert_eq!(
                (count(&t, op), count(&t, Br), t.set(r)),
                (1, 0, set),
                "{kind:?}"
            );
            t.done();
        }
        // Unary minus.
        let t = start(true);
        let x = t.slot(0);
        let r = (t.e()).lower(Unm, Rep::Val, (SMALL as u16) << 4, x.0, t.fs.0, 0);
        assert_eq!((count(&t, NegOvf), t.set(r)), (1, TypeSet::SMALL));
        t.done();
    }

    #[test]
    fn integers_stay_integers_and_floats_take_the_rest() {
        use Op::*;
        let either = SMALL | FLOAT;
        // Either kind on both sides: a test of each on a path, one integer
        // op, one float op, the result boxed where they join.
        let t = start(true);
        let (a, b) = (number(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        let r = arith(&t, aux(K::Add, either, either), a, b);
        assert_eq!((count(&t, AddOvf), count(&t, FAdd)), (1, 1));
        assert_eq!((count(&t, Br) - brs, count(&t, Deopt)), (3, 0));
        assert_eq!(
            (t.op(r), t.set(r)),
            (Param, TypeSet::SMALL | TypeSet::FLOAT)
        );
        t.done();
        // The left one always an integer: one test, of the right.
        let t = start(true);
        let (a, b) = (small(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        arith(&t, aux(K::Sub, either, either), a, b);
        assert_eq!((count(&t, SubOvf), count(&t, FSub)), (1, 1));
        assert_eq!(count(&t, Br) - brs, 1);
        t.done();
        // One side always a float: no integer op, the other converts.
        let t = start(true);
        let (a, b) = (float(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        let r = arith(&t, aux(K::Mul, either, either), a, b);
        assert_eq!(
            (count(&t, MulOvf), count(&t, FMul), count(&t, IToF)),
            (0, 1, 1)
        );
        assert_eq!((count(&t, Br) - brs, t.set(r)), (1, TypeSet::FLOAT));
        t.done();
        // `/`: each side converts on its own.
        let t = start(true);
        let (a, b) = (small(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        arith(&t, aux(K::Div, either, either), a, b);
        assert_eq!((count(&t, FDiv), count(&t, Br) - brs), (1, 1));
        t.done();
    }

    #[test]
    fn what_the_site_did_not_see_leaves() {
        use Op::*;
        // A kind the type allows and the site never saw: its test fails to
        // an exit, and no code is made for it.
        let t = start(true);
        let (a, b) = (number(&t, 0), small(&t, 1));
        let r = arith(&t, aux(K::Add, SMALL, SMALL), a, b);
        assert_eq!(
            (count(&t, AddOvf), count(&t, FAdd), t.set(r)),
            (1, 0, TypeSet::SMALL)
        );
        t.done();
        // A type known to be what the site never saw is what it is.
        let t = start(true);
        let (a, b) = (float(&t, 0), float(&t, 1));
        let r = arith(&t, aux(K::Add, SMALL, SMALL), a, b);
        assert_eq!(
            (count(&t, FAdd), count(&t, Deopt), t.set(r)),
            (1, 0, TypeSet::FLOAT)
        );
        t.done();
        // Nothing an arm can be made for: the op leaves, with `Mm` where a
        // metamethod ran there.
        let t = start(true);
        let template = t.e().k64(Rep::I64, 0);
        let table = (t.e()).call(super::super::ops::Helper::NewTable, 0, &[template]);
        arith(&t, aux(K::Add, SMALL, SMALL) | MM, table, t.slot(1));
        let e = t.e();
        let last = e.g.insts.last().unwrap();
        assert_eq!((last.op, last.aux), (Deopt, ExitTag::Mm as u16));
        assert!(e.cur.is_none());
    }

    /// A string's arithmetic is the helper's, which converts it, where the
    /// compile assumes the library's (`STRINGS`); no bitwise op converts one.
    #[test]
    fn strings_take_the_helper() {
        use Op::*;
        let t = start(true);
        let r = arith(&t, aux(K::Add, STR, SMALL) | STRINGS, t.slot(0), t.slot(1));
        assert_eq!(
            (t.op(r), t.set(r), count(&t, Br)),
            (CallHelper, TypeSet::NUM, 0)
        );
        t.done();
        // Numbers on some runs: the string's arm beside theirs.
        let t = start(true);
        let r = arith(
            &t,
            aux(K::Mul, STR | SMALL, SMALL) | STRINGS,
            t.slot(0),
            small(&t, 1),
        );
        assert_eq!((count(&t, MulOvf), count(&t, CallHelper)), (1, 1));
        assert_eq!((t.op(r), t.set(r)), (Param, TypeSet::NUM));
        t.done();
        let t = start(true);
        let s = t.emit(KObj, Rep::Val, TypeSet::STR.bits(), Val(0), Val(0), Val(0));
        arith(&t, aux(K::BOr, STR | SMALL, SMALL) | STRINGS, s, t.slot(1));
        assert!(t.e().cur.is_none() && t.e().g.insts.last().unwrap().op == Deopt);
        // Without the assumption a string is no armed kind: it leaves.
        let t = start(true);
        arith(&t, aux(K::Add, STR, SMALL), t.slot(0), t.slot(1));
        assert_eq!(count(&t, CallHelper), 0);
        assert!(t.e().cur.is_none() && t.e().g.insts.last().unwrap().op == Deopt);
    }

    #[test]
    fn wide_sites_work_in_64_bits() {
        use Op::*;
        // A site that overflowed: the wrapping op on `I64`s, its result
        // left unboxed where nothing but an integer comes of it.
        let t = start(true);
        let r = arith(
            &t,
            aux(K::Mul, SMALL, SMALL) | OVERFLOWED,
            small(&t, 0),
            small(&t, 1),
        );
        assert_eq!(
            (t.op(r), t.inst(r).rep, count(&t, MulOvf)),
            (Mul, Rep::I64, 0)
        );
        t.done();
        // 64-bit integers seen: each operand small or boxed, by its arms.
        let t = start(true);
        let ints = SMALL | BIG;
        let r = arith(&t, aux(K::Add, ints, ints), t.slot(0), t.slot(1));
        assert_eq!((t.op(r), t.inst(r).rep), (Add, Rep::I64));
        assert_eq!((count(&t, Br), count(&t, Deopt)), (4, 2));
        t.done();
        // With a float possible too the integer result is boxed.
        let t = start(true);
        let all = SMALL | BIG | FLOAT;
        let r = arith(&t, aux(K::Add, all, all), number(&t, 0), t.slot(1));
        assert_eq!((t.inst(r).rep, count(&t, CallHelper)), (Rep::Val, 1));
        assert_eq!(t.set(r), TypeSet::NUM);
        t.done();
        // A bitwise op of a float: its exact integer, or leave.
        let t = start(true);
        let r = arith(&t, aux(K::BOr, FLOAT, SMALL), float(&t, 0), small(&t, 1));
        assert_eq!((t.op(r), t.inst(r).rep, count(&t, FToL)), (Or, Rep::I64, 1));
        t.done();
        // An integer of either size unboxed, anything else leaving.
        let t = start(true);
        let tag = ExitTag::Type as u16;
        let v = t.slot(0);
        let x = (t.e()).lower(UnboxI64, Rep::I64, tag, v.0, t.fs.0, 0);
        let ins = t.e().g.inputs(x).to_vec();
        let ins: Vec<Op> = ins.iter().map(|&v| t.op(Val(v))).collect();
        assert_eq!((t.op(x), ins), (Param, vec![SExt32, Load]));
        assert_eq!((count(&t, Br), count(&t, Deopt)), (2, 1));
        t.done();
    }

    #[test]
    fn results_by_kinds() {
        let (s, f, n) = (
            TypeSet::SMALL,
            TypeSet::FLOAT,
            TypeSet::SMALL | TypeSet::FLOAT,
        );
        let either = SMALL | FLOAT;
        let r = |aux: u16, a, b| arith::result(aux, a, Some(b));
        assert_eq!(r(aux(K::Add, either, either), n, n), n);
        assert_eq!(r(aux(K::Add, either, either), s, s), s);
        assert_eq!(r(aux(K::Add, either, either), s, f), f);
        assert_eq!(r(aux(K::Div, either, either), s, s), f);
        assert_eq!(
            r(aux(K::Add, SMALL, SMALL) | OVERFLOWED, s, s),
            TypeSet::INT
        );
        assert_eq!(r(aux(K::BOr, either, SMALL), n, s), TypeSet::INT);
        assert_eq!(
            r(aux(K::Add, SMALL, SMALL), TypeSet::TAB, s),
            TypeSet::empty()
        );
        assert_eq!(arith::result((either as u16) << 4, n, None), n);
    }

    /// A loop summing into a parameter: the analysis types it by what comes
    /// around, and holds an integer of either size as `I64`.
    #[test]
    fn loop_parameters_take_their_inputs_types() {
        for (seen, flags, want, rep) in [
            (SMALL | FLOAT, 0, TypeSet::SMALL | TypeSet::FLOAT, Rep::Val),
            (SMALL | BIG, OVERFLOWED, TypeSet::INT, Rep::I64),
        ] {
            let t = start(false);
            let zero = t
                .e()
                .k64(Rep::Val, crate::env::value::Value::small(0).to_raw());
            let step = number(&t, 0);
            let (head, body, exit, lp) = {
                let mut e = t.e();
                let (head, body, exit) = (e.new_block(), e.new_block(), e.new_block());
                e.jump(head);
                let lp = e.new_loop(head, Loop::NONE, Heaps::empty(), t.fs);
                assert!(e.begin(head, lp, 1, BlockFlags::LOOP_HEADER));
                (head, body, exit, lp)
            };
            let pending = Fact {
                set: TypeSet::ANY,
                flags: FactFlags::PENDING,
                shape: 0,
            };
            let sum = t.e().param(Rep::Val, Some(pending), &[zero]);
            let more = t.cmp(Op::Cmp, Cc::Eq, t.slot(6), t.slot(7));
            t.e().br(more, body, exit);
            assert!(t.e().begin(body, lp, 0, BlockFlags::empty()));
            let next = t.emit(
                Op::Arith,
                Rep::Val,
                aux(K::Add, seen, seen) | flags,
                sum,
                step,
                t.fs,
            );
            assert_eq!(t.op(next), Op::Arith);
            let k = t.e().next_pred(head);
            t.e().set_input(sum, k, next);
            t.jump(head);
            t.block(exit);
            let out = t.e().param(Rep::Val, None, &[sum]);
            t.emit(Op::SlotStore, Rep::None, 0, out, Val(0), Val(0));
            t.done();
            let e = t.e();
            let mut a = Analysis::default();
            a.uses(&e.g);
            a.types(&e.g, &e.sites);
            assert_eq!(a.ty[sum.idx()], want, "{seen}");
            assert_eq!(a.wide.contains(&sum), rep == Rep::I64);
            let mut low = Emitter::default();
            low.reset(true);
            Copy::default().run(&e.g, &a, &mut low);
            assert!(low.bail.is_none());
            let params: Vec<Rep> = (low.g.insts.iter())
                .filter(|i| i.op == Op::Param)
                .map(|i| i.rep)
                .collect();
            assert_eq!(params[0], rep, "{seen}");
            if let Err(why) = verify(&low.g, true) {
                panic!("{why}\n{}", low.g.print());
            }
        }
    }
}

mod compares {
    use super::super::arith::{BIG, FLOAT, MM, SMALL, STR};
    use super::super::compare::{self, OTHER, SEEN_SHIFT, TAB};
    use super::super::fields::Field;
    use super::*;
    use crate::env::value::{NIL, Value};

    fn aux(cc: Cc, seen: u8) -> u16 {
        cc as u16 | (seen as u16) << SEEN_SHIFT
    }

    fn compare(t: &T, aux: u16, a: Val, b: Val) -> Val {
        t.e().lower(Op::Compare, Rep::B1, aux, a.0, b.0, t.fs.0)
    }

    fn small(t: &T, r: u16) -> Val {
        let s = t.small(r);
        t.op1(Op::BoxI32, Rep::Val, s)
    }

    fn float(t: &T, r: u16) -> Val {
        let f = t.check(t.slot(r), TypeSet::FLOAT, ExitTag::Type);
        t.op1(Op::BoxF64, Rep::Val, f)
    }

    /// Register `r` as a value known a small integer or a float.
    fn number(t: &T, r: u16) -> Val {
        let (s, f) = (small(t, r), float(t, r + 8));
        let c = t.cmp(Op::Cmp, Cc::Eq, t.slot(r + 4), t.slot(r + 5));
        t.emit(Op::Select, Rep::Val, 0, c, s, f)
    }

    fn nil(t: &T) -> Val {
        t.e().k64(Rep::Val, NIL)
    }

    fn loads(t: &T, f: Field) -> usize {
        let e = t.e();
        (e.g.insts.iter())
            .filter(|i| matches!(i.op, Op::Load | Op::LoadIdx) && i.aux == f as u16)
            .count()
    }

    fn exits(t: &T, tag: ExitTag) -> usize {
        let e = t.e();
        (e.g.insts.iter())
            .filter(|i| i.op == Op::Deopt && i.aux == tag as u16)
            .count()
    }

    /// What one compare decides has no branch.
    #[test]
    fn one_leaf_is_one_compare() {
        use Op::*;
        let either = SMALL | FLOAT;
        // Typed operands, whatever the site saw.
        for (cc, a, b, op, conv) in [
            (Cc::Lt, 0, 0, Cmp, 0),
            (Cc::Le, 1, 1, FCmp, 0),
            (Cc::Lt, 0, 1, FCmp, 1),
            (Cc::Eq, 0, 0, Cmp, 0),
            (Cc::Eq, 1, 1, FCmp, 0),
            (Cc::Eq, 1, 0, FCmp, 1),
        ] {
            let t = start(true);
            let v = |k: i32, r: u16| if k == 0 { small(&t, r) } else { float(&t, r) };
            let (x, y) = (v(a, 0), v(b, 1));
            let r = compare(&t, aux(cc, either), x, y);
            assert_eq!(
                (t.op(r), count(&t, Br), count(&t, IToF)),
                (op, 0, conv),
                "{cc:?} {a} {b}"
            );
            t.done();
        }
        // Untyped operands at a site that saw one kind: checked, compared.
        for (cc, seen, op) in [
            (Cc::Lt, SMALL, Cmp),
            (Cc::Ge, FLOAT, FCmp),
            (Cc::Eq, SMALL, Cmp),
        ] {
            let t = start(true);
            let r = compare(&t, aux(cc, seen), t.slot(0), t.slot(1));
            assert_eq!(
                (t.op(r), count(&t, Br), count(&t, Guard)),
                (op, 0, 2),
                "{cc:?}"
            );
            t.done();
        }
        // No pair of the types is equal: no code.
        let t = start(true);
        let r = compare(&t, aux(Cc::Eq, either), small(&t, 0), nil(&t));
        assert_eq!(t.known(r), Some(false));
        t.done();
        // One side no number: the words decide.
        let t = start(true);
        let r = compare(&t, aux(Cc::Eq, either | TAB | OTHER), t.slot(0), nil(&t));
        assert_eq!((t.op(r), count(&t, Br), count(&t, Cmp)), (Cmp, 0, 1));
        t.done();
    }

    #[test]
    fn order_by_kinds() {
        use Op::*;
        let either = SMALL | FLOAT;
        // Either kind on both sides: a test of each on a path, one integer
        // compare and one float compare, joined.
        let t = start(true);
        let (a, b) = (number(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        let r = compare(&t, aux(Cc::Lt, either), a, b);
        let ordered = (t.e().g.insts.iter())
            .filter(|i| i.op == Cmp && i.aux == Cc::Lt as u16)
            .count();
        assert_eq!((ordered, count(&t, FCmp), count(&t, Br) - brs), (1, 1, 3));
        assert_eq!(
            (t.op(r), t.inst(r).rep, count(&t, Deopt)),
            (Param, Rep::B1, 0)
        );
        t.done();
        // One side always an integer: one test.
        let t = start(true);
        let (a, b) = (small(&t, 0), number(&t, 1));
        let brs = count(&t, Br);
        compare(&t, aux(Cc::Le, either), a, b);
        assert_eq!((count(&t, FCmp), count(&t, Br) - brs), (1, 1));
        t.done();
        // A kind the site did not see leaves; a metamethod site with `Mm`.
        for (flags, tag) in [(0, ExitTag::Type), (MM, ExitTag::Mm)] {
            let t = start(true);
            compare(&t, aux(Cc::Lt, either) | flags, t.slot(0), t.slot(1));
            assert_eq!((exits(&t, tag), count(&t, Deopt)), (3, 3));
            t.done();
        }
    }

    /// A 64-bit integer is compared as one, and against a float exactly:
    /// as floats where it converts, else against the float truncated, a
    /// float out of range by its sign.
    #[test]
    fn wide_integers() {
        use Op::*;
        let t = start(true);
        let r = compare(&t, aux(Cc::Lt, SMALL | BIG | FLOAT), t.slot(0), t.slot(1));
        assert_eq!(t.op(r), Param);
        // An integer under a float and a float under an integer.
        assert_eq!((count(&t, LToF), count(&t, FToL)), (2, 2));
        // Either operand's payload, the right one's on both paths.
        assert_eq!((loads(&t, Field::BoxedInt), count(&t, SExt32)), (3, 2));
        assert_eq!((count(&t, FToLExact), count(&t, CallHelper)), (0, 0));
        t.done();
        // An integer held unboxed is taken as it is.
        for cc in [Cc::Lt, Cc::Eq] {
            let t = start(true);
            let x = t.op1(SExt32, Rep::I64, t.small(0));
            let r = compare(&t, aux(cc, SMALL | BIG), x, t.slot(1));
            assert_eq!((count(&t, BoxI64), count(&t, CallHelper)), (0, 0), "{cc:?}");
            assert_ne!(r, Val::NONE);
            t.done();
        }
        assert_eq!(compare::demand(aux(Cc::Lt, SMALL)), Some(TypeSet::SMALL));
        assert_eq!(compare::demand(aux(Cc::Lt, FLOAT)), Some(TypeSet::FLOAT));
        assert_eq!(
            compare::demand(aux(Cc::Lt, SMALL | BIG)),
            Some(TypeSet::INT)
        );
        assert_eq!(compare::demand(aux(Cc::Lt, BIG)), Some(TypeSet::INT));
        assert_eq!(compare::demand(aux(Cc::Lt, SMALL | FLOAT)), None);
        assert_eq!(compare::demand(aux(Cc::Eq, SMALL | BIG | TAB)), None);
        assert!(compare::takes_i64(aux(Cc::Lt, BIG | FLOAT)));
        assert!(!compare::takes_i64(aux(Cc::Lt, SMALL | FLOAT)));
    }

    /// Two strings in order: a loop over their bytes, of one parameter, with
    /// no call and no exit of its own.
    #[test]
    fn strings_in_order() {
        use Op::*;
        for cc in [Cc::Lt, Cc::Le] {
            let t = start(true);
            let r = compare(&t, aux(cc, STR), t.slot(0), t.slot(1));
            assert_eq!(t.op(r), Param);
            assert_eq!(
                (loads(&t, Field::StrByte), loads(&t, Field::StrLen)),
                (2, 2)
            );
            assert_eq!((count(&t, Select), count(&t, CallHelper)), (1, 0));
            {
                let e = t.e();
                assert_eq!(e.g.loops.len(), 1);
                let head = e.g.block(e.g.loops[0].header);
                assert_eq!((head.npreds, head.nfwd), (2, 1));
                let params = (e.g.insts[head.start as usize..head.end as usize].iter())
                    .filter(|i| i.op == Param)
                    .map(|i| i.rep)
                    .collect::<Vec<_>>();
                assert_eq!(params, [Rep::I64]);
            }
            // What is no string leaves: each operand's check.
            assert_eq!((count(&t, Deopt), count(&t, Guard)), (1, 1));
            t.done();
        }
        // A string against a number is the interpreter's.
        let t = start(true);
        compare(&t, aux(Cc::Lt, STR), t.slot(0), small(&t, 1));
        assert_eq!((loads(&t, Field::StrByte), count(&t, Deopt)), (0, 2));
        assert!(t.e().cur.is_none());
    }

    #[test]
    fn equality_of_anything() {
        use Op::*;
        let unrecorded = SMALL | FLOAT;
        // Nothing recorded: the words, a float against itself and against a
        // float or a small integer; what was not seen leaves.
        let t = start(true);
        let r = compare(&t, aux(Cc::Eq, unrecorded), t.slot(0), t.slot(1));
        assert_eq!(t.op(r), Param);
        assert_eq!((count(&t, FCmp), count(&t, IToF)), (2, 2));
        assert_eq!((exits(&t, ExitTag::Type), count(&t, Deopt)), (4, 4));
        assert_eq!((count(&t, CallHelper), loads(&t, Field::BoxedInt)), (0, 0));
        t.done();
        // Tables seen: neither may have `__eq`.
        let t = start(true);
        compare(&t, aux(Cc::Eq, unrecorded | TAB), t.slot(0), t.slot(1));
        assert_eq!(
            (loads(&t, Field::ShapeClass), exits(&t, ExitTag::Type)),
            (2, 3)
        );
        t.done();
        // 64-bit integers seen: their payloads, and against a float.
        let t = start(true);
        compare(&t, aux(Cc::Eq, unrecorded | BIG), t.slot(0), t.slot(1));
        assert_eq!((loads(&t, Field::BoxedInt), count(&t, FToL)), (3, 1));
        assert_eq!(exits(&t, ExitTag::Type), 2);
        t.done();
        // Userdata seen: two of them leave for `__eq`.
        let t = start(true);
        compare(&t, aux(Cc::Eq, unrecorded | OTHER), t.slot(0), t.slot(1));
        assert_eq!((exits(&t, ExitTag::Mm), exits(&t, ExitTag::Type)), (1, 3));
        t.done();
        // A small constant: a small integer by its word, a float converted,
        // anything else unequal; nothing leaves.
        let t = start(true);
        let five = t.e().k64(Rep::Val, Value::small(5).to_raw());
        let brs = count(&t, Br);
        compare(&t, aux(Cc::Eq, unrecorded), t.slot(0), five);
        assert_eq!(
            (count(&t, Br) - brs, count(&t, FCmp), count(&t, Deopt)),
            (2, 1, 0)
        );
        t.done();
    }
}

/// The shape of a fact holds where the value is a table: a join with a side
/// that is none keeps it, with another shape loses it.
#[test]
fn shape_facts_join_and_meet() {
    use super::types::Fact;
    let of = |set, shape| Fact {
        shape,
        ..Fact::of(set)
    };
    let (tab, nil) = (TypeSet::TAB, TypeSet::NIL);
    assert_eq!(of(tab, 3).join(of(tab, 3)), of(tab, 3));
    assert_eq!(of(tab, 3).join(of(tab, 4)), of(tab, 0));
    assert_eq!(of(tab, 3).join(of(tab, 0)), of(tab, 0));
    assert_eq!(of(tab, 3).join(of(nil, 0)), of(tab | nil, 3));
    assert_eq!(of(nil, 0).join(of(tab, 3)), of(tab | nil, 3));
    assert_eq!(of(tab | nil, 0).meet(of(TypeSet::ANY, 3)), of(tab | nil, 3));
    assert_eq!(of(tab, 3).meet(Fact::of(tab)), of(tab, 3));
    let f = of(tab | nil, 254);
    assert_eq!(Fact::from_bits(f.bits()), f);
}

/// A shape past what a fact can name, and an unstable one, give no fact.
#[test]
fn shapes_past_a_facts_reach_are_not_named() {
    let mut sites = super::sites::Sites::default();
    for k in 0..256 {
        sites.shapes.push(super::sites::ShapeRec {
            word: k,
            stable: k != 1,
            class: 0,
            volatile: false,
            has: crate::env::MetamethodBits::empty(),
            dep: 0,
        });
    }
    let got = [0, 1, 253, 254, 255].map(|k| sites.shape_fact(k));
    assert_eq!(got, [1, 0, 254, 0, 0]);
}
