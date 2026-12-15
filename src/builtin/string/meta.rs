//! The metatable shared by all strings: `__index = string`, plus arithmetic
//! metamethods through which numeric strings coerce (lstrlib.c's
//! `stringmetamethods`); the VM itself never converts strings to numbers.

use crate::Context;
use crate::builtin::util::str_to_number;
use crate::dmm::Mutation;
use crate::env::{Error, Function, LuaString, NativeClosure, Stack, Table, Value};
use crate::vm::native::{ContFn, NativeOut, OnOk, Protect, cont};
use crate::vm::num::{self, SlowNum};

pub(super) fn install<'gc>(ctx: Context<'gc>, lib: Table<'gc>) {
    let mt = Table::new(ctx);
    for (name, f) in arith_natives(ctx) {
        let f = Function::new_cont(ctx.mutation(), f, &[]);
        mt.raw_set(ctx, Value::string(name), Value::function(f));
    }
    mt.raw_set(
        ctx,
        Value::string(ctx.symbols().mm_index),
        Value::table(lib),
    );
    ctx.set_metatable_of(Value::string(LuaString::new(ctx, b"")), Some(mt));
}

/// The arithmetic metamethods compiled code assumes strings have: the
/// eight this library installs.
#[cfg(jit)]
pub(crate) const ARITH_BITS: crate::env::MetamethodBits = crate::env::MetamethodBits::ADD
    .union(crate::env::MetamethodBits::SUB)
    .union(crate::env::MetamethodBits::MUL)
    .union(crate::env::MetamethodBits::DIV)
    .union(crate::env::MetamethodBits::MOD)
    .union(crate::env::MetamethodBits::POW)
    .union(crate::env::MetamethodBits::IDIV)
    .union(crate::env::MetamethodBits::UNM);

/// Whether `class` has this library's native for each of `ARITH_BITS`,
/// which `jit_arith` and `jit_unm` do the work of.
#[cfg(jit)]
pub(crate) fn is_library_arith(class: crate::env::MtCache<'_>) -> bool {
    use crate::env::MetamethodBits as B;
    let want: [(B, ContFn); 8] = [
        (B::ADD, arith_add as ContFn),
        (B::SUB, arith_sub),
        (B::MUL, arith_mul),
        (B::MOD, arith_mod),
        (B::POW, arith_pow),
        (B::DIV, arith_div),
        (B::IDIV, arith_idiv),
        (B::UNM, arith_unm),
    ];
    want.iter().all(|&(bit, f)| {
        let mm = class.mm(bit);
        match mm.get_function().and_then(|g| g.as_native()) {
            Some(n) => matches!(n.function, crate::env::function::NativeKind::Cont(g) if std::ptr::fn_addr_eq(g, f)),
            None => false,
        }
    })
}

type ArithFn<'gc> = fn(&Mutation<'gc>, Value<'gc>, Value<'gc>) -> SlowNum<'gc>;

macro_rules! arith_natives {
    ($($native:ident => $op:expr, $mm:ident, $name:literal;)*) => {
        $(
            fn $native<'gc>(
                ctx: Context<'gc>,
                _closure: &NativeClosure<'gc>,
                stack: Stack<'gc, '_>,
            ) -> NativeOut {
                arith(ctx, stack, $op, ctx.symbols().$mm, $name)
            }
        )*

        fn arith_natives<'gc>(ctx: Context<'gc>) -> [(LuaString<'gc>, ContFn); [$(stringify!($native)),*].len()] {
            [$((ctx.symbols().$mm, $native as ContFn),)*]
        }
    };
}

arith_natives! {
    arith_add => num::op_arith_slow::<num::Add>, mm_add, "add";
    arith_sub => num::op_arith_slow::<num::Sub>, mm_sub, "sub";
    arith_mul => num::op_arith_slow::<num::Mul>, mm_mul, "mul";
    arith_mod => num::op_arith_slow::<num::Mod>, mm_mod, "mod";
    arith_pow => num::op_arith_slow::<num::Pow>, mm_pow, "pow";
    arith_div => num::op_arith_slow::<num::Div>, mm_div, "div";
    arith_idiv => num::op_arith_slow::<num::IDiv>, mm_idiv, "idiv";
    arith_unm => unm, mm_unm, "unm";
}

/// `lua_arith(LUA_OPUNM)` negates the topmost operand, which is `b`.
fn unm<'gc>(mc: &Mutation<'gc>, _a: Value<'gc>, b: Value<'gc>) -> SlowNum<'gc> {
    match b.get_integer() {
        Some(i) => SlowNum::Value(Value::integer(mc, i.wrapping_neg())),
        None => SlowNum::Value(Value::float(-b.read_float())),
    }
}

/// `v` as a number, if it is one or a string that converts entirely.
fn tonum<'gc>(mc: &Mutation<'gc>, v: Value<'gc>) -> Option<Value<'gc>> {
    if v.get_integer().is_some() || v.is_float() {
        return Some(v);
    }
    str_to_number(v.get_string()?.as_bytes()).map(|n| n.into_value(mc))
}

fn arith<'gc>(
    ctx: Context<'gc>,
    mut stack: Stack<'gc, '_>,
    op: ArithFn<'gc>,
    mm: LuaString<'gc>,
    name: &'static str,
) -> NativeOut {
    let mc = ctx.mutation();
    let a = tonum(mc, stack.get(0));
    // lstrlib's `tonum` pushes the converted first operand, which then stands
    // in for a missing second one.
    let b = match a {
        Some(a) if stack.len() < 2 => Some(a),
        _ => tonum(mc, stack.get(1)),
    };
    let (Some(a), Some(b)) = (a, b) else {
        return trymt(ctx, stack, mm, name);
    };
    // Raised from inside the native, so without a position (level 0).
    let result = match op(mc, a, b) {
        SlowNum::Value(v) => v,
        SlowNum::ModByZero => {
            return NativeOut::error(
                Error::from_str(ctx, "attempt to perform 'n%0'").with_level(0),
            );
        }
        SlowNum::DivByZero => {
            return NativeOut::error(
                Error::from_str(ctx, "attempt to divide by zero").with_level(0),
            );
        }
        SlowNum::NotNumbers => unreachable!("both operands converted"),
    };
    stack.ret1(result);
    NativeOut::RETURN
}

/// The string operand's metamethod ran first, so only the second operand's
/// can still apply (lstrlib's `trymt`).
fn trymt<'gc>(
    ctx: Context<'gc>,
    mut stack: Stack<'gc, '_>,
    mm_name: LuaString<'gc>,
    name: &'static str,
) -> NativeOut {
    let (a, b) = (stack.get(0), stack.get(1));
    let mm = match b.get_string() {
        Some(_) => Value::nil(),
        None => ctx.metamethod_of(b, mm_name),
    };
    if mm.is_nil() {
        return NativeOut::error(Error::from_str(
            ctx,
            &format!(
                "attempt to {name} a '{}' with a '{}'",
                a.type_name(),
                b.type_name()
            ),
        ));
    }
    // `lua_call(L, 2, 1)`, through a `__call` chain on `mm`.
    stack.stage(0, mm, &[a, b]);
    NativeOut::call_then(0, cont::ONE_RESULT, Protect::No, OnOk::Cont)
}

pub(crate) fn one_result<'gc>(
    _ctx: Context<'gc>,
    _closure: &NativeClosure<'gc>,
    mut stack: Stack<'gc, '_>,
    _status: Result<(), Error<'gc>>,
) -> NativeOut {
    let v = stack.get(0);
    stack.ret1(v);
    NativeOut::RETURN
}
