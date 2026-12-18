//! Rust routines regions call with `bl` (the C ABI). None grows the stack,
//! switches threads, runs Lua or raises, except the natives' (`jit_native`,
//! `jit_call_native`) and the coroutine switches, which return to compiled
//! code only with a plain result and leave the rest to a level. Allocating
//! in one never collects: the collector runs only between `Lua::enter`s.

use crate::dmm::Gc;
use crate::dmm::lock::RefLock;
use crate::env::MetamethodBits;
use crate::env::function::{Function, LuaFn, NativeClosure, Prototype, Upvalue, UpvalueCell};
use crate::env::string::{LuaString, MAX_LEN};
use crate::env::table::{Step, Table, TableState};
use crate::env::thread::{TbcEntry, ThreadState};
use crate::env::value::Value;
use crate::instruction::ArithKind;
use crate::instruction::TFOR_VARS;
use crate::jit::ir::ops::{HELPER_FAIL_VAL, Helper};
use crate::lua::{Context, State};
use crate::vm::frame::{self, NativeHdr, land_results};
use crate::vm::native::{NativeOut, caught, continued, invoke, ok, set_wait, tag};
use crate::vm::num::{self, ArithOp, SlowNum};
#[cfg(feature = "tcvm-dev")]
use crate::vm::ops::control::has_tbc_from;
use crate::vm::ops::control::{
    close_upvalues, has_open_from, open_upvalue, vararg_get, vararg_table,
};
use crate::vm::ops::meta::{
    IndexChain, NewIndexChain, binop_metamethod, walk_index_chain, walk_newindex_chain,
};

/// The address a region calls for `h`.
pub(crate) fn address(h: Helper) -> usize {
    let p: *const () = match h {
        Helper::FMod => jit_fmod as _,
        Helper::Sin => sin as _,
        Helper::Cos => cos as _,
        Helper::Tan => tan as _,
        Helper::Asin => asin as _,
        Helper::Acos => acos as _,
        Helper::Exp => exp as _,
        Helper::Log => log as _,
        Helper::Log2 => log2 as _,
        Helper::Log10 => log10 as _,
        Helper::Pow => pow as _,
        Helper::Atan2 => atan2 as _,
        Helper::LibmFmod => fmod as _,
        Helper::ArithCoerce => jit_arith as _,
        Helper::Unm => jit_unm as _,
        Helper::BNot => jit_bnot as _,
        Helper::Len => jit_len as _,
        Helper::Concat => jit_concat as _,
        Helper::UpvalBarrier => jit_upval_barrier as _,
        Helper::Barrier => jit_barrier as _,
        Helper::NewClosure => jit_new_closure as _,
        Helper::NoteClosure => jit_note_closure as _,
        Helper::OpenUpval => jit_open_upval as _,
        Helper::Close => jit_close as _,
        Helper::TbcPush => jit_tbc_push as _,
        Helper::TbcPop => jit_tbc_pop as _,
        Helper::BoxInt => jit_box_i64 as _,
        Helper::NewTable => jit_newtable as _,
        Helper::SetList => jit_setlist as _,
        Helper::VarargGet => jit_varargget as _,
        Helper::VarargTable => jit_vararg_table as _,
        Helper::TforNext => jit_tfor_next as _,
        Helper::TforIpairs => jit_tfor_ipairs as _,
        Helper::TopArgs => jit_top_args as _,
        Helper::VarargAll => jit_vararg_all as _,
        Helper::Index => jit_index as _,
        Helper::GetStr => jit_get_str as _,
        Helper::SetStr => jit_set_str as _,
        Helper::Mm => jit_mm as _,
        Helper::IndexFn => jit_index_fn as _,
        Helper::NewIndexFn => jit_newindex_fn as _,
        Helper::NewIndex => jit_newindex as _,
        Helper::Type => jit_type as _,
        Helper::GetMetatable => jit_getmetatable as _,
        Helper::SetMetatable => jit_setmetatable as _,
        Helper::RawGet => jit_rawget as _,
        Helper::RawSet => jit_rawset as _,
        Helper::RawLen => jit_rawlen as _,
        Helper::ToString => jit_tostring as _,
        Helper::ToNumber => jit_tonumber as _,
        Helper::StrSub => jit_strsub as _,
        Helper::StrByte => jit_strbyte as _,
        Helper::TInsert => jit_tinsert as _,
        Helper::TRemove => jit_tremove as _,
        Helper::LandResults => jit_land_results as _,
    };
    p as usize
}

/// A float result as a `Value` holds it: NaNs canonical.
#[inline(always)]
fn canonical(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(0x7FF8_0000_0000_0000)
    } else {
        x
    }
}

pub(crate) extern "C" fn jit_fmod(a: f64, b: f64) -> f64 {
    canonical(<num::Mod as ArithOp>::float_raw(a, b))
}

unsafe extern "C" {
    safe fn sin(x: f64) -> f64;
    safe fn cos(x: f64) -> f64;
    safe fn tan(x: f64) -> f64;
    safe fn asin(x: f64) -> f64;
    safe fn acos(x: f64) -> f64;
    safe fn exp(x: f64) -> f64;
    safe fn log(x: f64) -> f64;
    safe fn log2(x: f64) -> f64;
    safe fn log10(x: f64) -> f64;
    safe fn pow(x: f64, y: f64) -> f64;
    safe fn atan2(y: f64, x: f64) -> f64;
    safe fn fmod(x: f64, y: f64) -> f64;
}

/// What the string metatable's arithmetic makes of an operand: a number as
/// it is, a string that converts entirely as its number.
fn coerced<'gc>(ctx: Context<'gc>, v: Value<'gc>) -> Option<Value<'gc>> {
    if v.is_number() {
        return Some(v);
    }
    let s = v.get_string()?;
    crate::builtin::util::str_to_number(s.as_bytes()).map(|n| n.into_value(ctx.mutation()))
}

/// `arith_slow`'s numeric cases, and a numeric string as the number it
/// converts to: a string's arithmetic is its metatable's metamethod, which
/// is taken to be the string library's, and numbers to have no metatable (a
/// region is to depend on both once regions can). Everything else that would raise or
/// call a metamethod fails.
pub(crate) extern "C" fn jit_arith(rt: *const State<'static>, kind: u32, a: u64, b: u64) -> u64 {
    use ArithKind::*;
    let ctx = unsafe { Context::from_state(rt) };
    let mc = ctx.mutation();
    let (mut a, mut b) = unsafe { (Value::from_raw(a), Value::from_raw(b)) };
    const KINDS: [ArithKind; 13] = [
        None, Add, Sub, Mul, Mod, Pow, Div, IDiv, BAnd, BOr, BXor, Shl, Shr,
    ];
    if a.get_string().is_some() || b.get_string().is_some() {
        // No bitwise op converts a string.
        if matches!(KINDS[kind as usize], BAnd | BOr | BXor | Shl | Shr) {
            return HELPER_FAIL_VAL;
        }
        match (coerced(ctx, a), coerced(ctx, b)) {
            (Some(x), Some(y)) => (a, b) = (x, y),
            _ => return HELPER_FAIL_VAL,
        }
    }
    let r = match KINDS[kind as usize] {
        Add => num::op_arith_slow::<num::Add>(mc, a, b),
        Sub => num::op_arith_slow::<num::Sub>(mc, a, b),
        Mul => num::op_arith_slow::<num::Mul>(mc, a, b),
        Mod => num::op_arith_slow::<num::Mod>(mc, a, b),
        Pow => num::op_arith_slow::<num::Pow>(mc, a, b),
        Div => num::op_arith_slow::<num::Div>(mc, a, b),
        IDiv => num::op_arith_slow::<num::IDiv>(mc, a, b),
        BAnd => num::op_bit_slow::<num::BAnd>(mc, a, b),
        BOr => num::op_bit_slow::<num::BOr>(mc, a, b),
        BXor => num::op_bit_slow::<num::BXor>(mc, a, b),
        Shl => num::op_bit_slow::<num::Shl>(mc, a, b),
        Shr => num::op_bit_slow::<num::Shr>(mc, a, b),
        None => SlowNum::NotNumbers,
    };
    match r {
        SlowNum::Value(v) => v.to_raw(),
        _ => HELPER_FAIL_VAL,
    }
}

/// `-v` as `op_unm` and `unm_slow` compute it without a metamethod, and of
/// a numeric string as the string metatable's does (`jit_arith`).
pub(crate) extern "C" fn jit_unm(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let mut v = unsafe { Value::from_raw(v) };
    if v.get_string().is_some() {
        match coerced(ctx, v) {
            Some(n) => v = n,
            None => return HELPER_FAIL_VAL,
        }
    }
    if v.is_float() {
        Value::float(-v.read_float()).to_raw()
    } else if let Some(i) = v.get_integer() {
        Value::integer(ctx.mutation(), i.wrapping_neg()).to_raw()
    } else {
        HELPER_FAIL_VAL
    }
}

/// `~v` as `op_bnot` and `bnot_slow` compute it without a metamethod.
pub(crate) extern "C" fn jit_bnot(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    match unsafe { Value::from_raw(v) }.get_integer() {
        Some(i) => Value::integer(ctx.mutation(), !i).to_raw(),
        None => HELPER_FAIL_VAL,
    }
}

/// `#v` of a string, or of a table without `__len`.
pub(crate) extern "C" fn jit_len(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    let n = if let Some(s) = v.get_string() {
        s.len()
    } else if let Some(t) = v.get_table()
        && ctx.mm_of(v, MetamethodBits::LEN).is_nil()
    {
        t.raw_len()
    } else {
        return HELPER_FAIL_VAL;
    };
    Value::integer(ctx.mutation(), n as i64).to_raw()
}

/// The integer string `v` converts to as `luaL_checkinteger` takes it ("3",
/// "3.0"; not "3.5"), stored at `out`; 0 when it has none. Called through a
/// trampoline (`ToPos`).
pub(crate) extern "C" fn jit_str_to_i64(v: u64, out: *mut i64) -> u64 {
    let v = unsafe { Value::from_raw(v) };
    let n = v
        .get_string()
        .and_then(|s| crate::builtin::util::str_to_number(s.as_bytes()))
        .and_then(|n| n.to_integer());
    match n {
        Some(n) => {
            unsafe { out.write(n) };
            1
        }
        None => 0,
    }
}

/// The f64 of string `v` as Lua converts a numeric argument (`tonumber`'s
/// rules), as bits; `HELPER_FAIL_VAL` (a NaN, which no conversion makes)
/// when it is no number. Called through a trampoline (`ToF64`).
pub(crate) extern "C" fn jit_str_to_f64(v: u64) -> u64 {
    let v = unsafe { Value::from_raw(v) };
    v.get_string()
        .and_then(|s| crate::builtin::util::str_to_number(s.as_bytes()))
        .map_or(HELPER_FAIL_VAL, |n| n.to_float().to_bits())
}

/// `a .. b` of strings and numbers, as `op_concat` builds it; fails past `MAX_LEN` too,
/// for the interpreter to raise.
pub(crate) extern "C" fn jit_concat(rt: *const State<'static>, a: u64, b: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (a, b) = unsafe { (Value::from_raw(a), Value::from_raw(b)) };
    let s = ctx.with_buf(|buf| {
        buf.reserve(num::concat_len(a) + num::concat_len(b));
        (num::coerce_to_str(buf, a) && num::coerce_to_str(buf, b) && buf.len() <= MAX_LEN)
            .then(|| LuaString::new(ctx, buf))
    });
    match s {
        Some(s) => Value::string(s).to_raw(),
        None => HELPER_FAIL_VAL,
    }
}

/// The barrier of a store into the upvalue cell, as `op_setupval` runs it.
pub(crate) extern "C" fn jit_upval_barrier(
    rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    cell: u64,
) {
    let ctx = unsafe { Context::from_state(rt) };
    // SAFETY: an upvalue slot's word for a cell is the `Upvalue` itself.
    let cell: crate::env::function::Upvalue<'static> =
        unsafe { std::mem::transmute(cell as usize as *const ()) };
    let running = unsafe { (*thread).handle() };
    if let Some(target) = UpvalueCell::barrier_target(cell, running)
        && !Gc::is_gray(target)
    {
        ctx.mutation().backward_barrier(target, None);
    }
}

/// A closure of the prototype at `proto`, its upvalues unwritten: the caller
/// writes every one before anything can read them or collect.
pub(crate) extern "C" fn jit_new_closure(rt: *const State<'static>, proto: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let f = unsafe {
        let proto = Gc::from_ptr(proto as *const Prototype<'static>);
        Function::new_lua_unwritten(ctx.mutation(), proto)
    };
    Value::function(f).to_raw()
}

/// Compare the new closure `f` with its prototype's others.
pub(crate) extern "C" fn jit_note_closure(rt: *const State<'static>, f: u64) {
    let ctx = unsafe { Context::from_state(rt) };
    // SAFETY: a closure `jit_new_closure` made, its upvalues written since.
    let f = unsafe {
        let f = Value::from_raw(f).get_function().unwrap_unchecked();
        LuaFn::from_function_unchecked(f)
    };
    f.proto.feedback.note_closure(ctx.mutation(), f);
}

/// The cell open on `R[r]`, opened if there is none.
pub(crate) extern "C" fn jit_open_upval(
    rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    r: u64,
) -> *const () {
    let ctx = unsafe { Context::from_state(rt) };
    let ts = unsafe { &mut *thread };
    let cell = open_upvalue(ctx, ts, base, r as u8);
    // SAFETY: a cell is one pointer, as a closure's upvalue slot holds it.
    unsafe { std::mem::transmute::<Upvalue<'static>, *const ()>(cell) }
}

/// `jit_close`'s operand for a tail call: every cell of the frame, and the
/// to-be-closed mark with them.
pub(crate) const CLOSE_TAIL: u32 = 256;

/// Close the frame's open upvalues from `R[a]` up, and clear its flag once it
/// has none, so that a later scope's end costs the flag's test.
pub(crate) extern "C" fn jit_close(
    rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    a: u64,
) {
    let ctx = unsafe { Context::from_state(rt) };
    let ts = unsafe { &mut *thread };
    let bottom = ts.slot_index(base);
    let tail = a as u32 == CLOSE_TAIL;
    let level = bottom + if tail { 0 } else { a as usize };
    #[cfg(feature = "tcvm-dev")]
    assert!(
        !has_tbc_from(ts, level),
        "a compiled close met a to-be-closed variable"
    );
    close_upvalues(ctx.mutation(), ts, level);
    if !has_open_from(ts, bottom) {
        unsafe { frame::clear_flags(base, frame::flag::HAS_OPEN) };
    }
    if tail {
        unsafe { frame::clear_flags(base, frame::flag::HAS_TBC) };
    }
}

/// `TBC` of `R[r]`, a value with a `__close`, which the caller stored: the
/// unwinder reads it from its slot.
pub(crate) extern "C" fn jit_tbc_push(
    _rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    r: u64,
) {
    let ts = unsafe { &mut *thread };
    let slot = ts.slot_index(base) + r as usize;
    ts.tbc_list.push(TbcEntry::Slot(slot));
    unsafe { frame::set_flags(base, frame::flag::HAS_TBC) };
}

/// Take `R[r]`, the frame's innermost pending variable, off the list before
/// its `__close` is called, as `close_tbc` does, the flag going with the
/// frame's last.
pub(crate) extern "C" fn jit_tbc_pop(
    _rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    r: u64,
) {
    let ts = unsafe { &mut *thread };
    let bottom = ts.slot_index(base);
    let entry = ts.tbc_list.pop();
    if !matches!(entry, Some(TbcEntry::Slot(s)) if s == bottom + r as usize) {
        crate::jit::bug!("R[{r}] is not the innermost to-be-closed variable");
    }
    if !has_tbc_from(ts, bottom) {
        unsafe { frame::clear_flags(base, frame::flag::HAS_TBC) };
    }
}

/// A `TFORCALL_NEXT` step (`imm`: `a | count << 8`) as `op_tforcall_next`
/// and `tfor_next` take it, through the frame's slots.
pub(crate) extern "C" fn jit_tfor_next(
    rt: *const State<'static>,
    base: *mut Value<'static>,
    imm: u64,
) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (a, count) = (imm as u8 as usize, (imm >> 8) as u8 as usize);
    let reg = |r: usize| unsafe { base.add(r) };
    let (Some(t), Some(pos)) = (
        unsafe { *reg(a + 1) }.get_table(),
        unsafe { *reg(a + 3) }.get_small().filter(|&p| p >= 0),
    ) else {
        return HELPER_FAIL_VAL;
    };
    let pos = pos as u32;
    let step = match t.inner().borrow().next_at_inline(pos) {
        Step::Entry(next, k, v) => Some((Some(next), k, v)),
        Step::End => None,
        Step::Slow => t.inner().borrow().next_at(ctx.mutation(), pos),
    };
    let vars = a + TFOR_VARS as usize;
    unsafe {
        match step {
            Some((next, k, v)) => {
                // Past a position that doesn't fit, `next` resumes from the key.
                *reg(a + 3) = next.map_or(Value::nil(), |p| Value::small(p as i32));
                *reg(vars) = k;
                if count > 1 {
                    *reg(vars + 1) = v;
                }
                for i in 2..count {
                    *reg(vars + i) = Value::nil();
                }
                1
            }
            None => {
                for i in 0..count {
                    *reg(vars + i) = Value::nil();
                }
                0
            }
        }
    }
}

/// An `ipairs` step past the array part (`tfor_ipairs`): `t[k]`, nil at the
/// end, or a failure where `__index` may answer.
pub(crate) extern "C" fn jit_tfor_ipairs(_rt: *const State<'static>, t: u64, k: u64) -> u64 {
    let (t, k) = unsafe { (Value::from_raw(t), Value::from_raw(k)) };
    let (Some(t), Some(k)) = (t.get_table(), k.get_integer()) else {
        return HELPER_FAIL_VAL;
    };
    let state = t.inner().borrow();
    let v = state.get_int(k);
    if v.is_nil() && state.shape().has_mm(MetamethodBits::INDEX) {
        return HELPER_FAIL_VAL;
    }
    v.to_raw()
}

/// `NEWTABLE` from template `t` of the running prototype.
pub(crate) extern "C" fn jit_newtable(rt: *const State<'static>, t: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    // SAFETY: a template of a prototype the region keeps.
    let t = unsafe { &*(t as *const crate::env::function::Template<'static>) };
    Value::table(Table::from_template(ctx.mutation(), t)).to_raw()
}

/// `SETLIST` (`imm`: `a | n << 8 | off << 16`, `n` 0 for up to `top`) from
/// the frame's slots, as `op_setlist` does.
pub(crate) extern "C" fn jit_setlist(
    rt: *const State<'static>,
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    imm: u64,
) {
    let ctx = unsafe { Context::from_state(rt) };
    let (a, n, off) = (
        imm as u8 as usize,
        (imm >> 8) as u8 as usize,
        (imm >> 16) as usize,
    );
    let n = if n == 0 {
        let ts = unsafe { &*thread };
        ts.top - ts.slot_index(base) - a - 1
    } else {
        n
    };
    // SAFETY: the compiler gives SETLIST a table and its items' registers.
    let t = unsafe { (*base.add(a)).get_table().unwrap_unchecked() };
    let items = unsafe { std::slice::from_raw_parts(base.add(a + 1), n) };
    if !Gc::is_gray(t.inner()) {
        ctx.mutation().backward_barrier(Gc::erase(t.inner()), None);
    }
    unsafe { t.borrow_mut_barriered() }.set_list(ctx.mutation(), off, items);
}

/// The arguments of the CALL at `R[a]` up to `top`.
pub(crate) extern "C" fn jit_top_args(
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    a: u64,
) -> i32 {
    let ts = unsafe { &*thread };
    (ts.top - ts.slot_index(base) - a as usize - frame::HDR) as i32
}

/// `VARARG a 0`: every extra into `R[a..]` and `top` after them, as
/// `op_vararg` does; a failure where the stack must grow first.
pub(crate) extern "C" fn jit_vararg_all(
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    a: u64,
) -> u64 {
    let ts = unsafe { &mut *thread };
    let nv = unsafe { frame::nv(base) };
    let target = unsafe { base.add(a as usize) };
    let end = unsafe { target.add(nv) };
    if end.cast_const() > ts.stack_end {
        return HELPER_FAIL_VAL;
    }
    ts.top = ts.slot_index(end);
    // The extras end at the header and the target starts at or above the
    // base, so the ranges don't overlap.
    unsafe { land_results(target, base.sub(frame::HDR + nv), nv, nv) };
    0
}

/// A call's `n` results, all wanted, from `R[a]` on, and `top` past them:
/// the first is `first` (the word at `values` may be stale: a compiled
/// callee returns its first in a register alone), the rest at `values`.
pub(crate) extern "C" fn jit_land_results(
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    a: u64,
    first: u64,
    n: u64,
    values: *const Value<'static>,
) {
    let ts = unsafe { &mut *thread };
    let n = n as usize;
    let target = unsafe { base.add(a as usize) };
    if n > 0 {
        // The results lie at or above their landing: a forward copy that
        // starts past the first word reads each before it is overwritten.
        unsafe {
            land_results(target.add(1), values.add(1), n - 1, n - 1);
            target.write(Value::from_raw(first));
        }
    }
    ts.top = ts.slot_index(unsafe { target.add(n) });
}

/// `VARARGGET` of `key`.
pub(crate) extern "C" fn jit_varargget(
    rt: *const State<'static>,
    base: *mut Value<'static>,
    key: u64,
) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    vararg_get(ctx, base, unsafe { Value::from_raw(key) }).to_raw()
}

/// `VARARGPREP`'s vararg table into `R[np]`.
pub(crate) extern "C" fn jit_vararg_table(
    rt: *const State<'static>,
    base: *mut Value<'static>,
    np: u64,
) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    Value::table(vararg_table(ctx, base, np as usize)).to_raw()
}

/// `recv[key]` as `get_slow` resolves it without calling a function. A
/// stale or not yet adopted class fails rather than be refreshed, so the
/// walk writes nothing (`Helper::Index` is a read).
pub(crate) extern "C" fn jit_index(rt: *const State<'static>, recv: u64, key: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (mut recv, key) = unsafe { (Value::from_raw(recv), Value::from_raw(key)) };
    for _ in 0..crate::vm::ops::meta::MAX_TAG_LOOP {
        let class = match recv.get_table() {
            Some(t) => {
                let v = t.raw_get(key);
                if !v.is_nil() {
                    return v.to_raw();
                }
                match t.shape().mt_cache() {
                    Some(c) => c,
                    None => return Value::nil().to_raw(),
                }
            }
            None => match ctx
                .metatable_of(recv)
                .and_then(|mt| mt.inner().borrow().mt_cache())
            {
                Some(c) => c,
                None => return HELPER_FAIL_VAL,
            },
        };
        if class.is_stale() {
            return HELPER_FAIL_VAL;
        }
        let mm = class.mm(MetamethodBits::INDEX);
        if mm.is_nil() {
            return match recv.get_table() {
                Some(_) => Value::nil().to_raw(),
                None => HELPER_FAIL_VAL,
            };
        }
        if mm.get_table().is_none() {
            return HELPER_FAIL_VAL;
        }
        recv = mm;
    }
    HELPER_FAIL_VAL
}

/// The metamethod of `bit` from `a`, else `b` (`binop_metamethod`), or nil.
pub(crate) extern "C" fn jit_mm(rt: *const State<'static>, bit: u64, a: u64, b: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (a, b) = unsafe { (Value::from_raw(a), Value::from_raw(b)) };
    binop_metamethod(ctx, a, b, MetamethodBits::from_bits_retain(bit as u32)).to_raw()
}

/// `t[k]` for a table `t` and a string `k`, or `HELPER_FAIL_VAL` where
/// `__index` may answer: an absent key under a class with it, or stale.
pub(crate) extern "C" fn jit_get_str(t: u64, k: u64) -> u64 {
    let (t, k) = unsafe { (Value::from_raw(t), Value::from_raw(k)) };
    let (Some(t), Some(k)) = (t.get_table(), k.get_string()) else {
        return HELPER_FAIL_VAL;
    };
    let v = t.raw_get_str(k);
    if !v.is_nil() {
        return v.to_raw();
    }
    match t.shape().mt_cache() {
        Some(c) if c.is_stale() || !c.mm(MetamethodBits::INDEX).is_nil() => HELPER_FAIL_VAL,
        _ => Value::nil().to_raw(),
    }
}

/// `t[k] = v` for a table `t` and a string `k`, as `t[k] = v` stores it: 0,
/// or `HELPER_FAIL_VAL` where `__newindex` may run (a key without a value
/// under a class with it, or a stale class).
pub(crate) extern "C" fn jit_set_str(rt: *const State<'static>, t: u64, k: u64, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (t, k, v) = unsafe { (Value::from_raw(t), Value::from_raw(k), Value::from_raw(v)) };
    let (Some(t), Some(k)) = (t.get_table(), k.get_string()) else {
        return HELPER_FAIL_VAL;
    };
    if let Some(c) = t.shape().mt_cache()
        && (c.is_stale() || !c.mm(MetamethodBits::NEWINDEX).is_nil())
        && t.raw_get_str(k).is_nil()
    {
        return HELPER_FAIL_VAL;
    }
    t.raw_set_str_keyed(ctx, k, v);
    0
}

/// The `__index` function `recv[key]` calls with `recv` itself, or nil: a
/// call the walk reaches through other tables first is the interpreter's.
pub(crate) extern "C" fn jit_index_fn(rt: *const State<'static>, recv: u64, key: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (recv, key) = unsafe { (Value::from_raw(recv), Value::from_raw(key)) };
    match walk_index_chain(ctx, recv, key) {
        IndexChain::Invoke { func, receiver } if receiver.to_raw() == recv.to_raw() => {
            Value::function(func).to_raw()
        }
        _ => Value::nil().to_raw(),
    }
}

/// The same for `__newindex`.
pub(crate) extern "C" fn jit_newindex_fn(rt: *const State<'static>, recv: u64, key: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (recv, key) = unsafe { (Value::from_raw(recv), Value::from_raw(key)) };
    match walk_newindex_chain(ctx, recv, key) {
        NewIndexChain::Invoke { func, receiver } if receiver.to_raw() == recv.to_raw() => {
            Value::function(func).to_raw()
        }
        _ => Value::nil().to_raw(),
    }
}

/// `recv[key] = v` as `set_slow` does it without calling a function or
/// raising; `keyed` stores as `t[k] = v` does.
pub(crate) extern "C" fn jit_newindex(
    rt: *const State<'static>,
    keyed: u64,
    recv: u64,
    key: u64,
    v: u64,
) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (recv, key, v) = unsafe {
        (
            Value::from_raw(recv),
            Value::from_raw(key),
            Value::from_raw(v),
        )
    };
    let NewIndexChain::RawSet(t) = walk_newindex_chain(ctx, recv, key) else {
        return HELPER_FAIL_VAL;
    };
    if key.is_nil() || key.get_float().is_some_and(f64::is_nan) {
        return HELPER_FAIL_VAL;
    }
    if keyed != 0 {
        t.raw_set_keyed(ctx, key, v);
    } else {
        t.raw_set(ctx, key, v);
    }
    0
}

/// The backward barrier of the table whose lock is `t`, not gray.
pub(crate) extern "C" fn jit_barrier(
    rt: *const State<'static>,
    t: *const RefLock<TableState<'static>>,
) {
    let ctx = unsafe { Context::from_state(rt) };
    let g = unsafe { Gc::from_ptr(t) };
    ctx.mutation().backward_barrier(Gc::erase(g), None);
}

/// What `jit_call_native` returns in x0 and x1: a plain return's first
/// result (nil for none) and count, or the native's `NativeOut` and
/// `u64::MAX`.
#[repr(C)]
pub(crate) struct NativeRet {
    first: u64,
    n: u64,
}

/// Run the native `nc` on its `nargs` arguments at `w` for compiled code, from
/// the coroutine switches: its header as `native_call` writes it, returning
/// through `ret_shim`. A collection owed after a plain return parks here: the
/// call's site names what the caller keeps. So does a resume or a yield, which
/// switches threads here and goes on as `drive` would while what comes back is
/// a plain return. A panic in the native unwinds through it into the compiled
/// caller (`unwind::Fde`).
pub(crate) unsafe extern "C-unwind" fn jit_call_native(
    rt: *const State<'static>,
    w: *mut Value<'static>,
    nargs: usize,
    nc: *const NativeClosure<'static>,
) -> NativeRet {
    let ctx = unsafe { Context::from_state(rt) };
    let ts = unsafe { &mut *ctx.thread_ptr() };
    let nc = unsafe { &*nc };
    unsafe {
        let h = w.sub(frame::HDR).cast::<u64>();
        h.write(
            NativeHdr {
                at: 0,
                cont: 0,
                ok: ok::CONT,
            }
            .pack(nc),
        );
        h.add(1)
            .write(crate::vm::stack::ret_shim_bits() | frame::flag::NATIVE);
    }
    ts.top_base = w;
    let win = ts.slot_index(w);
    ts.top = win + nargs;
    let out = invoke(ctx, ts, nc, win);
    if out.tag() == tag::RETURN {
        return returned(ctx, w, win);
    }
    shim_drive(ctx, w, nc, out)
}

/// Run the native whose function's cell is `cell` on its `nargs` arguments
/// at `w` for compiled code, from `abi::native_adapter`: word 0 is the cell,
/// which the call wrote; word 1 marks the frame for walks (`ret_shim`). A
/// plain return gives the first result and the count, a resume or a yield is
/// done here (`shim_drive`), and any other outcome gives `{out, u64::MAX}`
/// with word 1 `ret_to_native`, for the adapter's level. A panic in the
/// native unwinds through the adapter into the compiled caller.
pub(crate) unsafe extern "C-unwind" fn jit_native(
    rt: *const State<'static>,
    w: *mut Value<'static>,
    nargs: usize,
    cell: usize,
    ts: *mut ThreadState<'static>,
) -> NativeRet {
    let ctx = unsafe { Context::from_state(rt) };
    let t = unsafe { &mut *ts };
    // SAFETY: word 0 is a native function's cell.
    let nc =
        unsafe { &*((cell + crate::env::function::FN_NATIVE) as *const NativeClosure<'static>) };
    let h = unsafe { w.sub(frame::HDR).cast::<u64>() };
    unsafe {
        h.add(1)
            .write(crate::vm::stack::ret_shim_bits() | frame::flag::NATIVE)
    };
    t.top_base = w;
    let win = t.slot_index(w);
    t.top = win + nargs;
    let out = match nc.function {
        crate::env::function::NativeKind::Plain(f) => {
            match f(ctx, nc, crate::env::function::Stack::new(t, win)) {
                Ok(()) if !unsafe { &*ts }.native_overflowed() => return returned(ctx, w, win),
                Ok(()) => NativeOut::error(crate::vm::native::native_overflow(ctx)),
                Err(e) => NativeOut::error(e),
            }
        }
        _ => invoke(ctx, t, nc, win),
    };
    if out.tag() == tag::RETURN {
        return returned(ctx, w, win);
    }
    let r = shim_drive(ctx, w, nc, out);
    if r.n == u64::MAX {
        let ret = crate::vm::abi::handler_bits(crate::jit::backend::target::abi::ret_to_native);
        unsafe { h.add(1).write((h.add(1).read() & frame::flag::MASK) | ret) };
    }
    r
}

/// A native's plain return of `win .. top` (`w` the window) to compiled code,
/// after the collection it may owe.
#[inline(always)]
fn returned(ctx: Context<'_>, w: *mut Value<'_>, win: usize) -> NativeRet {
    if ctx.gc_due() {
        crate::vm::stack::park(ctx, crate::vm::stack::Park::Gc);
    }
    let ts = unsafe { &*ctx.thread_ptr() };
    let n = ts.top - win;
    // SAFETY: the stack never moves, and a result is at `w` when `n > 0`.
    let first = if n == 0 { Value::nil() } else { unsafe { *w } };
    NativeRet {
        first: first.to_raw(),
        n: n as u64,
    }
}

/// What the native `nc` with its frame at `w` asked for, `out`, done as
/// `drive` would while it comes to a plain return, whose results then go
/// back to compiled code; anything else goes back as an outcome.
#[inline(never)]
fn shim_drive<'gc>(
    ctx: Context<'gc>,
    w: *mut Value<'gc>,
    nc: &NativeClosure<'gc>,
    mut out: crate::vm::native::NativeOut,
) -> NativeRet {
    let tp = ctx.thread_ptr();
    let win = unsafe { (*tp).slot_index(w) };
    loop {
        let t = unsafe { &mut *tp };
        out = match out.tag() {
            tag::RETURN => break,
            tag::RESUME if t.resume_depth + 1 < crate::vm::coro::MAX_RESUME_DEPTH => {
                let at = out.at();
                set_wait(
                    t,
                    win - frame::HDR,
                    nc,
                    at,
                    out.cont(),
                    out.ok(),
                    frame::flag::PROTECTED,
                );
                t.top_base = w;
                let co = t.stack[win + at]
                    .get_thread()
                    .expect("resume of a non-thread");
                let (args, n) = (win + at + 1, t.top - (win + at + 1));
                match unsafe { crate::vm::coro::resume(ctx, tp, co, args, n, win + at) } {
                    crate::vm::coro::Back::Values => continued(ctx, tp, win),
                    crate::vm::coro::Back::Died(err) => caught(ctx, tp, win, err),
                }
            }
            tag::YIELD | tag::YIELD_THEN if !t.no_yield => {
                let (at, cont, okk) = if out.tag() == tag::YIELD {
                    (0, 0, ok::RETURN)
                } else {
                    (out.at(), out.cont(), ok::CONT)
                };
                set_wait(t, win - frame::HDR, nc, at, cont, okk, 0);
                t.top_base = w;
                unsafe { crate::vm::coro::yield_to(ctx, tp, win + at) };
                continued(ctx, tp, win)
            }
            _ => {
                return NativeRet {
                    first: out.raw(),
                    n: u64::MAX,
                };
            }
        };
    }
    returned(ctx, w, win)
}

/// `NativeRet::n` from the coroutine switches for a switch to the thread in
/// `first`.
pub(crate) const SWITCH: u64 = u64::MAX - 1;

macro_rules! coro_switch {
    ($(#[$doc:meta])* $name:ident, |$ctx:ident, $a:ident, $w:ident, $n:ident, $nc:ident| $start:expr) => {
        $(#[$doc])*
        pub(crate) unsafe extern "C-unwind" fn $name(
            rt: *const State<'static>,
            w: *mut Value<'static>,
            nargs: usize,
            nc: *const NativeClosure<'static>,
        ) -> NativeRet {
            let $ctx = unsafe { Context::from_state(rt) };
            let ($a, $w, $n, $nc) = ($ctx.thread_ptr(), w, nargs, unsafe { &*nc });
            match unsafe { $start } {
                Some(to) => NativeRet {
                    first: to as u64,
                    n: SWITCH,
                },
                None => unsafe { become jit_call_native(rt, w, nargs, nc) },
            }
        }
    };
}

coro_switch!(
    /// `coroutine.resume` from compiled code (`abi::coro_resume`), with
    /// `jit_call_native`'s arguments: the thread to switch to, or what the
    /// builtin's own path came to.
    jit_resume_switch,
    |ctx, a, w, n, nc| crate::vm::coro::compiled_resume(ctx, a, w, n, nc, false)
);
coro_switch!(
    /// A `coroutine.wrap` function from compiled code; see
    /// `jit_resume_switch`.
    jit_wrap_switch,
    |ctx, a, w, n, nc| crate::vm::coro::compiled_resume(ctx, a, w, n, nc, true)
);
coro_switch!(
    /// `coroutine.yield` from compiled code; see `jit_resume_switch`.
    jit_yield_switch,
    |ctx, a, w, n, nc| crate::vm::coro::compiled_yield(ctx, a, w, n, nc)
);

/// Whether the waiting frame at `top_base` takes what came back as it is:
/// no error, the values fit, no stack to hand back, no collection owed.
#[inline(always)]
fn lands_plain(ctx: Context<'_>, t: &ThreadState<'_>) -> bool {
    // SAFETY: a peek at the cell, which nothing else holds.
    let dead = unsafe { (*ctx.runtime().dead.as_ptr()).is_some() };
    t.transfer.is_none() && t.top < t.stack_limit && !dead && !ctx.gc_due()
}

/// Where `abi::coro_yield` and `abi::coro_wrap` land when switched back
/// to: the values at the waiting window, `top_base .. top`.
pub(crate) unsafe extern "C-unwind" fn jit_coro_landed(rt: *const State<'static>) -> NativeRet {
    let ctx = unsafe { Context::from_state(rt) };
    let t = unsafe { &*ctx.thread_ptr() };
    if !lands_plain(ctx, t) {
        unsafe { become jit_landed_slow(rt) }
    }
    let n = t.top - t.top_base_index();
    // SAFETY: the window is on the stack, with the values in it.
    let first = if n == 0 {
        Value::nil()
    } else {
        unsafe { t.top_base.read() }
    };
    NativeRet {
        first: first.to_raw(),
        n: n as u64,
    }
}

/// Where `abi::coro_resume` lands: `true` goes in the slot of the thread
/// argument, below the values.
pub(crate) unsafe extern "C-unwind" fn jit_resume_landed(rt: *const State<'static>) -> NativeRet {
    let ctx = unsafe { Context::from_state(rt) };
    let t = unsafe { &mut *ctx.thread_ptr() };
    if !lands_plain(ctx, t) {
        unsafe { become jit_landed_slow(rt) }
    }
    let w = t.top_base;
    let yes = Value::boolean(true);
    unsafe { w.write(yes) };
    NativeRet {
        first: yes.to_raw(),
        n: (t.top - t.slot_index(w)) as u64,
    }
}

/// The landings' general case: the frame's continuation or `drive`'s
/// work, as `jit_call_native` does after a switch.
#[cold]
#[inline(never)]
unsafe extern "C-unwind" fn jit_landed_slow(rt: *const State<'static>) -> NativeRet {
    let ctx = unsafe { Context::from_state(rt) };
    crate::vm::stack::release_dead(ctx);
    let tp = ctx.thread_ptr();
    let t = unsafe { &mut *tp };
    let (w, win) = (t.top_base, t.top_base_index());
    let out = match t.transfer.take() {
        Some(err) => caught(ctx, tp, win, err),
        None => continued(ctx, tp, win),
    };
    let nc = unsafe { frame::native_closure(w) };
    shim_drive(ctx, w, nc, out)
}

/// Box an integer outside i32.
pub(crate) extern "C" fn jit_box_i64(rt: *const State<'static>, v: i64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    Value::integer(ctx.mutation(), v).to_raw()
}

/// Land a call's `nret` results at `values` into `R[a..]`: `c - 1` of them,
/// or all with `top` set for MULTRET (`c == 0`).
pub(crate) extern "C" fn jit_land(
    thread: *mut ThreadState<'static>,
    base: *mut Value<'static>,
    a: usize,
    values: *const Value<'static>,
    nret: usize,
    c: usize,
) {
    unsafe {
        let dst = base.add(a);
        let wanted = if c == 0 { nret } else { c - 1 };
        land_results(dst, values, nret, wanted);
        if c == 0 {
            let ts = &mut *thread;
            ts.top = ts.slot_index(dst) + wanted;
        }
    }
}

// --- builtins -------------------------------------------

/// `type(v)`: the interned name.
pub(crate) extern "C" fn jit_type(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    Value::string(LuaString::new(ctx, v.type_name().as_bytes())).to_raw()
}

/// `getmetatable(v)`, its `__metatable` field shadowing it.
pub(crate) extern "C" fn jit_getmetatable(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    match ctx.metatable_of(v) {
        Some(mt) => {
            let prot = mt.raw_get(Value::string(ctx.symbols().metatable));
            if prot.is_nil() {
                Value::table(mt)
            } else {
                prot
            }
            .to_raw()
        }
        None => Value::nil().to_raw(),
    }
}

/// `setmetatable(t, mt)` on a table without one, as `ff_setmetatable`; the
/// builtin does the rest (a protected metatable, a nil one, errors).
pub(crate) extern "C" fn jit_setmetatable(rt: *const State<'static>, t: u64, mt: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (tv, mt) = unsafe { (Value::from_raw(t), Value::from_raw(mt)) };
    let (Some(t), Some(mt)) = (tv.get_table(), mt.get_table()) else {
        return HELPER_FAIL_VAL;
    };
    if t.set_metatable_fast(ctx.mutation(), mt, ctx.symbols())
        .is_none()
    {
        if t.metatable().is_some() {
            return HELPER_FAIL_VAL;
        }
        t.set_metatable(ctx, Some(mt));
    }
    tv.to_raw()
}

/// `rawget(t, k)`.
pub(crate) extern "C" fn jit_rawget(t: u64, k: u64) -> u64 {
    let (t, k) = unsafe { (Value::from_raw(t), Value::from_raw(k)) };
    match t.get_table() {
        Some(t) => t.raw_get(k).to_raw(),
        None => HELPER_FAIL_VAL,
    }
}

/// `rawset(t, k, v)`: `t`, or the builtin's error.
pub(crate) extern "C" fn jit_rawset(rt: *const State<'static>, t: u64, k: u64, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let (tv, k, v) = unsafe { (Value::from_raw(t), Value::from_raw(k), Value::from_raw(v)) };
    let Some(t) = tv.get_table() else {
        return HELPER_FAIL_VAL;
    };
    if k.is_nil() || k.get_float().is_some_and(f64::is_nan) {
        return HELPER_FAIL_VAL;
    }
    t.raw_set_keyed(ctx, k, v);
    tv.to_raw()
}

/// `rawlen(v)` of a table or string.
/// The table `v` is when `table.insert` and `table.remove` would access it
/// raw.
fn raw_list<'gc>(v: u64) -> Option<Table<'gc>> {
    let t = unsafe { Value::from_raw(v) }.get_table()?;
    let mm = MetamethodBits::INDEX | MetamethodBits::NEWINDEX | MetamethodBits::LEN;
    (!t.shape().has_any_mm(mm)).then_some(t)
}

/// `table.insert(t, v)`, appending.
pub(crate) extern "C" fn jit_tinsert(rt: *const State<'static>, t: u64, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let Some(t) = raw_list(t) else {
        return HELPER_FAIL_VAL;
    };
    let e = (t.raw_len() as i64).wrapping_add(1);
    t.raw_set(ctx, Value::integer(ctx.mutation(), e), unsafe {
        Value::from_raw(v)
    });
    Value::nil().to_raw()
}

/// `table.remove(t)`: `t[#t]`, cleared (`t[0]` for an empty list, as the
/// builtin's).
pub(crate) extern "C" fn jit_tremove(rt: *const State<'static>, t: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let Some(t) = raw_list(t) else {
        return HELPER_FAIL_VAL;
    };
    let k = Value::integer(ctx.mutation(), t.raw_len() as i64);
    let v = t.raw_get(k);
    t.raw_set(ctx, k, Value::nil());
    v.to_raw()
}

pub(crate) extern "C" fn jit_rawlen(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    let n = if let Some(s) = v.get_string() {
        s.len() as i64
    } else if let Some(t) = v.get_table() {
        t.raw_len() as i64
    } else {
        return HELPER_FAIL_VAL;
    };
    Value::integer(ctx.mutation(), n).to_raw()
}

/// `tostring(v)` without a `__tostring` to call.
pub(crate) extern "C" fn jit_tostring(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    if !ctx.mm_of(v, MetamethodBits::TOSTRING).is_nil() {
        return HELPER_FAIL_VAL;
    }
    Value::string(crate::builtin::util::basic_tostring(ctx, v)).to_raw()
}

/// `tonumber(v)` with one argument.
pub(crate) extern "C" fn jit_tonumber(rt: *const State<'static>, v: u64) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let v = unsafe { Value::from_raw(v) };
    if v.get_integer().is_some() || v.get_float().is_some() {
        return v.to_raw();
    }
    let Some(s) = v.get_string() else {
        return Value::nil().to_raw();
    };
    crate::builtin::util::str_to_number(s.as_bytes())
        .map_or(Value::nil(), |n| n.into_value(ctx.mutation()))
        .to_raw()
}

/// The string whose payload is `p`.
fn payload_string<'gc>(p: u64) -> LuaString<'gc> {
    // SAFETY: compiled code passes a live string's payload.
    LuaString::from_inner(unsafe {
        Gc::from_ptr(p as usize as *const crate::env::string::StringData)
    })
}

/// `string.sub(s, i, j)`, `j` -1 when absent.
pub(crate) extern "C" fn jit_strsub(rt: *const State<'static>, s: u64, i: i32, j: i32) -> u64 {
    let ctx = unsafe { Context::from_state(rt) };
    let bytes = payload_string(s).as_bytes();
    let len = bytes.len();
    let start = crate::builtin::posrelat(i.into(), len).max(1);
    let end = crate::builtin::posrelat(j.into(), len).min(len as i64);
    let r = if start <= end {
        &bytes[(start - 1) as usize..end as usize]
    } else {
        &[][..]
    };
    Value::string(LuaString::new(ctx, r)).to_raw()
}

/// `string.byte(s, i)`'s one result: the byte, or nil out of range.
pub(crate) extern "C" fn jit_strbyte(s: u64, i: i32) -> u64 {
    let bytes = payload_string(s).as_bytes();
    let k = crate::builtin::posrelat(i.into(), bytes.len());
    match (k >= 1).then(|| bytes.get(k as usize - 1)).flatten() {
        Some(&b) => Value::small(b as i32).to_raw(),
        None => Value::nil().to_raw(),
    }
}
