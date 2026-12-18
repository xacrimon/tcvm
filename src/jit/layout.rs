//! Offsets of the runtime fields compiled code reads, derived with
//! `offset_of!` (`Runtime` and `JitRuntime` are not `repr(C)`, so they are per
//! build), with tests against live objects.

use std::mem::offset_of;

use crate::dmm::Gc;
use crate::dmm::lock::RefLock;
use crate::env::function::FN_LUA;
use crate::env::table::TableState;
use crate::jit::state::JitRuntime;
use crate::lua::State;
use crate::vm::dispatch::Runtime;

/// `State.jit` from the `rt` register.
const JIT: usize = offset_of!(State<'static>, jit);
/// The pointer to the exit register image.
pub(crate) const EXIT_REGS: usize = JIT + offset_of!(JitRuntime, exit_regs);
/// The thread's level record and native stack bounds, from the `thread`
/// register.
pub(crate) const RECORD: usize = offset_of!(crate::env::thread::ThreadState<'static>, record);
pub(crate) const NATIVE_LIMIT: usize =
    offset_of!(crate::env::thread::ThreadState<'static>, native_limit);
/// The running thread's pointer, from `rt`: where x86-64, whose handlers
/// take no `thread`, finds it.
#[cfg(target_arch = "x86_64")]
pub(crate) const RT_THREAD: usize =
    offset_of!(State<'static>, rt) + offset_of!(Runtime<'static>, thread);
/// `ThreadState::shim`, from the `thread` register.
pub(crate) const SHIM: usize = offset_of!(crate::env::thread::ThreadState<'static>, shim);
/// `JitRuntime::level_ret`, `level_land` and `jump_target`, from `rt`.
pub(crate) const LEVEL_RET: usize = JIT + offset_of!(JitRuntime, level_ret);
pub(crate) const LEVEL_LAND: usize = JIT + offset_of!(JitRuntime, level_land);
pub(crate) const JUMP_TARGET: usize = JIT + offset_of!(JitRuntime, jump_target);
/// `JitRuntime::enter` and `jit_enter`, the handlers a level call runs.
pub(crate) const ENTER: usize = JIT + offset_of!(JitRuntime, enter);
pub(crate) const JIT_ENTER: usize = JIT + offset_of!(JitRuntime, jit_enter);
/// A missed direct call's: its handler, and the continuation it writes.
pub(crate) const ENTER_KNOWN: usize = JIT + offset_of!(JitRuntime, jit_enter_known);
pub(crate) const RET_BITS: usize = JIT + offset_of!(JitRuntime, ret_bits);
/// `JitRuntime::native_act`, what a native's adapter runs in a level.
pub(crate) const NATIVE_ACT: usize = JIT + offset_of!(JitRuntime, native_act);
/// The runtime register's value for `ctx` (the `State`'s address), and the
/// word at `off` from it.
pub(crate) fn rt_word(ctx: crate::lua::Context<'_>) -> usize {
    ctx.jit() as *const JitRuntime as usize - JIT
}

pub(crate) fn rt_read(ctx: crate::lua::Context<'_>, off: usize) -> usize {
    // SAFETY: `off` is a field offset of the `State`.
    unsafe { ((rt_word(ctx) + off) as *const usize).read() }
}

/// The pointer to the arena's `Metrics`.
pub(crate) const METRICS: usize =
    offset_of!(State<'static>, rt) + offset_of!(Runtime<'static>, metrics);
/// The allocation counter and threshold pair inside `Metrics`.
pub(crate) const GC_CHECK: usize = crate::dmm::metrics::Metrics::GC_CHECK_OFFSET;

/// The end of the running thread's stack, from the `thread` register.
pub(crate) const THREAD_STACK_END: usize =
    offset_of!(crate::env::thread::ThreadState<'static>, stack_end);

/// The running thread's first slot and its `top`, from the `thread`
/// register.
pub(crate) const THREAD_STACK: usize = crate::env::thread::STACK_PTR_OFFSET;
pub(crate) const THREAD_TOP: usize = offset_of!(crate::env::thread::ThreadState<'static>, top);

/// A table's `TableState` from its lock (a table value's payload).
const T_STATE: usize = RefLock::<TableState<'static>>::TRAILING_FROM_LOCK
    - RefLock::<TableState<'static>>::TRAILING_FROM_INNER;
pub(crate) const T_SHAPE: usize = T_STATE + TableState::SHAPE_OFFSET;
pub(crate) const T_SPILL: usize = T_STATE + TableState::SPILL_OFFSET;
pub(crate) const T_ARRAY: usize = T_STATE + TableState::ARRAY_OFFSET;
pub(crate) const T_ASIZE: usize = T_STATE + TableState::ASIZE_OFFSET;
pub(crate) const T_LEN_HINT: usize = T_STATE + TableState::LEN_HINT_OFFSET;
/// A table's `aux` cell (null without one), and from it how many keys
/// each hash part holds.
pub(crate) const T_AUX: usize = T_STATE + TableState::AUX_OFFSET;
pub(crate) const AUX_INTS: usize = TableState::AUX_INTS_OFFSET;

/// A table's inline named slots, the values trailing its state.
pub(crate) const T_INLINE: usize = RefLock::<TableState<'static>>::TRAILING_FROM_LOCK;
/// A table's GC header (bit 0: gray, no barrier needed) before its lock.
pub(crate) const T_HEADER: i32 =
    -(Gc::<'static, RefLock<TableState<'static>>>::VALUE_OFFSET as i32);

pub(crate) const FN_NUM_PARAMS: usize =
    FN_LUA + offset_of!(crate::env::function::LuaClosure<'static>, num_params);
pub(crate) const FN_IS_VARARG: usize =
    FN_LUA + offset_of!(crate::env::function::LuaClosure<'static>, is_vararg);
/// A Lua closure's prototype pointer (a `Gc`, so the box), and from that
/// box the prototype's fast entry.
pub(crate) const FN_PROTO: usize =
    FN_LUA + offset_of!(crate::env::function::LuaClosure<'static>, proto);
pub(crate) const PROTO_FAST: usize =
    Gc::<'static, crate::env::function::Prototype<'static>>::VALUE_OFFSET
        + offset_of!(crate::env::function::Prototype<'static>, jit_fast);
const _: () = assert!(
    size_of::<crate::env::function::NativeClosure<'static>>()
        <= offset_of!(crate::env::function::FunctionKind<'static>, Native.0) + FN_IS_VARARG
);

// A header word is a `u64` slot of the value stack.
const _: () = assert!(size_of::<crate::env::value::Value<'static>>() == 8);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lua;

    #[test]
    fn offsets_match_reality() {
        let mut lua = Lua::new();
        lua.enter(|ctx| {
            let base = ctx.jit() as *const JitRuntime as usize;
            let state = (ctx.jit() as *const JitRuntime as usize) - JIT;
            assert_eq!(base - state, JIT);
            let regs = unsafe { ((state + EXIT_REGS) as *const *mut u64).read() };
            assert_eq!(regs, ctx.jit().exit_regs);
            let metrics = unsafe { ((state + METRICS) as *const usize).read() };
            assert_ne!(metrics, 0);
        });
    }

    #[test]
    fn table_fields() {
        use crate::env::value::Value;
        use crate::env::{MetamethodBits, MtCache};
        let mut lua = Lua::new();
        lua.load_all();
        let ex = lua
            .try_enter(|ctx| {
                let src = "local t = setmetatable({10, 20, 30, x = 1}, {__index = {}, __add = print}) return t";
                Ok::<_, crate::LoadError>(ctx.stash(crate::Executor::start(
                    ctx,
                    ctx.load(src, None)?,
                    (),
                )))
            })
            .unwrap();
        lua.finish(&ex).unwrap();
        lua.enter(|ctx| {
            let v: Value = ctx.fetch(&ex).take_result(ctx).unwrap();
            let t = v.get_table().unwrap();
            let lock = (v.to_raw() & crate::env::value::PAYLOAD_MASK) as usize;
            let word = |off: usize| unsafe { ((lock + off) as *const u64).read() };
            let shape = t.shape();
            assert_eq!(word(T_SHAPE), shape.as_word());
            let asize = unsafe { ((lock + T_ASIZE) as *const u32).read() } as usize;
            assert!(asize >= 4);
            let arr = word(T_ARRAY) as *const Value;
            assert_eq!(unsafe { arr.add(2).read() }.get_small(), Some(20));
            let class: MtCache = shape.mt_cache().unwrap();
            let cw = class.as_word() as usize;
            let bits = unsafe { ((cw + MtCache::BITS_OFFSET) as *const u32).read() };
            assert!(bits & MetamethodBits::INDEX.bits() != 0);
            let index = unsafe { ((cw + MtCache::INDEX_OFFSET) as *const Value).read() };
            assert!(index.get_table().is_some());
            let sw = word(T_SHAPE) as usize;
            let class_word =
                unsafe { ((sw + crate::env::Shape::MT_CACHE_OFFSET) as *const usize).read() };
            assert_eq!(class_word, cw);
            let header = unsafe { ((lock as isize + T_HEADER as isize) as *const u64).read() };
            assert_eq!(header & 1 != 0, Gc::is_gray(t.inner()));
        });
    }

    #[test]
    fn table_key_counts() {
        use crate::env::value::Value;
        let mut lua = Lua::new();
        lua.load_all();
        let ex = lua
            .try_enter(|ctx| {
                let src = "local a = {1, 2, 3} local b = {1, 2, 3} b[100] = 5 b[1000] = 7 \
                           local c = {1, [true] = 1, [false] = 2} \
                           local d = {} for i = 1, 300 do d['k' .. i] = i end \
                           return {a, b, c, d}";
                Ok::<_, crate::LoadError>(ctx.stash(crate::Executor::start(
                    ctx,
                    ctx.load(src, None)?,
                    (),
                )))
            })
            .unwrap();
        lua.finish(&ex).unwrap();
        lua.enter(|ctx| {
            let v: Value = ctx.fetch(&ex).take_result(ctx).unwrap();
            let all = v.get_table().unwrap();
            // Null without a cell, else the integer part's count from it.
            let ints = |i: i32| {
                let t = all.raw_get(Value::small(i));
                let lock = (t.to_raw() & crate::env::value::PAYLOAD_MASK) as usize;
                let aux = unsafe { ((lock + T_AUX) as *const usize).read() };
                (aux != 0).then(|| unsafe { ((aux + AUX_INTS) as *const usize).read() })
            };
            assert_eq!(ints(1), None);
            assert_eq!(ints(2), Some(2));
            assert_eq!(ints(3), Some(0));
            assert_eq!(ints(4), Some(0));
        });
    }

    #[test]
    fn upvalue_cell_value_pointer() {
        use crate::dmm::Gc;
        use crate::env::function::UpvalueCell;
        use crate::env::value::Value;
        let mut lua = Lua::new();
        lua.enter(|ctx| {
            let cell = UpvalueCell::new_closed(ctx.mutation(), Value::small(7));
            // What an upvalue slot holds: the cell's box.
            let boxed = Gc::erased_ptr(cell) as usize;
            let v = unsafe { ((boxed + UpvalueCell::V_OFFSET) as *const *const Value).read() };
            assert_eq!(unsafe { v.read() }.get_small(), Some(7));
        });
    }

    #[test]
    fn fn_kind_niche() {
        use crate::env::value::Value;
        let mut lua = Lua::new();
        lua.load_all();
        let ex = lua
            .try_enter(|ctx| {
                let src = "return {print, function(a, b) return a end, function(...) end}";
                Ok::<_, crate::LoadError>(ctx.stash(crate::Executor::start(
                    ctx,
                    ctx.load(src, None)?,
                    (),
                )))
            })
            .unwrap();
        lua.finish(&ex).unwrap();
        lua.enter(|ctx| {
            let v: Value = ctx.fetch(&ex).take_result(ctx).unwrap();
            let t = v.get_table().unwrap();
            // What compiled code reads: a function value's payload.
            let fun = |i: i32| {
                let f = t.raw_get(Value::small(i));
                let p = (f.to_raw() & crate::env::value::PAYLOAD_MASK) as usize;
                assert_eq!(p, Gc::as_ptr(f.get_function().unwrap().inner()) as usize);
                p
            };
            let byte = |p: usize, off: usize| unsafe { ((p + off) as *const u8).read() };
            assert!(byte(fun(1), FN_IS_VARARG) > 1);
            let fixed = fun(2);
            assert_eq!(byte(fixed, FN_IS_VARARG), 0);
            assert_eq!(byte(fixed, FN_NUM_PARAMS), 2);
            assert_eq!(byte(fun(3), FN_IS_VARARG), 1);
            let lf = t
                .raw_get(Value::small(2))
                .get_function()
                .unwrap()
                .as_lua()
                .unwrap();
            let proto = unsafe { ((fixed + FN_PROTO) as *const usize).read() };
            lf.proto.jit_fast.set(0x1234);
            assert_eq!(
                unsafe { ((proto + PROTO_FAST) as *const usize).read() },
                0x1234
            );
            lf.proto.jit_fast.set(0);
        });
    }

    #[test]
    fn string_length() {
        use crate::env::string::LuaString;
        use crate::env::value::Value;
        let mut lua = Lua::new();
        lua.enter(|ctx| {
            let s = LuaString::new(ctx, b"hello, world");
            let p = (Value::string(s).to_raw() & crate::env::value::PAYLOAD_MASK) as usize;
            let len = unsafe { ((p + LuaString::LEN_OFFSET) as *const usize).read() };
            assert_eq!(len, 12);
        });
    }

    #[test]
    fn named_slots_and_keys() {
        use crate::env::value::Value;
        let mut lua = Lua::new();
        lua.load_all();
        let ex = lua
            .try_enter(|ctx| {
                // More fields than any inline capacity, so some spill.
                let mut src = String::from("local t = {}");
                for i in 0..40 {
                    src += &format!(" t.k{i} = {i}");
                }
                src += " return t";
                Ok::<_, crate::LoadError>(ctx.stash(crate::Executor::start(
                    ctx,
                    ctx.load(src.as_str(), None)?,
                    (),
                )))
            })
            .unwrap();
        lua.finish(&ex).unwrap();
        lua.enter(|ctx| {
            let v: Value = ctx.fetch(&ex).take_result(ctx).unwrap();
            let t = v.get_table().unwrap();
            let lock = (v.to_raw() & crate::env::value::PAYLOAD_MASK) as usize;
            let rd = |a: usize| unsafe { (a as *const u64).read() } as usize;
            let shape = t.shape();
            let sw = rd(lock + T_SHAPE);
            assert_eq!(sw as u64, shape.as_word());
            // Slots in the order the keys were added.
            let n = 40;
            let cap = shape.inline_cap() as usize;
            assert!(cap < n);
            for i in 0..n {
                let at = if i < cap {
                    lock + T_INLINE + 8 * i
                } else {
                    rd(lock + T_SPILL) + 8 * (i - cap)
                };
                let v = unsafe { (at as *const Value).read() };
                assert_eq!(v.get_small(), Some(i as i32));
            }
        });
    }
}
