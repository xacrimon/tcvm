//! Outer Lua API. Wraps the GC arena and exposes a small surface for
//! instantiating an interpreter, loading Lua source, and calling functions
//! from Rust.

mod context;
mod convert;
mod error;
mod executor;
pub(crate) mod stash;

pub use context::Context;
pub use convert::{FromMultiValue, FromValue, IntoMultiValue, IntoValue};
pub(crate) use error::bare_io_msg;
pub use error::{LoadError, RuntimeError, SyntaxError, TypeError};
pub use executor::{Executor, ExecutorMode, StepResult};
pub use stash::{
    Fetchable, Stashable, StashedError, StashedExecutor, StashedFunction, StashedTable,
    StashedThread, StashedValue,
};

use crate::builtin;
use crate::dmm::Rootable;
use crate::dmm::arena::{CollectionPhase, MarkedArena};
use crate::dmm::{Arena, Collect, DynamicRootSet, Gc, Lock, Mutation};
use crate::env::shape::{INLINE_CAPS, MtClasses, Shape};
use crate::env::string::Interner;
use crate::env::value::ValueKind;
use crate::env::{Function, Symbols, Table};
use crate::vm::abi::Handler;
use crate::vm::dispatch::Runtime;

/// Root object of the GC arena and the interpreter's runtime. `repr(C)` with
/// the dispatch tables first, so a `Context` (a reference to it) is also the
/// table base the dispatch tail indexes.
#[derive(Collect)]
#[collect(internal, no_drop)]
#[repr(C)]
pub struct State<'gc> {
    /// Indexed by opcode byte.
    #[collect(require_static)]
    pub(crate) dispatch: [Handler; 256],
    /// CALL continuations by the `returns` operand (0 = MULTRET).
    #[collect(require_static)]
    pub(crate) rets: [Handler; 256],
    pub(crate) rt: Runtime<'gc>,
    #[cfg(jit)]
    #[collect(require_static)]
    pub(crate) jit: crate::jit::state::JitRuntime,
    /// Root shapes by inline capacity (`INLINE_CAPS`). Each anchors a
    /// transition tree, so two tables of one capacity that grow through the
    /// same key sequence converge on the same shape pointer.
    pub(crate) root_shapes: [Shape<'gc>; INLINE_CAPS.len()],
    /// Shared dict-mode sentinel for tables migrating to dict mode
    /// while carrying no metatable. Tables with a metatable use the
    /// per-`MtCache` sentinel via `MtCache::ensure_dict_sentinel`.
    pub(crate) empty_dict_sentinel: Shape<'gc>,
    /// Metatable classes by content (`Table::ensure_mt_cache`).
    pub(crate) mt_classes: MtClasses<'gc>,
    /// Globally-interned ambient `LuaString` symbols (metamethod names
    /// and friends). Accessed via `Context::symbols()`.
    pub(crate) symbols: Symbols<'gc>,
    pub(crate) globals: Table<'gc>,
    /// Every opened library and required module by name (PUC's registry
    /// `_LOADED`): `package.loaded` until a script reassigns that field.
    pub(crate) loaded: Table<'gc>,
    /// PUC's registry `_PRELOAD`, as `loaded` is to `package.loaded`.
    #[cfg(feature = "lib-package")]
    pub(crate) preload: Table<'gc>,
    pub(crate) roots: DynamicRootSet<'gc>,
    pub(crate) interner: Interner<'gc>,
    /// Metatables shared by all values of a type that has no per-value one
    /// (PUC's `G(L)->mt`); see `type_metatable`.
    pub(crate) type_metatables: [Gc<'gc, TypeMt<'gc>>; 6],
    /// The `next` that `pairs` returns, and the iterator `ipairs` does:
    /// `TFORCALL` walks a table itself when its loop's iterator is one.
    pub(crate) next: Function<'gc>,
    pub(crate) ipairs_iter: Function<'gc>,
    /// The function of the native frames the unwinder runs a message handler
    /// or `__close` calls from.
    pub(crate) unwind: Function<'gc>,
    /// The last epoch an async native got (see `ThreadState::local_epoch`).
    #[collect(require_static)]
    pub(crate) epoch: std::cell::Cell<u32>,
    /// The waker of the step in progress, null outside one: what an async
    /// native's future waits on the host with.
    #[collect(require_static)]
    pub(crate) waker: std::cell::Cell<*const std::task::Waker>,
    /// Scratch for building strings (`Context::with_buf`).
    #[collect(require_static)]
    pub(crate) buf: std::cell::Cell<Vec<u8>>,
    /// Where threads get their stacks (`vm::stack`).
    #[collect(require_static)]
    pub(crate) stacks: std::rc::Rc<crate::vm::stack::StackPool>,
}

/// The metatable a type shares (`State::type_metatable`), and the regions
/// that assume it (`jit::deps`). The metatable's word is first: compiled
/// code reads it there (`jit::layout::TYPE_MT`).
#[derive(Collect)]
#[collect(internal, no_drop)]
#[repr(C)]
pub(crate) struct TypeMt<'gc> {
    pub(crate) mt: Lock<Option<Table<'gc>>>,
    #[cfg(jit)]
    pub(crate) deps: crate::jit::deps::DepSlot<'gc>,
}

impl<'gc> TypeMt<'gc> {
    #[inline]
    pub(crate) fn get(&self) -> Option<Table<'gc>> {
        self.mt.get()
    }

    /// Store `mt`, invalidating the regions that assumed the old one.
    pub(crate) fn set(this: Gc<'gc, Self>, mc: &Mutation<'gc>, mt: Option<Table<'gc>>) {
        #[cfg(jit)]
        crate::jit::deps::invalidate(mc, &this.deps, u64::MAX);
        let _ = Gc::write(mc, this);
        // SAFETY: the barrier ran above.
        unsafe { this.mt.as_cell() }.set(mt);
    }

    /// Note that `region` assumes this type's metatable stays.
    #[cfg(jit)]
    pub(crate) fn depend(
        this: Gc<'gc, Self>,
        mc: &Mutation<'gc>,
        region: Gc<'gc, crate::jit::region::Region<'gc>>,
    ) {
        crate::jit::deps::add(mc, this, &this.deps, region, 1);
    }
}

impl<'gc> State<'gc> {
    /// The metatable slot shared by every value of `kind`, which must not be
    /// table or userdata.
    #[inline]
    pub(crate) fn type_metatable(&self, kind: ValueKind) -> Gc<'gc, TypeMt<'gc>> {
        let slot = match kind {
            ValueKind::Nil => 0,
            ValueKind::Boolean => 1,
            ValueKind::Integer | ValueKind::Float => 2,
            ValueKind::String => 3,
            ValueKind::Function => 4,
            ValueKind::Thread => 5,
            ValueKind::Table | ValueKind::Userdata => unreachable!("per-value metatable"),
        };
        self.type_metatables[slot]
    }
}

/// A Lua runtime instance.
pub struct Lua {
    arena: Arena<Rootable![State<'_>]>,
    /// `TCVM_GC_STRESS=N`: collect at every `enter`'s end, which the
    /// collector checks reach every N bytes allocated; a full collection
    /// every eighth time.
    #[cfg(feature = "tcvm-dev")]
    stress: Option<(usize, std::cell::Cell<u32>)>,
}

/// A [`Lua`] that may move to another thread: [`Lua::into_send`], then
/// [`into_inner`](Self::into_inner) there.
pub struct SendLua(Lua);

// SAFETY: `Lua::into_send`'s contract.
unsafe impl Send for SendLua {}

impl SendLua {
    pub fn into_inner(self) -> Lua {
        self.0
    }
}

impl Default for Lua {
    fn default() -> Self {
        Self::new()
    }
}

impl Lua {
    /// Wrap `self` to move it to another thread.
    ///
    /// # Safety
    /// Nothing that stays on this thread shares state that is not thread-safe
    /// with the `Lua`: no stash handle of it (`Stashed*`, which are `!Send`)
    /// and no clone of an async native's `Cx` lives on, and no `Rc`, `Cell`
    /// or other `!Send` value held by a userdata payload or an async native's
    /// future is shared with this thread.
    pub unsafe fn into_send(self) -> SendLua {
        SendLua(self)
    }

    pub fn new() -> Self {
        let arena = Arena::<Rootable![State<'_>]>::new(|mc: &Mutation<'_>| {
            let root_shapes = INLINE_CAPS.map(|cap| Shape::root_empty(mc, cap));
            let empty_dict_sentinel = Shape::dict_sentinel(mc, None, false);
            let interner = Interner::new(mc);
            let symbols = Symbols::intern_all(mc, &interner);
            let rt = Runtime::new(mc.metrics());
            State {
                #[cfg(feature = "tcvm-dev")]
                dispatch: crate::vm::stats::table(rt.stats.on()),
                #[cfg(not(feature = "tcvm-dev"))]
                dispatch: crate::vm::dispatch::TABLE,
                rets: crate::vm::dispatch::RETS,
                rt,
                #[cfg(jit)]
                jit: crate::jit::state::JitRuntime::new(),
                root_shapes,
                empty_dict_sentinel,
                mt_classes: MtClasses::new(mc),
                symbols,
                globals: {
                    let t = Table::new_with_shape(mc, root_shapes[0]);
                    t.inner().borrow_mut(mc).watch(mc);
                    t
                },
                loaded: Table::new_with_shape(mc, root_shapes[0]),
                #[cfg(feature = "lib-package")]
                preload: Table::new_with_shape(mc, root_shapes[0]),
                roots: DynamicRootSet::new(mc),
                interner,
                type_metatables: std::array::from_fn(|_| {
                    Gc::new(
                        mc,
                        TypeMt {
                            mt: Lock::new(None),
                            #[cfg(jit)]
                            deps: Lock::new(None),
                        },
                    )
                }),
                next: Function::new_native(mc, builtin::lua_next, &[]),
                ipairs_iter: Function::new_cont(mc, builtin::ipairs_aux, &[]),
                unwind: Function::new_native(mc, crate::vm::unwind::unwind_native, &[]),
                epoch: std::cell::Cell::new(0),
                waker: std::cell::Cell::new(std::ptr::null()),
                buf: std::cell::Cell::new(Vec::new()),
                stacks: crate::vm::stack::StackPool::new(),
            }
        });
        Lua {
            arena,
            #[cfg(feature = "tcvm-dev")]
            stress: std::env::var("TCVM_GC_STRESS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .map(|n| (n, std::cell::Cell::new(0))),
        }
    }

    /// Collect once memory in use is past the heap limit, then re-arm the
    /// interpreter's check.
    fn collect_debt(&mut self) {
        #[cfg(feature = "tcvm-dev")]
        if let Some((n, count)) = &self.stress {
            let (n, k) = (*n, count.get().wrapping_add(1));
            count.set(k);
            if self.arena.collection_phase() != CollectionPhase::Sleeping {
                self.finalize_and_sweep();
            }
            if k % 8 == 0 {
                self.arena.force_full_collection();
            } else {
                self.arena.force_minor_collection();
            }
            self.finalize_and_sweep();
            self.arena.metrics().set_gc_check_in(n);
            return;
        }
        if self.arena.metrics().allocation_debt() > 0.0 {
            self.finalize_and_sweep();
        }
        self.arena.metrics().arm_gc_check();
    }

    /// Run the current cycle, or a new one if the collector sleeps: mark to
    /// completion, settle weak tables, feedback and the interner, and sweep, with no
    /// mutation in between: an object allocated and dropped there would be
    /// freed while still held by them.
    fn finalize_and_sweep(&mut self) {
        // A resurrected value can hold further ephemeron keys, so mark and
        // rerun until a pass resurrects nothing.
        while self.marked().finalize(|fc, _| Table::converge_weak(fc)) {}
        self.marked().finalize(|fc, root| {
            Table::clear_weak(fc);
            crate::env::shape::MtCache::retire_dead(fc);
            crate::env::Prototype::clear_dead_feedback(fc);
            fc.clear_deferred();
            root.interner.prune(fc);
        });
        self.marked().sweep();
    }

    fn marked(&mut self) -> MarkedArena<'_, Rootable![State<'_>]> {
        self.arena.finish_marking()
    }

    /// The native stack size of threads that get their stack from now on,
    /// 1 MB by default. Calls past it, less headroom for natives, run in the
    /// interpreter.
    pub fn set_stack_size(&mut self, bytes: usize) {
        self.arena
            .mutate(|_, root| root.stacks.set_native_size(bytes));
    }

    /// Turn the JIT on or off for what runs from now on; installed regions
    /// stay. A no-op in a build without the JIT.
    pub fn set_jit(&mut self, on: bool) {
        cfg_select! {
            jit => self.arena.mutate_root(|_, root| {
                root.jit.config.enabled = on;
                // `jit_hot` parks the mask while the JIT is off.
                if on {
                    root.jit
                        .call_mask
                        .set(root.jit.config.hot_call() as u64 - 1);
                }
            }),
            _ => {
                let _ = on;
            }
        }
    }

    /// Drop `TCVM_GC_STRESS`'s extra collections, for a test that counts
    /// what one collection frees.
    #[cfg(feature = "tcvm-dev")]
    pub fn stop_gc_stress(&mut self) {
        self.stress = None;
    }

    /// `TCVM_GC_STRESS=n` from now on, for a test that needs collections
    /// at every chance.
    #[cfg(feature = "tcvm-dev")]
    pub fn set_gc_stress(&mut self, n: usize) {
        self.stress = (n > 0).then(|| (n, std::cell::Cell::new(0)));
    }

    /// How many compiles failed on a verifier or backend error rather than
    /// refusing the code.
    #[cfg(feature = "tcvm-dev")]
    pub fn jit_internal_errors(&mut self) -> u32 {
        cfg_select! {
            jit => self.arena.mutate(|_, root| root.jit.internal_errors.get()),
            _ => 0,
        }
    }

    /// Count what runs from now on, or stop (`vm::stats`; `TCVM_STATS` counts
    /// from the start).
    #[cfg(feature = "tcvm-dev")]
    pub fn set_stats(&mut self, on: bool) {
        self.arena.mutate_root(|_, root| {
            root.rt.stats.set_on(on);
            root.dispatch = crate::vm::stats::table(on);
        });
    }

    /// The counts so far, in `TCVM_STATS`'s format.
    #[cfg(feature = "tcvm-dev")]
    pub fn stats(&mut self) -> String {
        self.arena.mutate(|_, root| root.rt.stats.report())
    }

    /// Turn inlining on or off for regions compiled from now on: tests of the
    /// call protocol keep their calls real whatever the inliner takes.
    #[cfg(feature = "tcvm-dev")]
    pub fn set_jit_inline(&mut self, on: bool) {
        cfg_select! {
            jit => self
                .arena
                .mutate_root(|_, root| root.jit.config.dev.inline = on),
            _ => {
                let _ = on;
            }
        }
    }

    /// Compile the opcode named `op` as an exit from now on, as one without
    /// code: tests of those exits outlive the opcodes that lack it.
    #[cfg(feature = "tcvm-dev")]
    pub fn set_jit_unsupported(&mut self, op: &str) {
        let op = crate::instruction::Op::ALL.iter().find(|o| o.name() == op);
        let op = *op.expect("an opcode's name");
        cfg_select! {
            jit => self
                .arena
                .mutate_root(|_, root| root.jit.config.dev.unsupported = Some(op)),
            _ => {
                let _ = op;
            }
        }
    }

    /// The invocations of a function and the iterations of a loop before
    /// compiling, from now on (`TCVM_JIT_HOT_CALL`, `TCVM_JIT_HOT_LOOP`): 1
    /// compiles at the first count.
    #[cfg(feature = "tcvm-dev")]
    pub fn set_jit_hot(&mut self, call: u16, r#loop: u16) {
        cfg_select! {
            jit => self.arena.mutate_root(|_, root| {
                let jit = &mut root.jit;
                jit.config.dev.hot_call =
                    call.max(1).checked_next_power_of_two().unwrap_or(1 << 15);
                jit.config.dev.hot_loop = r#loop.max(1);
                // `jit_hot` parks the mask while the JIT is off.
                if jit.config.enabled {
                    jit.call_mask.set(jit.config.hot_call() as u64 - 1);
                }
                for counter in &jit.hot {
                    counter.set(jit.config.hot_loop());
                }
            }),
            _ => {
                let _ = (call, r#loop);
            }
        }
    }

    /// Force a full garbage-collection cycle (mark + sweep) to completion.
    /// Exposed mainly as a GC-soundness test/debug hook; a real
    /// `collectgarbage("collect")` would route here.
    pub fn collect_all(&mut self) {
        // A cycle already under way keeps everything it has marked, so finish
        // it first (like `luaC_fullgc`).
        if self.arena.collection_phase() != CollectionPhase::Sleeping {
            self.finalize_and_sweep();
        }
        self.arena.force_full_collection();
        self.finalize_and_sweep();
    }

    /// Force a minor collection, which frees only what was allocated since
    /// the last collection. A GC-soundness test hook, like
    /// [`Lua::collect_all`].
    pub fn collect_young(&mut self) {
        if self.arena.collection_phase() != CollectionPhase::Sleeping {
            self.finalize_and_sweep();
        }
        self.arena.force_minor_collection();
        self.finalize_and_sweep();
    }

    /// Bytes currently held by live GC allocations. Only meaningful right
    /// after [`Lua::collect_all`]; otherwise it also counts garbage allocated
    /// since the last collection.
    pub fn live_bytes(&self) -> usize {
        self.arena.metrics().total_gc_allocation()
    }

    /// Run `f` inside the arena's mutation context, then collect if enough
    /// allocation debt has built up. Collection can only happen between
    /// `enter`s, so hosts that step an executor should step in separate ones.
    pub fn enter<F, T>(&mut self, f: F) -> T
    where
        F: for<'gc> FnOnce(Context<'gc>) -> T,
    {
        let r = self.arena.mutate(|mc, state| f(Context::new(mc, state)));
        self.collect_debt();
        r
    }

    /// `enter` variant that threads a `Result` through.
    pub fn try_enter<F, T, E>(&mut self, f: F) -> Result<T, E>
    where
        F: for<'gc> FnOnce(Context<'gc>) -> Result<T, E>,
    {
        self.enter(f)
    }

    /// Drive the executor until the main thread completes.
    ///
    /// Returns `Ok(())` when the main thread terminates with results
    /// (subsequent `take_result` succeeds). Returns
    /// [`RuntimeError::MainYielded`] if the main thread yielded to the
    /// host — `finish` has no way to surface yielded values, and a
    /// public host-side resume API isn't implemented yet.
    pub fn finish(&mut self, ex: &StashedExecutor) -> Result<(), RuntimeError> {
        self.drive(ex, |_, _| Ok(()))
    }

    /// [`finish`](Self::finish) for an async host: a step that waits on the
    /// host (an async native awaiting a host future) leaves the future
    /// pending until it is woken.
    pub async fn finish_async(&mut self, ex: &StashedExecutor) -> Result<(), RuntimeError> {
        std::future::poll_fn(|cx| {
            let step = self.try_enter(|ctx| -> Result<bool, RuntimeError> {
                Ok(match ctx.fetch(ex).step_waker(ctx, cx.waker())? {
                    StepResult::Done => true,
                    StepResult::Yielded(_) => return Err(RuntimeError::MainYielded),
                    StepResult::Pending => false,
                })
            });
            match step {
                Ok(true) => std::task::Poll::Ready(Ok(())),
                Ok(false) => std::task::Poll::Pending,
                Err(e) => std::task::Poll::Ready(Err(e)),
            }
        })
        .await
    }

    /// `finish` then take typed results from the executor.
    pub fn execute<R>(&mut self, ex: &StashedExecutor) -> Result<R, RuntimeError>
    where
        R: for<'gc> FromMultiValue<'gc>,
    {
        self.drive(ex, |executor, ctx| executor.take_result::<R>(ctx))
    }

    /// Step the executor until the main thread completes, then run `on_done`
    /// in the same `enter` as the final step so results are harvested
    /// without an intervening arena mutation.
    fn drive<R, F>(&mut self, ex: &StashedExecutor, on_done: F) -> Result<R, RuntimeError>
    where
        F: for<'gc> FnOnce(Executor<'gc>, Context<'gc>) -> Result<R, RuntimeError>,
    {
        enum Outcome<R> {
            Done(R),
            Yielded,
            Pending,
        }
        // Wrapped so the `FnOnce` can be borrowed by each iteration's closure.
        let mut on_done = Some(on_done);
        loop {
            // The enter-closure can't return `StepResult<'gc>` across the
            // arena boundary (it carries `'gc`-branded `Value`s), so reduce
            // to a `'static` outcome inside the closure.
            let outcome = self.try_enter(|ctx| -> Result<Outcome<R>, RuntimeError> {
                let executor = ctx.fetch(ex);
                Ok(match executor.step(ctx)? {
                    StepResult::Done => Outcome::Done(on_done.take().unwrap()(executor, ctx)?),
                    StepResult::Yielded(_) => Outcome::Yielded,
                    StepResult::Pending => Outcome::Pending,
                })
            })?;
            match outcome {
                Outcome::Done(r) => return Ok(r),
                Outcome::Yielded => return Err(RuntimeError::MainYielded),
                Outcome::Pending => continue,
            }
        }
    }

    /// Re-arm a yielded executor with new arguments and drive until the
    /// main thread completes.
    ///
    /// Returns `Ok(())` when the main thread terminates with results
    /// (subsequent `take_result` succeeds), or [`RuntimeError::MainYielded`]
    /// if the main thread yielded again.
    pub fn resume<A>(&mut self, ex: &StashedExecutor, args: A) -> Result<(), RuntimeError>
    where
        A: for<'gc> IntoMultiValue<'gc>,
    {
        self.try_enter(|ctx| {
            let executor = ctx.fetch(ex);
            executor.resume(ctx, args)
        })?;
        self.finish(ex)
    }

    pub fn load(&mut self, lib: Lib) {
        self.enter(|ctx| match lib {
            Lib::Basic => builtin::load_basic(ctx),
            #[cfg(feature = "lib-coroutine")]
            Lib::Coroutine => builtin::load_coroutine(ctx),
            #[cfg(feature = "lib-debug")]
            Lib::Debug => builtin::load_debug(ctx),
            #[cfg(feature = "lib-io")]
            Lib::Io => builtin::load_io(ctx),
            #[cfg(feature = "lib-math")]
            Lib::Math => builtin::load_math(ctx),
            #[cfg(feature = "lib-os")]
            Lib::Os => builtin::load_os(ctx),
            #[cfg(feature = "lib-package")]
            Lib::Package => builtin::load_package(ctx),
            #[cfg(feature = "lib-string")]
            Lib::String => builtin::load_string(ctx),
            #[cfg(feature = "lib-table")]
            Lib::Table => builtin::load_table(ctx),
            #[cfg(feature = "lib-utf8")]
            Lib::Utf8 => builtin::load_utf8(ctx),
        });
    }

    /// Load every library this build has.
    pub fn load_all(&mut self) {
        self.enter(|ctx| {
            builtin::load_basic(ctx);
            #[cfg(feature = "lib-coroutine")]
            builtin::load_coroutine(ctx);
            #[cfg(feature = "lib-debug")]
            builtin::load_debug(ctx);
            #[cfg(feature = "lib-io")]
            builtin::load_io(ctx);
            #[cfg(feature = "lib-math")]
            builtin::load_math(ctx);
            #[cfg(feature = "lib-os")]
            builtin::load_os(ctx);
            #[cfg(feature = "lib-package")]
            builtin::load_package(ctx);
            #[cfg(feature = "lib-string")]
            builtin::load_string(ctx);
            #[cfg(feature = "lib-table")]
            builtin::load_table(ctx);
            #[cfg(feature = "lib-utf8")]
            builtin::load_utf8(ctx);
        });
    }
}

/// A standard library. Each but `Basic` exists with its `lib-*` feature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lib {
    Basic,
    #[cfg(feature = "lib-coroutine")]
    Coroutine,
    #[cfg(feature = "lib-debug")]
    Debug,
    #[cfg(feature = "lib-io")]
    Io,
    #[cfg(feature = "lib-math")]
    Math,
    #[cfg(feature = "lib-os")]
    Os,
    #[cfg(feature = "lib-package")]
    Package,
    #[cfg(feature = "lib-string")]
    String,
    #[cfg(feature = "lib-table")]
    Table,
    #[cfg(feature = "lib-utf8")]
    Utf8,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::function::{Function, NativeFn};
    use crate::env::{LuaString, Value};

    #[test]
    fn roundtrip_add_function() {
        let mut lua = Lua::new();

        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load("function add(a,b) return a+b end", Some("test"))?;
                let executor = Executor::start(ctx, chunk, ());
                Ok(ctx.stash(executor))
            })
            .expect("load + start");
        lua.execute::<()>(&ex).expect("run top-level");

        let ex = lua
            .try_enter(|ctx| -> Result<_, RuntimeError> {
                let key = Value::string(LuaString::new(ctx, b"add"));
                let add = ctx
                    .globals()
                    .raw_get(key)
                    .get_function()
                    .ok_or(TypeError::Mismatch {
                        expected: "function",
                        got: "nil",
                    })?;
                let executor = Executor::start(ctx, add, (2i64, 3i64));
                Ok(ctx.stash(executor))
            })
            .expect("look up + start");

        let result: i64 = lua.execute(&ex).expect("run add");
        assert_eq!(result, 5);
    }

    #[test]
    fn empty_return_unit() {
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load("local x = 1 + 2", None)?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<()>(&ex).expect("run");
    }

    // Native callback used by the native_* tests below. Integer add with an
    // arity/type check so we can also exercise the error path.
    fn native_add<'gc>(
        ctx: Context<'gc>,
        _closure: &crate::env::NativeClosure<'gc>,
        mut stack: crate::env::Stack<'gc, '_>,
    ) -> Result<(), crate::env::Error<'gc>> {
        let (a, b) = (stack.get(0), stack.get(1));
        let sum = match (a.get_integer(), b.get_integer()) {
            (Some(x), Some(y)) => Value::integer(ctx.mutation(), x + y),
            _ => return Err(crate::env::Error::from_str(ctx, "bad args")),
        };
        stack.replace(&[sum]);
        Ok(())
    }

    #[test]
    fn native_call_from_lua() {
        // Lua calls a Rust-native `add(2, 3)` via CALL; expects 5.
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let add = Function::new_native(ctx.mutation(), native_add as NativeFn, &[]);
                let key = Value::string(LuaString::new(ctx, b"add"));
                ctx.globals().raw_set(ctx, key, Value::function(add));

                let chunk = ctx.load("return add(2, 3)", Some("native_call"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load + register");
        let result: i64 = lua.execute(&ex).expect("run");
        assert_eq!(result, 5);
    }

    #[test]
    fn tailcall_into_lua_closure() {
        // Exercise op_tailcall's Lua branch: `return outer(41)` is a
        // tail call into the Lua closure `outer`, whose body is
        // `return inner(x)` — another tail call into the Lua closure
        // `inner`. Both compile to TAILCALL.
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load(
                    "local function inner(x) return x + 1 end \
                     local function outer(x) return inner(x) end \
                     return outer(41)",
                    Some("lua_tailcall"),
                )?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        let result: i64 = lua.execute(&ex).expect("run");
        assert_eq!(result, 42);
    }

    #[test]
    fn nested_function_reads_global() {
        // Previously panicked in GETTABUP because the nested function's
        // `upvalue_desc` didn't include _ENV. With _ENV routed through
        // `resolve_or_capture`, the nested closure picks up _ENV from
        // the enclosing chunk's upvalue 0.
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let add = Function::new_native(ctx.mutation(), native_add as NativeFn, &[]);
                let key = Value::string(LuaString::new(ctx, b"add"));
                ctx.globals().raw_set(ctx, key, Value::function(add));

                let chunk = ctx.load(
                    "local function f() return add(2, 3) end return f()",
                    Some("nested_global"),
                )?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load + register");
        let result: i64 = lua.execute(&ex).expect("run");
        assert_eq!(result, 5);
    }

    #[test]
    fn doubly_nested_function_reads_global() {
        // _ENV capture must cascade: inner reads a global, so the
        // middle function captures _ENV from the main chunk and the
        // inner captures it from the middle.
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let add = Function::new_native(ctx.mutation(), native_add as NativeFn, &[]);
                let key = Value::string(LuaString::new(ctx, b"add"));
                ctx.globals().raw_set(ctx, key, Value::function(add));

                let chunk = ctx.load(
                    "local function outer() \
                       local function inner() return add(1, 2) end \
                       return inner() \
                     end \
                     return outer()",
                    Some("cascade_env"),
                )?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load + register");
        let result: i64 = lua.execute(&ex).expect("run");
        assert_eq!(result, 3);
    }

    #[test]
    fn native_entry_via_executor_start() {
        // Top-level native entry: Executor::start with a native function
        // directly, step runs the callback and take_result reads results.
        let mut lua = Lua::new();
        let ex = lua.enter(|ctx| {
            let add = Function::new_native(ctx.mutation(), native_add as NativeFn, &[]);
            ctx.stash(Executor::start(ctx, add, (10i64, 32i64)))
        });
        let result: i64 = lua.execute(&ex).expect("run native entry");
        assert_eq!(result, 42);
    }

    #[test]
    fn native_error_becomes_runtime_error() {
        // A native callback's `Error<'gc>` surfaces as `RuntimeError::Lua`
        // with the payload stashed (native-entry path).
        let mut lua = Lua::new();
        let ex = lua.enter(|ctx| {
            let add = Function::new_native(ctx.mutation(), native_add as NativeFn, &[]);
            // Pass a float to trigger native_add's Err path (it requires Integer).
            ctx.stash(Executor::start(ctx, add, (1i64, 2.5f64)))
        });
        let err = lua.execute::<i64>(&ex).expect_err("should error");
        let stashed = match err {
            RuntimeError::Lua(s) => s,
            other => panic!("expected RuntimeError::Lua, got {other:?}"),
        };
        let msg = lua.enter(|ctx| {
            let e = ctx.fetch(&stashed);
            let s = e.value().get_string().expect("error payload is a string");
            std::str::from_utf8(s.as_bytes()).unwrap().to_owned()
        });
        assert_eq!(msg, "bad args");
    }

    // Native identity callback used as a `print`-shaped probe: returns its
    // first integer arg unchanged so we can assert results from the VM.
    fn native_id<'gc>(
        ctx: Context<'gc>,
        _closure: &crate::env::NativeClosure<'gc>,
        mut stack: crate::env::Stack<'gc, '_>,
    ) -> Result<(), crate::env::Error<'gc>> {
        let v = stack.get(0);
        let out = if v.get_integer().is_some() {
            v
        } else {
            return Err(crate::env::Error::from_str(ctx, "bad args"));
        };
        stack.replace(&[out]);
        Ok(())
    }

    fn run_returning_int(src: &str) -> i64 {
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let probe = Function::new_native(ctx.mutation(), native_id as NativeFn, &[]);
                let key = Value::string(LuaString::new(ctx, b"probe"));
                ctx.globals().raw_set(ctx, key, Value::function(probe));
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<i64>(&ex).expect("run")
    }

    fn run_returning_float(src: &str) -> f64 {
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<f64>(&ex).expect("run")
    }

    #[test]
    fn hex_numeral_literals() {
        // Issue #99: the lexer rejected several valid Lua 5.5 hex numerals at
        // chunk-load time. `.expect("load")` inside the helpers guards the
        // original symptom (a parse error); the values are cross-checked
        // against lua5.5. All are exact dyadic rationals, so `==` is safe.

        // Unsigned binary exponent.
        assert_eq!(run_returning_float("return 0x1p4"), 16.0);
        // Fractional part with an unsigned exponent.
        assert_eq!(run_returning_float("return 0x1.8p0"), 1.5);
        // Uppercase 0X prefix with a fractional part.
        assert_eq!(run_returning_float("return 0X1.8"), 1.5);
        // Leading radix point (no digit before the `.`).
        assert_eq!(run_returning_float("return 0x.8"), 0.5);
        // Leading radix point plus a signed exponent.
        assert_eq!(run_returning_float("return 0x.8p+1"), 1.0);
        // Trailing radix point (no digit after the `.`).
        assert_eq!(run_returning_float("return 0x1."), 1.0);
        // Uppercase prefix + leading dot + uppercase exponent mark.
        assert_eq!(run_returning_float("return 0X.8P-2"), 0.125);
        // The binary exponent is DECIMAL: `p10` is 2^10, not 2^16.
        assert_eq!(run_returning_float("return 0x1p10"), 1024.0);

        // Uppercase 0X prefix with no `.`/exponent stays an integer literal.
        assert_eq!(run_returning_int("return 0X10"), 16);

        // Regression guards for forms that already lexed.
        assert_eq!(run_returning_float("return 0x1p+4"), 16.0);
        assert_eq!(run_returning_float("return 0x1.9p-3"), 0.1953125);
        assert_eq!(run_returning_float("return 0xce.1"), 206.0625);
        assert_eq!(run_returning_int("return 0xFF"), 255);
    }

    fn run_with_stdlib_bool(src: &str) -> bool {
        let mut lua = Lua::new();
        lua.load_all();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<bool>(&ex).expect("run")
    }

    #[test]
    fn floor_div_with_float_operand_is_float() {
        // `//` with any float operand returns a float (Lua: `floor(a/b)`), not
        // an integer. Type checked via `math.type`; values cross-checked
        // against lua5.5. The `1e300` case guards the old `as i64` cast, which
        // saturated the quotient to i64::MAX.
        assert!(run_with_stdlib_bool(
            "return math.type(16.0 // 2) == 'float'"
        ));
        assert!(run_with_stdlib_bool(
            "return math.type(16 // 2.0) == 'float'"
        ));
        assert!(run_with_stdlib_bool("return 16.0 // 2 == 8.0"));
        assert!(run_with_stdlib_bool("return 7.5 // 2 == 3.0"));
        assert!(run_with_stdlib_bool("return -7.0 // 2 == -4.0"));
        assert!(run_with_stdlib_bool("return 1e300 // 1 == 1e300"));
        // Integer `//` is unaffected: still an integer.
        assert!(run_with_stdlib_bool(
            "return math.type(16 // 2) == 'integer'"
        ));
        assert!(run_with_stdlib_bool("return 16 // 2 == 8"));
    }

    #[test]
    fn decimal_numeral_literals() {
        // The lexer rejected decimal floats with a leading or trailing radix
        // point. `.expect("load")` guards the original symptom (a parse error);
        // values are cross-checked against lua5.5. Each decimal-to-f64
        // conversion rounds the same way in Rust and Lua, so `==` is exact.

        // Leading radix point.
        assert_eq!(run_returning_float("return .5"), 0.5);
        // Trailing radix point.
        assert_eq!(run_returning_float("return 1."), 1.0);
        assert_eq!(run_returning_float("return 5."), 5.0);
        // Leading radix point + exponent.
        assert_eq!(run_returning_float("return .5e2"), 50.0);
        // Trailing radix point + exponent.
        assert_eq!(run_returning_float("return 1.e5"), 100000.0);
        // Leading radix point, zero fraction.
        assert_eq!(run_returning_float("return .0"), 0.0);
        assert_eq!(run_returning_float("return .5E-2"), 0.005);

        // Regression guards for forms that already lexed.
        assert_eq!(run_returning_float("return 1.5"), 1.5);
        assert_eq!(run_returning_float("return 1e5"), 100000.0);
        assert_eq!(run_returning_float("return 2.75"), 2.75);
    }

    fn run_expecting_error(src: &str) -> RuntimeError {
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<i64>(&ex)
            .expect_err("expected a runtime error")
    }

    #[test]
    fn opcode_error_is_a_positioned_lua_error() {
        let err = run_expecting_error("local x = nil\nlocal y = 1\nlocal z = x.foo\nreturn y");
        assert!(matches!(err, RuntimeError::Lua(_)), "{err:?}");
    }

    #[test]
    fn integer_div_mod_by_zero_raises() {
        // Lua raises on integer `//` / `%` by a zero divisor. Previously this
        // panicked the VM (`wrapping_div` / `wrapping_rem` by zero); now it
        // surfaces as a runtime error like any other arithmetic failure.
        for src in [
            "return 7 // 0",
            "return 0 // 0",
            "return (-5) // 0",
            "return 7 % 0",
            "return (-5) % 0",
        ] {
            assert!(
                matches!(run_expecting_error(src), RuntimeError::Lua(_)),
                "expected a runtime error for {src:?}",
            );
        }
    }

    #[test]
    fn integer_div_mod_nonzero_still_works() {
        // Regression guard: the zero-divisor check must not disturb the normal
        // integer floor-div / modulo path (values per lua5.5).
        assert_eq!(run_returning_int("return 7 // 2"), 3);
        assert_eq!(run_returning_int("return (-7) // 2"), -4);
        assert_eq!(run_returning_int("return 7 % 3"), 1);
        assert_eq!(run_returning_int("return (-7) % 2"), 1);
    }

    #[test]
    fn local_call_inside_native_call() {
        // Direct repro of the register-clobber bug: `probe(f(5))` where `f` is
        // a low-register local and `probe` is a global. Before the fix, the
        // inner f(5) setup overwrote probe's register.
        let n = run_returning_int(
            "local function f(n) return n + 1 end \
             return probe(f(5))",
        );
        assert_eq!(n, 6);
    }

    #[test]
    fn triple_nested_local_calls() {
        // Three locals at consecutive low registers, each calling the next.
        let n = run_returning_int(
            "local function h(x) return x + 1 end \
             local function g(x) return h(x) + 1 end \
             local function f(x) return g(x) + 1 end \
             return f(0)",
        );
        assert_eq!(n, 3);
    }

    #[test]
    fn recursive_fib() {
        // Self-recursive upvalue capture combined with the patched call setup.
        let n = run_returning_int(
            "local function fib(n) \
                if n < 2 then return n \
                else return fib(n - 1) + fib(n - 2) end \
             end \
             return fib(10)",
        );
        assert_eq!(n, 55);
    }

    #[test]
    fn call_in_table_constructor_with_local_target() {
        // Table-array entries with a low-register-local function target;
        // fix in emit_func_call_setup also protects the table register.
        let n = run_returning_int(
            "local function f() return 7 end \
             local t = {f(), f(), f()} \
             return t[1] + t[2] + t[3]",
        );
        assert_eq!(n, 21);
    }

    #[test]
    fn local_func_called_with_itself_as_arg() {
        // `f(f(2))` — both calls resolve to the same local register, so the
        // inner CALL would overwrite f if it weren't preserved first.
        let n = run_returning_int(
            "local function f(n) return n + 1 end \
             return f(f(2))",
        );
        assert_eq!(n, 4);
    }

    #[test]
    fn call_as_for_num_bound() {
        // for-num bound expression as a call to a low-register local.
        let n = run_returning_int(
            "local function lim() return 3 end \
             local s = 0 \
             for i = 1, lim() do s = s + i end \
             return s",
        );
        assert_eq!(n, 6);
    }

    #[test]
    fn upvalue_captured_after_temps() {
        // Two-level closure where the inner captures a parent local that was
        // defined AFTER heavy temp usage. The freereg refactor must keep
        // the parent's `x` register stable — `free_reg`'s nactvar guard is
        // the structural pin here.
        let n = run_returning_int(
            "local function outer() \
               local heavy = (1+2)*(3+4) \
               local x = heavy + 1 \
               return (function() return x end)() \
             end \
             return outer()",
        );
        assert_eq!(n, 22); // (1+2)*(3+4) = 21, +1 = 22
    }

    #[test]
    fn deeply_nested_calls() {
        // f(g(h(i(j(1))))) five-deep; each returns arg+1. Stresses that
        // freereg discipline gives bounded stack growth per call depth.
        let n = run_returning_int(
            "local function j(x) return x + 1 end \
             local function i(x) return j(x) + 1 end \
             local function h(x) return i(x) + 1 end \
             local function g(x) return h(x) + 1 end \
             local function f(x) return g(x) + 1 end \
             return f(1)",
        );
        assert_eq!(n, 6);
    }

    #[test]
    fn and_call_local_preservation() {
        // `a and probe(99)` — short-circuit into a call. The LHS local `a`
        // must survive; the call's result lands in the destination slot.
        let n = run_returning_int(
            "local a = 10 \
             local b = a and probe(99) \
             return a + b",
        );
        assert_eq!(n, 109);
    }

    #[test]
    fn local_decl_self_shadowing() {
        // `local x = x` must resolve the RHS `x` to the OUTER binding,
        // not to the one being defined. The new compile_decl delays
        // adjust_locals until after all initializers compile.
        let n = run_returning_int(
            "local x = 7 \
             do \
               local x = x \
               return x \
             end",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn local_decl_later_refs_earlier() {
        // Across two separate decl statements, the second must see
        // locals bound by the first.
        let n = run_returning_int(
            "local a = 3 \
             local b = a + 1 \
             return a + b",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn local_decl_multi_return_call() {
        // `local a, b = f()` with f returning 2 values places them in
        // consecutive locals starting at base.
        let n = run_returning_int(
            "local function f() return 10, 20 end \
             local a, b = f() \
             return a + b",
        );
        assert_eq!(n, 30);
    }

    #[test]
    fn short_circuit_and_preserves_local_b() {
        // Issue #3: `local x = a and b` must not clobber the RHS local `b`
        // on the falsy short-circuit edge (TESTSET dst patched into b's reg).
        let n = run_returning_int(
            "local a = false \
             local b = 5 \
             local x = a and b \
             return b",
        );
        assert_eq!(n, 5);
    }

    #[test]
    fn short_circuit_or_preserves_local_b() {
        // Issue #3: `local x = a or b` must not clobber the RHS local `b`
        // on the truthy short-circuit edge.
        let n = run_returning_int(
            "local a = 7 \
             local b = 5 \
             local x = a or b \
             return b",
        );
        assert_eq!(n, 5);
    }

    #[test]
    fn short_circuit_cmp_preserves_local_b() {
        // Issue #3: `local x = (b == 5) and b` — falsy CMP edge would emit
        // LFALSESKIP src=b's reg, clobbering the local. Result of the falsy
        // path must be the boolean `false` while `b` survives.
        let n = run_returning_int(
            "local b = 7 \
             local x = (b == 5) and b \
             return b",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn short_circuit_and_x_value_truthy_lhs() {
        // Truthy-lhs path: `local x = a and b` evaluates to `b` when `a` is
        // truthy. Sanity-check that the fresh-temp routing didn't break the
        // value-correct fall-through.
        let n = run_returning_int(
            "local a = 10 \
             local b = 5 \
             local x = a and b \
             return x",
        );
        assert_eq!(n, 5);
    }

    #[test]
    fn shape_transition_basic() {
        // Set two string-keyed properties on a fresh table, read them back.
        // Exercises shape::transition_add_prop + property slot routing.
        let n = run_returning_int(
            "local t = {} \
             t.x = 10 \
             t.y = 32 \
             return t.x + t.y",
        );
        assert_eq!(n, 42);
    }

    #[test]
    fn shape_sharing_across_tables() {
        // Two tables grown through the same key sequence must share a shape
        // (otherwise IC monomorphism in Phase 4 will fail). Observable here
        // only as identical functional behaviour, but the shape pointer
        // identity is checked indirectly: if sharing failed, no IC would
        // help us in Phase 4. This locks in correctness of the read paths.
        let n = run_returning_int(
            "local function pt() local t = {} t.x = 3 t.y = 4 return t end \
             local a = pt() \
             local b = pt() \
             return a.x + a.y + b.x + b.y",
        );
        assert_eq!(n, 14);
    }

    #[test]
    fn shape_overwrite_existing_slot() {
        // Re-assigning an existing string key updates the slot in place;
        // no new transition.
        let n = run_returning_int(
            "local t = {} \
             t.k = 1 \
             t.k = 5 \
             t.k = 9 \
             return t.k",
        );
        assert_eq!(n, 9);
    }

    #[test]
    fn array_part_unchanged_by_shape() {
        // Integer-keyed inserts go through the array part, NOT the shape.
        // Confirms the routing split between string keys and array keys.
        let n = run_returning_int(
            "local t = {} \
             t[1] = 10 \
             t[2] = 20 \
             t[3] = 30 \
             return t[1] + t[2] + t[3]",
        );
        assert_eq!(n, 60);
    }

    fn run_returning_int_with_basic(src: &str) -> i64 {
        // Same as run_returning_int but loads the basic builtins
        // (setmetatable, rawget, rawset, ...) into _G first.
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                builtin::load_basic(ctx);
                let probe = Function::new_native(ctx.mutation(), native_id as NativeFn, &[]);
                let key = Value::string(LuaString::new(ctx, b"probe"));
                ctx.globals().raw_set(ctx, key, Value::function(probe));
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<i64>(&ex).expect("run")
    }

    #[test]
    fn metamethod_index_table_fallback() {
        // __index as a table: missing key on `t` falls back to `proto`.
        let n = run_returning_int_with_basic(
            "local proto = {} \
             proto.fallback = 42 \
             local t = {} \
             setmetatable(t, {__index = proto}) \
             return t.fallback",
        );
        assert_eq!(n, 42);
    }

    #[test]
    fn metamethod_index_function_fallback() {
        // __index as a function: missing key calls __index(t, k).
        let n = run_returning_int_with_basic(
            "local mt = {__index = function(_t, _k) return 7 end} \
             local t = setmetatable({}, mt) \
             return t.anything",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn metamethod_existing_key_skips_index() {
        // Present key skips __index entirely.
        let n = run_returning_int_with_basic(
            "local mt = {__index = function() error('should not fire') end} \
             local t = setmetatable({}, mt) \
             t.x = 99 \
             return t.x",
        );
        assert_eq!(n, 99);
    }

    #[test]
    fn metamethod_newindex_function_intercept() {
        // __newindex as a function: writing a fresh key calls
        // __newindex(t, k, v) instead of writing on the table.
        let n = run_returning_int_with_basic(
            "local stored \
             local mt = {__newindex = function(_t, _k, v) stored = v end} \
             local t = setmetatable({}, mt) \
             t.fresh = 17 \
             return stored",
        );
        assert_eq!(n, 17);
    }

    #[test]
    fn metamethod_newindex_existing_key_skips() {
        // __newindex doesn't fire when the key already has a value.
        let n = run_returning_int_with_basic(
            "local mt = {__newindex = function() error('should not fire') end} \
             local t = setmetatable({}, mt) \
             rawset(t, 'x', 5) \
             t.x = 13 \
             return t.x",
        );
        assert_eq!(n, 13);
    }

    #[test]
    fn metamethod_mt_mutation_invalidates_cache() {
        // After setmetatable, install __index lazily on the metatable;
        // the metamethod-named write updates the shared MtCache bitset
        // in place, so the next access observes __index without a
        // freshness check.
        let n = run_returning_int_with_basic(
            "local mt = {} \
             local t = setmetatable({}, mt) \
             mt.__index = function(_t, _k) return 99 end \
             return t.missing",
        );
        assert_eq!(n, 99);
    }

    #[test]
    fn ic_hot_loop() {
        // Repeated reads of the same string-keyed property in a tight
        // loop. Phase 4: after the first slow-path miss, the IC fills
        // and subsequent iterations take the fast path. Functional
        // result is independent of hit/miss; this confirms correctness
        // under sustained IC use.
        let n = run_returning_int(
            "local t = {} \
             t.x = 1 \
             local s = 0 \
             for i = 1, 1000 do s = s + t.x end \
             return s",
        );
        assert_eq!(n, 1000);
    }

    #[test]
    fn ic_set_hot_loop() {
        // Repeated writes to the same string-keyed property in a tight
        // loop. After the first slow-path miss, the SET IC hits and
        // the property is updated in place via direct slot access.
        let n = run_returning_int(
            "local t = {} \
             t.counter = 0 \
             for i = 1, 500 do t.counter = t.counter + 1 end \
             return t.counter",
        );
        assert_eq!(n, 500);
    }

    #[test]
    fn dict_mode_after_string_key_deletion() {
        // `t.x = nil` for an existing slot triggers dict-mode
        // migration. The table still works correctly afterward.
        let n = run_returning_int_with_basic(
            "local t = {} \
             t.a = 1 \
             t.b = 2 \
             t.c = 3 \
             t.b = nil \
             rawset(t, 'b', 20) \
             return t.a + t.b + t.c",
        );
        assert_eq!(n, 24);
    }

    #[test]
    fn dict_mode_preserves_metatable_chain() {
        // Even after dict migration, __index lookups on the metatable
        // still work — the dict sentinel inherits the same `mt_cache`
        // pointer, so `has_mm` reads keep functioning.
        let n = run_returning_int_with_basic(
            "local mt = {__index = function(_, _) return 99 end} \
             local t = setmetatable({}, mt) \
             t.a = 1 \
             t.b = 2 \
             t.a = nil \
             return t.missing",
        );
        assert_eq!(n, 99);
    }

    #[test]
    fn dict_mode_via_slot_cap() {
        // Adding more than MAX_PROPERTIES_FAST string keys forces
        // dict-mode migration. Subsequent reads still resolve.
        let mut prog = String::from("local t = {}\n");
        for i in 0..crate::env::shape::MAX_PROPERTIES_FAST + 8 {
            prog.push_str(&format!("t.k{} = {}\n", i, i));
        }
        prog.push_str("return t.k0 + t.k60 + t.k519");
        let n = run_returning_int(&prog);
        assert_eq!(n, 60 + 519);
    }

    #[test]
    fn ic_polymorphic_thrashes_correctly() {
        // Two tables with different shapes hit the same SETFIELD/
        // GETFIELD instruction. Monomorphic IC will thrash but stay
        // correct — values must not leak between tables.
        let n = run_returning_int(
            "local function box(v) local t = {} t.v = v return t end \
             local function read(t) return t.v end \
             local a = box(3) \
             local b = box(4) \
             local c = box(5) \
             return read(a) + read(b) + read(c)",
        );
        assert_eq!(n, 12);
    }

    #[test]
    fn shape_pointer_sharing() {
        // Two empty tables share the empty shape; after identical key
        // sequences they end up at the same shape pointer (transition
        // tree dedup).
        use crate::env::shape::Shape;
        let mut lua = Lua::new();
        lua.enter(|ctx| {
            let a = Table::new(ctx);
            let b = Table::new(ctx);
            assert!(
                Shape::ptr_eq(a.shape(), b.shape()),
                "fresh tables should share the empty shape"
            );

            let kx = Value::string(LuaString::new(ctx, b"x"));
            let ky = Value::string(LuaString::new(ctx, b"y"));

            a.raw_set(ctx, kx, Value::integer(ctx.mutation(), 1));
            a.raw_set(ctx, ky, Value::integer(ctx.mutation(), 2));
            b.raw_set(ctx, kx, Value::integer(ctx.mutation(), 10));
            b.raw_set(ctx, ky, Value::integer(ctx.mutation(), 20));

            assert!(
                Shape::ptr_eq(a.shape(), b.shape()),
                "tables with the same key sequence should share a shape"
            );

            // Different ordering -> different shape pointer.
            let c = Table::new(ctx);
            c.raw_set(ctx, ky, Value::integer(ctx.mutation(), 2));
            c.raw_set(ctx, kx, Value::integer(ctx.mutation(), 1));
            assert!(
                !Shape::ptr_eq(a.shape(), c.shape()),
                "tables grown through different key orders should have distinct shapes"
            );

            // Read-back consistency.
            assert_eq!(a.raw_get(kx).get_integer(), Some(1));
            assert_eq!(b.raw_get(ky).get_integer(), Some(20));
            assert_eq!(c.raw_get(kx).get_integer(), Some(1));
        });
    }

    #[test]
    fn mixed_string_and_int_keys() {
        // String keys on the shape, integer keys in the array part —
        // they must not collide.
        let n = run_returning_int(
            "local t = {} \
             t.x = 100 \
             t[1] = 7 \
             t.y = 200 \
             t[2] = 3 \
             return t.x + t.y + t[1] + t[2]",
        );
        assert_eq!(n, 310);
    }

    #[test]
    fn metamethod_bitset_clears_on_deletion() {
        // Setting then nil'ing __index must clear the INDEX bit so the
        // next access sees no metamethod (returns nil, not the f's
        // result).
        let mut lua = Lua::new();
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                builtin::load_basic(ctx);
                let chunk = ctx.load(
                    "local mt = {} \
                     local t = setmetatable({}, mt) \
                     mt.__index = function() return 7 end \
                     local first = t.x \
                     mt.__index = nil \
                     local second = t.x \
                     if second == nil then return first else return -1 end",
                    Some("bitset_clear"),
                )?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        let result: i64 = lua.execute(&ex).expect("run");
        assert_eq!(result, 7);
    }

    #[test]
    fn metamethod_bitset_resets_after_delete_then_restore() {
        // Set, delete, restore __index — the bit toggles correctly
        // through all three states.
        let n = run_returning_int_with_basic(
            "local mt = {} \
             local t = setmetatable({}, mt) \
             mt.__index = function() return 1 end \
             local a = t.x \
             mt.__index = nil \
             mt.__index = function() return 5 end \
             local b = t.x \
             return a + b",
        );
        assert_eq!(n, 6);
    }

    #[test]
    fn metamethod_multi_hop_index_chain() {
        // a -> b -> c, with c.fallback set. Each hop refreshes its
        // own MtCache via has_mm short-circuit; deep chains resolve.
        let n = run_returning_int_with_basic(
            "local c = {} \
             c.fallback = 7 \
             local b = setmetatable({}, {__index = c}) \
             local a = setmetatable({}, {__index = b}) \
             return a.fallback",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn metamethod_mid_chain_mutation() {
        // After the first read, mutate b.__index to point elsewhere;
        // the next read must observe the change.
        let n = run_returning_int_with_basic(
            "local c1 = {fallback = 1} \
             local c2 = {fallback = 100} \
             local mtb = {__index = c1} \
             local b = setmetatable({}, mtb) \
             local a = setmetatable({}, {__index = b}) \
             local first = a.fallback \
             mtb.__index = c2 \
             local second = a.fallback \
             return first + second",
        );
        assert_eq!(n, 101);
    }

    #[test]
    fn metamethod_metatable_dict_mode() {
        // Force the *metatable* into dict mode by populating it past
        // MAX_PROPERTIES_FAST, then assign __index. The dict path's
        // bit-update must still fire so reads through __index see the
        // function.
        let mut prog = String::from("local mt = {}\n");
        for i in 0..crate::env::shape::MAX_PROPERTIES_FAST + 8 {
            prog.push_str(&format!("mt.k{} = {}\n", i, i));
        }
        prog.push_str("mt.__index = function() return 42 end\n");
        prog.push_str("local t = setmetatable({}, mt)\n");
        prog.push_str("return t.missing");
        let n = run_returning_int_with_basic(&prog);
        assert_eq!(n, 42);
    }

    #[test]
    fn metamethod_shared_metatable_two_tables() {
        // Two tables share one metatable; mutating __index after
        // setmetatable must affect both — the MtCache bitset is
        // shared.
        let n = run_returning_int_with_basic(
            "local mt = {} \
             local t1 = setmetatable({}, mt) \
             local t2 = setmetatable({}, mt) \
             mt.__index = function() return 50 end \
             return t1.x + t2.x",
        );
        assert_eq!(n, 100);
    }

    // ---------------------------------------------------------------------
    // SELF opcode (`obj:m(...)`).
    // ---------------------------------------------------------------------

    #[test]
    fn self_method_on_receiver_direct() {
        // Method lives directly on the receiver.
        let n = run_returning_int(
            "local t = {} \
             function t.add(self, x) return self.v + x end \
             t.v = 10 \
             return t:add(5)",
        );
        assert_eq!(n, 15);
    }

    #[test]
    fn self_oop_idiom_via_metatable_self_index() {
        // Canonical Lua OOP: `mt.__index = mt`, methods on mt, instances
        // setmetatable'd to mt.
        let n = run_returning_int_with_basic(
            "local Box = {} \
             Box.__index = Box \
             function Box.new(v) return setmetatable({v = v}, Box) end \
             function Box.get(self) return self.v end \
             local b = Box.new(7) \
             return b:get()",
        );
        assert_eq!(n, 7);
    }

    #[test]
    fn self_oop_hot_loop_repeated_dispatch() {
        // Same call site executes 1000 times against the same instance.
        // Uses recursion rather than `for` because method-call statements
        // inside `for` bodies hit a separate parser path.
        let n = run_returning_int_with_basic(
            "local C = {} \
             C.__index = C \
             function C.bump(self) self.v = self.v + 1 end \
             function C.get(self) return self.v end \
             local function loop(x, n) \
                 if n == 0 then return x:get() end \
                 local r = x:bump() \
                 return loop(x, n - 1) \
             end \
             local x = setmetatable({v = 0}, C) \
             return loop(x, 1000)",
        );
        assert_eq!(n, 1000);
    }

    #[test]
    fn self_index_table_distinct_proto() {
        // __index points at a separate proto table (not mt itself).
        let n = run_returning_int_with_basic(
            "local proto = {} \
             function proto.val(self) return 42 end \
             local mt = {__index = proto} \
             local t = setmetatable({}, mt) \
             return t:val()",
        );
        assert_eq!(n, 42);
    }

    #[test]
    fn self_index_function_metamethod() {
        // __index is a function. SELF must invoke it as (recv, key) and
        // call the returned method with self as first arg.
        let n = run_returning_int_with_basic(
            "local function dispatch(_, k) \
                 if k == 'twice' then return function(s) return s.v * 2 end end \
                 error('unknown method') \
             end \
             local t = setmetatable({v = 21}, {__index = dispatch}) \
             return t:twice()",
        );
        assert_eq!(n, 42);
    }

    #[test]
    fn self_method_swap_on_proto() {
        // Replacing the method on the proto must take effect on the next
        // dispatch.
        let n = run_returning_int_with_basic(
            "local C = {} \
             C.__index = C \
             function C.f(self) return 1 end \
             local t = setmetatable({}, C) \
             local a = t:f() \
             function C.f(self) return 99 end \
             local b = t:f() \
             return a + b",
        );
        assert_eq!(n, 1 + 99);
    }

    #[test]
    fn self_index_redirect() {
        // Reassigning __index on the metatable must redirect dispatch.
        let n = run_returning_int_with_basic(
            "local A = {} \
             A.__index = A \
             function A.f(self) return 1 end \
             local B = {} \
             function B.f(self) return 50 end \
             local t = setmetatable({}, A) \
             local a = t:f() \
             A.__index = B \
             local b = t:f() \
             return a + b",
        );
        assert_eq!(n, 1 + 50);
    }

    #[test]
    fn self_receiver_grows_method_directly() {
        // Adding the method to the instance directly takes precedence
        // over the proto.
        let n = run_returning_int_with_basic(
            "local C = {} \
             C.__index = C \
             function C.f(self) return 1 end \
             local t = setmetatable({}, C) \
             local a = t:f() \
             function t.f(self) return 200 end \
             local b = t:f() \
             return a + b",
        );
        assert_eq!(n, 1 + 200);
    }

    fn run_bool_in(lua: &mut Lua, src: &str) -> bool {
        let ex = lua
            .try_enter(|ctx| -> Result<_, LoadError> {
                let chunk = ctx.load(src, Some("test"))?;
                Ok(ctx.stash(Executor::start(ctx, chunk, ())))
            })
            .expect("load");
        lua.execute::<bool>(&ex).expect("run")
    }

    #[test]
    #[cfg(feature = "lib-math")]
    fn load_single_lib_registers_only_that_lib() {
        let mut lua = Lua::new();
        lua.load(Lib::Math);
        assert!(run_bool_in(
            &mut lua,
            "return math.floor(3.7) == 3 and string == nil and print == nil",
        ));
    }

    #[test]
    #[cfg(all(feature = "lib-string", feature = "lib-table"))]
    fn load_libs_incrementally() {
        let mut lua = Lua::new();
        lua.load(Lib::String);
        assert!(run_bool_in(
            &mut lua,
            "return string.rep('a', 3) == 'aaa' and table == nil"
        ));

        lua.load(Lib::Table);
        assert!(run_bool_in(
            &mut lua,
            "return table.concat({1, 2, 3}, '-') == '1-2-3' and string.rep('b', 2) == 'bb'",
        ));
    }
}
