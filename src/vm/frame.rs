//! Frame headers in the value stack.
//!
//! Every frame, Lua or native, has four words below its base:
//!
//! ```text
//!  base-4  func    function cell | d << 48       native: function cell | at << 48 | cont << 56 | ok << 62
//!  base-3  ret     continuation handler (`abi::handler_bits`) | flags
//!  base-2  caller  the caller's base, null for a thread's bottom frame
//!  base-1  pc      the caller's resume pc
//! ```
//!
//! Header words are not `Value`s: nothing reads them as one, and the tracer
//! skips words 1 to 3, clearing 2 and 3 where they are dead
//! (`Frame::caller_words_dead`): left holding a value from before, a later
//! frame would find it among its unwritten registers after the object died.
//!
//! A call puts its callee at the function slot `F` and the arguments after
//! it. A fixed function's header is there. A vararg function's header and
//! parameters are copied above the arguments (`ops::call::fixup_entry`), so
//! its extras lie right below its header:
//!
//! ```text
//!  fixed:   F [w0 w1 w2 w3] [params][registers]                             d = 0
//!  vararg:  F [w0 -- -- --] [np dead][extras] [w0 w1 w2 w3] [params][registers]
//!                                                         d = HDR + np + nv
//! ```
//!
//! `d` is the slots from `F` to the header. Word 0 is the same at both ends
//! and written only when the frame is laid out, so `F` is found from the base
//! and the base from `F`. It is the function's own: 0 for every frame of a
//! fixed function, as a tail call lays its callee out afresh at `F`. `F`'s
//! other words and the `np` slots after it are dead, and a compiled caller
//! may not have written them: the tracer clears them. A native's top bits are
//! its own, so `d` is read from Lua frames only.

use crate::dmm::Gc;
use crate::env::function::{FunctionKind, LuaFn, NativeClosure};
use crate::env::thread::ThreadState;
use crate::env::value::Value;
use crate::instruction::Instruction;
#[cfg(jit)]
use crate::jit::region::{Region, Site};
use crate::vm::abi::{Handler, handler_from_bits};
#[cfg(jit)]
use crate::vm::stack::EntryRecord;

/// Header words below a frame's base.
pub(crate) const HDR: usize = 4;

/// Low 48 bits of a header word: a pointer.
pub(crate) const PTR_MASK: u64 = (1 << 48) - 1;

/// `ret` word flag bits, in the five low bits `abi::handler_bits` leaves free.
pub(crate) mod flag {
    /// Word 0 is a native function and its `NativeHdr`; word 3 is still the
    /// caller's pc.
    pub(crate) const NATIVE: u64 = 1;
    /// A CLOSURE in this frame captured a local by reference.
    pub(crate) const HAS_OPEN: u64 = 2;
    /// A TBC in this frame registered a to-be-closed slot.
    pub(crate) const HAS_TBC: u64 = 4;
    /// Native frame: errors reaching it go to its continuation.
    pub(crate) const PROTECTED: u64 = 8;
    /// Native frame: window slot 0 holds the `xpcall` message handler.
    pub(crate) const HANDLER: u64 = 16;
    pub(crate) const MASK: u64 = 31;
}

/// Native frame word 0 fields.
pub(crate) mod native_word {
    pub(crate) const AT_SHIFT: u32 = 48;
    pub(crate) const CONT_SHIFT: u32 = 56;
    pub(crate) const OK_SHIFT: u32 = 62;
}

#[inline(always)]
pub(crate) unsafe fn hdr<'gc>(base: *mut Value<'gc>) -> *mut u64 {
    unsafe { base.sub(HDR).cast() }
}

#[inline(always)]
pub(crate) unsafe fn func_word<'gc>(base: *mut Value<'gc>) -> u64 {
    unsafe { hdr(base).read() }
}

#[inline(always)]
pub(crate) unsafe fn set_func_word<'gc>(base: *mut Value<'gc>, w: u64) {
    unsafe { hdr(base).write(w) }
}

#[inline(always)]
pub(crate) unsafe fn ret_word<'gc>(base: *mut Value<'gc>) -> u64 {
    unsafe { hdr(base).add(1).read() }
}

#[inline(always)]
pub(crate) unsafe fn set_ret_word<'gc>(base: *mut Value<'gc>, w: u64) {
    unsafe { hdr(base).add(1).write(w) }
}

#[inline(always)]
pub(crate) unsafe fn flags<'gc>(base: *mut Value<'gc>) -> u64 {
    unsafe { ret_word(base) & flag::MASK }
}

#[inline(always)]
pub(crate) unsafe fn set_flags<'gc>(base: *mut Value<'gc>, bits: u64) {
    unsafe { set_ret_word(base, ret_word(base) | bits) }
}

#[inline(always)]
pub(crate) unsafe fn clear_flags<'gc>(base: *mut Value<'gc>, bits: u64) {
    unsafe { set_ret_word(base, ret_word(base) & !bits) }
}

#[inline(always)]
pub(crate) unsafe fn is_native<'gc>(base: *mut Value<'gc>) -> bool {
    unsafe { ret_word(base) & flag::NATIVE != 0 }
}

/// The frame's continuation, flags stripped.
#[inline(always)]
pub(crate) unsafe fn ret<'gc>(base: *mut Value<'gc>) -> Handler {
    unsafe { handler_from_bits(ret_word(base)) }
}

/// The caller's base and resume pc, one pair load of words 2 and 3.
#[inline(always)]
pub(crate) unsafe fn caller<'gc>(base: *mut Value<'gc>) -> (*mut Value<'gc>, *const Instruction) {
    unsafe {
        let p = hdr(base);
        (
            p.add(2).read() as usize as *mut Value<'gc>,
            p.add(3).read() as usize as *const Instruction,
        )
    }
}

#[inline(always)]
pub(crate) unsafe fn caller_base<'gc>(base: *mut Value<'gc>) -> *mut Value<'gc> {
    unsafe { hdr(base).add(2).read() as usize as *mut Value<'gc> }
}

#[inline(always)]
pub(crate) unsafe fn caller_pc<'gc>(base: *mut Value<'gc>) -> *const Instruction {
    unsafe { hdr(base).add(3).read() as usize as *const Instruction }
}

/// The Lua frame's closure (word 0 masked to its pointer).
#[inline(always)]
pub(crate) unsafe fn closure<'gc>(base: *mut Value<'gc>) -> LuaFn<'gc> {
    unsafe { LuaFn::from_ptr((func_word(base) & PTR_MASK) as usize as *const FunctionKind<'gc>) }
}

/// Word 0 as a function of either kind.
#[inline(always)]
pub(crate) unsafe fn function<'gc>(base: *mut Value<'gc>) -> Gc<'gc, FunctionKind<'gc>> {
    unsafe { Gc::from_ptr((func_word(base) & PTR_MASK) as usize as *const FunctionKind<'gc>) }
}

/// The native frame's closure.
#[inline(always)]
pub(crate) unsafe fn native_closure<'gc>(base: *mut Value<'gc>) -> &'gc NativeClosure<'gc> {
    unsafe { native_closure_of(func_word(base)) }
}

/// The closure of the native function a native frame's word 0 `func` holds.
#[inline(always)]
pub(crate) unsafe fn native_closure_of<'gc>(func: u64) -> &'gc NativeClosure<'gc> {
    let f: Gc<'gc, FunctionKind<'gc>> =
        unsafe { Gc::from_ptr((func & PTR_MASK) as usize as *const _) };
    unsafe {
        match f.as_ref() {
            FunctionKind::Native(nc) => &*(nc as *const NativeClosure<'gc>),
            FunctionKind::Lua(_) => std::hint::unreachable_unchecked(),
        }
    }
}

/// The slots from a Lua frame's function slot to its header (module docs).
#[inline(always)]
pub(crate) unsafe fn d<'gc>(base: *mut Value<'gc>) -> usize {
    unsafe { (func_word(base) >> 48) as usize }
}

/// `d` of a frame of a vararg function of `np` parameters with `nv` extras.
#[inline(always)]
pub(crate) fn vararg_d(np: usize, nv: usize) -> usize {
    HDR + np + nv
}

/// A Lua frame's vararg count.
#[inline(always)]
pub(crate) unsafe fn nv<'gc>(base: *mut Value<'gc>) -> usize {
    // 0 for a fixed function, whose `d` is 0.
    unsafe { d(base).saturating_sub(HDR + closure(base).num_params as usize) }
}

/// A Lua frame's word 0.
#[inline(always)]
pub(crate) fn lua_func_word(f: LuaFn<'_>, d: usize) -> u64 {
    const _: () =
        assert!(crate::env::thread::MAX_STACK + crate::env::thread::NATIVE_SLACK < 1 << 16);
    f.as_ptr() as usize as u64 | (d as u64) << 48
}

/// A native frame's word 0 fields.
#[derive(Clone, Copy)]
pub(crate) struct NativeHdr {
    pub(crate) at: usize,
    pub(crate) cont: u8,
    pub(crate) ok: u8,
}

impl NativeHdr {
    #[inline(always)]
    pub(crate) fn unpack(w: u64) -> Self {
        NativeHdr {
            at: ((w >> native_word::AT_SHIFT) & 0xff) as usize,
            cont: ((w >> native_word::CONT_SHIFT) & 0x3f) as u8,
            ok: (w >> native_word::OK_SHIFT) as u8,
        }
    }

    #[inline(always)]
    pub(crate) fn pack(self, nc: &NativeClosure<'_>) -> u64 {
        debug_assert!(self.at < 256 && self.cont < 64 && self.ok < 4);
        // The function's cell, which word 0 holds in every frame.
        let f = (nc as *const NativeClosure<'_>).wrapping_byte_sub(crate::env::function::FN_NATIVE);
        (f.addr() as u64)
            | (self.at as u64) << native_word::AT_SHIFT
            | (self.cont as u64) << native_word::CONT_SHIFT
            | (self.ok as u64) << native_word::OK_SHIFT
    }
}

/// Write a complete header at `hdr`. Volatile only to keep the words four
/// single stores: the M4 does not forward a pair store to the one-word
/// loads of RETURN and the continuations.
///
/// # Safety
/// `hdr .. hdr + 4` is inside the stack.
#[inline(always)]
pub(crate) unsafe fn write_hdr<'gc>(
    hdr: *mut Value<'gc>,
    func: u64,
    ret: u64,
    caller: *mut Value<'gc>,
    pc: *const Instruction,
) {
    unsafe {
        let p = hdr.cast::<u64>();
        p.write_volatile(func);
        p.add(1).write_volatile(ret);
        p.add(2).write_volatile(caller as usize as u64);
        p.add(3).write_volatile(pc as usize as u64);
    }
}

/// Write nil to `n` slots at `p`. The opaque pointer keeps this a loop: as a
/// `memset` call it would give every handler using it a stack frame.
///
/// # Safety
/// `p .. p + n` is in bounds.
#[inline(always)]
pub(crate) unsafe fn fill_nil<'gc>(mut p: *mut Value<'gc>, n: usize) {
    for _ in 0..n {
        unsafe {
            p.write(Value::nil());
            p = p.add(1);
        }
        #[allow(clippy::pointers_in_nomem_asm_block)]
        unsafe {
            core::arch::asm!("/* {0} */", inout(reg) p, options(nomem, nostack, preserves_flags));
        }
    }
}

/// Copy `n` values from `src` to `dst` in ascending order, so `dst` may
/// overlap `src` from below. A loop like [`fill_nil`].
///
/// # Safety
/// Both ranges are in bounds, and `dst <= src` if they overlap.
#[inline(always)]
pub(crate) unsafe fn copy_values<'gc>(
    mut dst: *mut Value<'gc>,
    mut src: *const Value<'gc>,
    n: usize,
) {
    for _ in 0..n {
        unsafe {
            dst.write(src.read());
            dst = dst.add(1);
            src = src.add(1);
        }
        #[allow(clippy::pointers_in_nomem_asm_block)]
        unsafe {
            core::arch::asm!("/* {0} */", inout(reg) dst, options(nomem, nostack, preserves_flags));
        }
    }
}

/// Copy `n` values from `src` to `dst` in descending order, so `dst` may
/// overlap `src` from above. A loop like [`copy_values`].
///
/// # Safety
/// Both ranges are in bounds, and `dst >= src` if they overlap.
#[inline(always)]
pub(crate) unsafe fn copy_values_up<'gc>(dst: *mut Value<'gc>, src: *const Value<'gc>, n: usize) {
    let mut i = n;
    while i > 0 {
        i -= 1;
        unsafe { dst.add(i).write(src.add(i).read()) };
        #[allow(clippy::pointers_in_nomem_asm_block)]
        unsafe {
            core::arch::asm!("/* {0} */", inout(reg) i, options(nomem, nostack, preserves_flags));
        }
    }
}

/// Land `nret` values from `src` as `wanted` values at `dst`: the first
/// `min(nret, wanted)` copied, the rest nil.
///
/// # Safety
/// As [`copy_values`] for the copied part, `dst .. dst + wanted` in bounds.
#[inline(always)]
pub(crate) unsafe fn land_results<'gc>(
    dst: *mut Value<'gc>,
    src: *const Value<'gc>,
    nret: usize,
    wanted: usize,
) {
    let n = nret.min(wanted);
    unsafe {
        copy_values(dst, src, n);
        fill_nil(dst.add(n), wanted - n);
    }
}

/// A frame seen while walking a thread's frames, innermost first.
#[derive(Clone, Copy)]
pub(crate) struct Frame<'gc> {
    pub(crate) base: *mut Value<'gc>,
    pub(crate) func: u64,
    pub(crate) ret: u64,
    /// This frame's current pc: the published `top_pc` for the top frame,
    /// the frame above's header word 3 or a compiled frame's call site
    /// otherwise. Meaningless for a native.
    pub(crate) pc: *const Instruction,
    /// The entry record of the level the frame runs in (`vm::stack`), 0
    /// where there are none.
    #[cfg(jit)]
    pub(crate) level: usize,
    /// For a compiled frame below a level: its native frame pointer and the
    /// call it is in, whose snapshot names what it keeps in spill slots.
    #[cfg(jit)]
    pub(crate) compiled: Option<(usize, *const Site, *const Region<'static>)>,
    /// A frame inlined into the compiled frame below it, which a call from its
    /// body is made in: no header of its own (`ret` is 0), its slots part of
    /// the compiled frame's window.
    #[cfg(jit)]
    pub(crate) inlined: bool,
}

impl<'gc> Frame<'gc> {
    #[inline]
    pub(crate) fn is_native(&self) -> bool {
        self.ret & flag::NATIVE != 0
    }

    /// The synthetic frame a frameless `pcall` counts as (`frames`).
    #[inline]
    pub(crate) fn is_elided(&self) -> bool {
        self.func == 0 && self.ret == flag::NATIVE
    }

    /// Whether header words 2 and 3 are dead: the walk finds the caller of
    /// a frame returning through `ret_to_native` in its level's record, of
    /// one through `ret_shim` in `ThreadState::shim`, and of a fast-called
    /// one through its native frame, and calls from compiled code leave them
    /// holding whatever was there.
    pub(crate) fn caller_words_dead(&self) -> bool {
        cfg_select! {
            jit => {
                let ret = self.ret & !flag::MASK;
                ret == crate::vm::stack::ret_to_native_bits()
                    || ret == crate::vm::stack::ret_shim_bits()
                    || self.compiled.is_some_and(|(fp, ..)| {
                        // SAFETY: a compiled frame's saved return address is at `fp + 8`.
                        unsafe { *((fp + 8) as *const usize) != crate::vm::stack::level_land() }
                    })
            }
            _ => false,
        }
    }

    /// Whether the continuation is `h`.
    #[inline]
    pub(crate) fn returns_through(&self, h: Handler) -> bool {
        self.ret & !flag::MASK == crate::vm::abi::handler_bits(h)
    }

    /// The Lua frame's closure.
    pub(crate) fn closure(&self) -> LuaFn<'gc> {
        debug_assert!(!self.is_native());
        unsafe { LuaFn::from_ptr((self.func & PTR_MASK) as usize as *const FunctionKind<'gc>) }
    }

    /// `pc` as an index into the closure's code.
    pub(crate) fn pc_index(&self) -> usize {
        debug_assert!(!self.is_native());
        unsafe { self.pc.offset_from_unsigned(self.closure().code) }
    }

    /// The source line the Lua frame executes (`pc` points past it).
    pub(crate) fn line(&self) -> Option<u32> {
        if self.is_native() || self.pc.is_null() {
            return None;
        }
        let idx = self.pc_index().checked_sub(1)?;
        self.closure().proto.line_for_pc(idx)
    }
}

/// The thread's frames from the published top down. Headers chain the frames a
/// level runs; a level's first frame returns through `ret_to_native`, and below
/// it are the compiled frames of the code that started the level, which its
/// entry record names: the walk follows their frame records, each frame's
/// region and call site from its return address, down to the frame dispatch
/// entered, whose header is complete. A call site in an inlined body shows the
/// frames inlined around it first (`Frame::inlined`), from its snapshot's frame
/// chain. A `pcall`/`xpcall` that called a frame without a frame of its own
/// still counts as a level: a synthetic native frame follows the frame it
/// called, so error levels match the reference.
pub(crate) fn frames<'gc>(ts: &ThreadState<'gc>) -> Walk<'gc> {
    Walk {
        base: ts.top_base,
        pc: ts.top_pc,
        #[cfg(jit)]
        rec: ts.record,
        #[cfg(jit)]
        level: ts.record,
        #[cfg(jit)]
        shim: ts.shim,
        #[cfg(jit)]
        cross: false,
        #[cfg(jit)]
        compiled: None,
        elided: None,
        #[cfg(jit)]
        queue: [None; 3],
        #[cfg(jit)]
        queued: 0,
    }
}

/// The walk of [`frames`]: raw pointers into the thread's stacks, so the
/// unwinder can pop frames while it walks.
pub(crate) struct Walk<'gc> {
    base: *mut Value<'gc>,
    pc: *const Instruction,
    /// The innermost entry record not crossed yet.
    #[cfg(jit)]
    rec: usize,
    #[cfg(jit)]
    level: usize,
    /// `ThreadState::shim`.
    #[cfg(jit)]
    shim: [usize; 2],
    /// The frame just walked was a level's first: its caller is compiled.
    #[cfg(jit)]
    cross: bool,
    /// Walking compiled frames: the next one's frame pointer, return
    /// address, and its callee's base; for the first, whether that may be
    /// `BASE` from a record, the frame's own where its site is a level's.
    #[cfg(jit)]
    compiled: Option<(usize, usize, *mut Value<'gc>, bool)>,
    elided: Option<Frame<'gc>>,
    /// The frames of the compiled frame just reached that come after its
    /// innermost inlined one: its other inlined frames, then itself, the
    /// last first.
    #[cfg(jit)]
    queue: [Option<Frame<'gc>>; 3],
    #[cfg(jit)]
    queued: usize,
}

impl<'gc> Iterator for Walk<'gc> {
    type Item = Frame<'gc>;

    fn next(&mut self) -> Option<Frame<'gc>> {
        if let Some(f) = self.elided.take() {
            return Some(f);
        }
        #[cfg(jit)]
        if let Some(f) = self.next_compiled() {
            return Some(f);
        }
        if self.base.is_null() {
            return None;
        }
        let base = self.base;
        let f = unsafe {
            Frame {
                base,
                func: func_word(base),
                ret: ret_word(base),
                pc: self.pc,
                #[cfg(jit)]
                level: self.level,
                #[cfg(jit)]
                compiled: None,
                #[cfg(jit)]
                inlined: false,
            }
        };
        self.header_caller(&f);
        self.elide(f);
        Some(f)
    }
}

impl<'gc> Walk<'gc> {
    /// The next frame if it is compiled or inlined into one: queued, past a
    /// level's first frame, or below the bottom of a level's run.
    #[cfg(jit)]
    fn next_compiled(&mut self) -> Option<Frame<'gc>> {
        if self.queued > 0 {
            self.queued -= 1;
            let f = self.queue[self.queued].take().expect("a queued frame");
            self.elide(f);
            return Some(f);
        }
        let below = self.rec != 0
            && !self.base.is_null()
            && (self.base as usize) < unsafe { (*(self.rec as *const EntryRecord)).first };
        if self.compiled.is_none() && (self.cross || below) {
            self.cross = false;
            // SAFETY: the thread's records chain from `ts.record`.
            let r = unsafe { &*(self.rec as *const EntryRecord) };
            self.compiled = Some((r.fp, r.lr, r.base() as *mut Value<'gc>, true));
            self.rec = r.prev;
            self.level = r.prev;
        }
        let (fp, ra, child, first) = self.compiled?;
        // SAFETY: the return address into a compiled frame names its
        // region and one of its call sites.
        let (f, next) = unsafe {
            let region = Region::of_return(ra);
            let (site, _) = (*region)
                .site(ra)
                .expect("a return address without its site");
            // A record's child is the function slot's base already
            // (`vm::stack::EntryRecord::x`); a compiled frame's is its own.
            let base = if first && site.level {
                child
            } else if first {
                child.sub(site.hdr as usize + HDR)
            } else {
                child.sub(d(child) + site.hdr as usize + HDR)
            };
            let f = Frame {
                base,
                func: func_word(base),
                ret: ret_word(base),
                pc: site.pc_after as usize as *const Instruction,
                level: self.level,
                compiled: Some((fp, site as *const Site, region)),
                inlined: false,
            };
            let lr = *((fp + 8) as *const usize);
            let next = (lr != crate::vm::stack::level_land())
                .then(|| (*(fp as *const usize), lr, base, false));
            (f, next)
        };
        self.compiled = next;
        if next.is_none() {
            // Dispatch entered it: its header goes on as any other,
            // complete or a level's first.
            self.header_caller(&f);
        }
        // SAFETY: as above.
        let f = unsafe { self.expand(f) };
        self.elide(f);
        Some(f)
    }

    /// Go on to the caller of `f`, whose header names it: through its
    /// caller words, or below its level for a level's first frame, whose
    /// caller is compiled, as is a native's that `jit_call_native` runs.
    fn header_caller(&mut self, f: &Frame<'gc>) {
        #[cfg(jit)]
        {
            let ret = f.ret & !flag::MASK;
            if ret == crate::vm::stack::ret_to_native_bits() {
                self.cross = true;
                return;
            } else if ret == crate::vm::stack::ret_shim_bits() {
                self.compiled = Some((self.shim[0], self.shim[1], f.base, true));
                return;
            }
        }
        unsafe { (self.pc, self.base) = (caller_pc(f.base), caller_base(f.base)) };
    }

    fn elide(&mut self, f: Frame<'gc>) {
        if f.returns_through(crate::vm::native::ret_pcall)
            || f.returns_through(crate::vm::native::ret_xpcall)
        {
            self.elided = Some(Frame {
                base: f.base,
                func: 0,
                ret: flag::NATIVE,
                pc: std::ptr::null(),
                #[cfg(jit)]
                level: f.level,
                #[cfg(jit)]
                compiled: None,
                #[cfg(jit)]
                inlined: false,
            });
        }
    }

    /// The innermost of the frames inlined into compiled frame `f0` that its
    /// call is made from, or `f0` itself; the others and `f0` are queued.
    /// Each frame's pc is past its call of the next; a callee known by its
    /// prototype is the site's entry for its header slot, as an exit
    /// writes it.
    ///
    /// # Safety
    /// `f0` is a compiled frame from the walk.
    #[cfg(jit)]
    unsafe fn expand(&mut self, f0: Frame<'gc>) -> Frame<'gc> {
        use crate::jit::region::{DYNAMIC, Loc};
        let (fp, site, region) = f0.compiled.expect("a compiled frame");
        let (site, region) = unsafe { (&*site, &*region) };
        let snap = crate::jit::region::SnapView::decode(&region.snaps[site.snap as usize..]);
        let mut cur = f0;
        let mut code = f0.closure().code;
        for fr in snap.frames() {
            // A tail callee in the compiled frame's place.
            if fr.delta == 0 {
                let callee = region.pool[fr.func as usize]
                    .get_function()
                    .and_then(|f| f.as_lua())
                    .expect("an inlined Lua closure");
                cur.func = lua_func_word(callee, 0);
                code = callee.code;
                continue;
            }
            cur.pc = unsafe { code.add(fr.caller_pc as usize + 1) };
            self.queue[self.queued] = Some(cur);
            self.queued += 1;
            let v = if fr.func & DYNAMIC != 0 {
                let reg = unsafe { cur.base.offset_from_unsigned(f0.base) } + fr.a as usize;
                let e = snap.entry(reg).expect("an entry for a dynamic callee");
                let w = match e.loc {
                    Loc::Spill(i) => unsafe {
                        *(crate::jit::spill_addr(fp, i as usize) as *const u64)
                    },
                    Loc::Slot(r) => unsafe { *(f0.base.add(r as usize) as *const u64) },
                    loc => crate::jit::const_word(region, loc),
                };
                unsafe { Value::from_raw(w) }
            } else {
                region.pool[fr.func as usize]
            };
            let callee = v
                .get_function()
                .and_then(|f| f.as_lua())
                .expect("an inlined Lua closure");
            cur = Frame {
                base: unsafe { cur.base.add(fr.delta as usize) },
                func: lua_func_word(callee, 0),
                ret: 0,
                pc: std::ptr::null(),
                level: f0.level,
                compiled: None,
                inlined: true,
            };
            code = callee.code;
        }
        cur.pc = site.pc_after as usize as *const Instruction;
        cur
    }
}
