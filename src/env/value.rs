use core::hash::{Hash, Hasher};
use std::hint;
use std::marker::PhantomData;

use crate::dmm::{Collect, Finalization, Gc, Mutation, collect::Trace};
use crate::env::function::Function;
use crate::env::string::LuaString;
use crate::env::table::Table;
use crate::env::thread::Thread;
use crate::env::userdata::Userdata;

#[derive(Clone, Copy, Collect, PartialEq, Eq, Debug)]
#[collect(internal, require_static)]
#[repr(u8)]
pub enum ValueKind {
    Nil = 0,
    Boolean = 1,
    Integer = 2,
    Float = 3,
    String = 4,
    Table = 5,
    Function = 6,
    Thread = 7,
    Userdata = 8,
}

// NaN-boxed. Floats are stored as their raw bits; every other value lives in the negative quiet
// NaN space, `QNAN_NEG | tag << 48 | payload`. Tag 0 is deliberately unused so the hardware
// default NaN and its negation (`0x7FF8…`/`0xFFF8…`, the only NaNs arithmetic produces) stay plain
// floats; only a NaN with a crafted payload can reach the box space, and `float` remaps it.
const QNAN_NEG: u64 = 0xFFF8_0000_0000_0000;
pub(crate) const TAG_SHIFT: u32 = 48;
/// The first word of a box: every word below is a float.
pub(crate) const BOX: u64 = QNAN_NEG | 1 << TAG_SHIFT;
pub(crate) const PAYLOAD_MASK: u64 = (1 << TAG_SHIFT) - 1;
const CANONICAL_NAN: u64 = 0x7FF8_0000_0000_0000;

// Tag 7 holds the immediates. Small ints fill the payload's top half with ones so the whole top
// word is 0xFFFF_FFFF: boxing a zero-extended i32 is one `orr` with a logical immediate and the
// low word can be used as a `w` register without sign extension. nil/false/true sit just below.
pub(crate) const TAG_USERDATA: u64 = 1;
pub(crate) const TAG_BOXED_INT: u64 = 2;
pub(crate) const TAG_STRING: u64 = 3;
/// A string value's bits above its payload, the value address of its box.
#[cfg(jit)]
pub(crate) const STRING_BITS: u64 = QNAN_NEG | TAG_STRING << TAG_SHIFT;
pub(crate) const TAG_TABLE: u64 = 4;
const TAG_FUNCTION: u64 = 5;
/// A function value's bits but its payload, the closure's address.
#[cfg(jit)]
pub(crate) const FUNCTION_BITS: u64 = QNAN_NEG | TAG_FUNCTION << TAG_SHIFT;
pub(crate) const TAG_THREAD: u64 = 6;
const TAG_IMMEDIATE: u64 = 7;

/// The value word of a heap object's pointer `ptr` under tag `tag`.
#[cfg(jit)]
pub(crate) const fn boxed(tag: u64, ptr: u64) -> u64 {
    QNAN_NEG | tag << TAG_SHIFT | ptr
}

/// The tag of a heap type's values (`TAG_*`).
#[cfg(jit)]
pub(crate) const TAG_FUN: u64 = TAG_FUNCTION;

/// A small integer's upper word: all ones.
pub(crate) const SMALL_INT: u64 = 0xFFFF_FFFF_0000_0000;
pub(crate) const NIL: u64 = 0xFFFF_FFFE_0000_0000;
pub(crate) const FALSE: u64 = NIL | 1;
pub(crate) const TRUE: u64 = NIL | 2;

const fn tag_words(tag: u64) -> (u64, u64) {
    let lo = QNAN_NEG | tag << TAG_SHIFT;
    (lo, lo | PAYLOAD_MASK)
}

/// Each type's first and last word, in the order of their words: floats,
/// userdata, boxed integers, strings, tables, functions, threads (index =
/// tag), nil, false, true, small integers. Every value's word is in one;
/// the JIT tests a run of them as one range, and slot kinds are arcs of it.
pub(crate) const TYPE_WORDS: [(u64, u64); 11] = [
    (0, BOX - 1),
    tag_words(TAG_USERDATA),
    tag_words(TAG_BOXED_INT),
    tag_words(TAG_STRING),
    tag_words(TAG_TABLE),
    tag_words(TAG_FUNCTION),
    tag_words(TAG_THREAD),
    (NIL, NIL),
    (FALSE, FALSE),
    (TRUE, TRUE),
    (SMALL_INT, u64::MAX),
];

// What the type tests compute with: ascending runs; floats to threads abut,
// a tag's high 16 bits `0xFFF8 + tag` (`asr #48` gives `tag - 8`); nil,
// false and true consecutive in one upper word.
const _: () = {
    let mut k = 0;
    while k + 1 < TYPE_WORDS.len() {
        assert!(TYPE_WORDS[k].1 < TYPE_WORDS[k + 1].0);
        k += 1;
    }
    let mut t = 1;
    while t <= TAG_THREAD as usize {
        assert!(TYPE_WORDS[t].0 == TYPE_WORDS[t - 1].1 + 1);
        assert!(TYPE_WORDS[t].0 >> TAG_SHIFT == 0xFFF8 + t as u64);
        t += 1;
    }
    assert!(FALSE == NIL + 1 && TRUE == NIL + 2 && NIL >> 32 == TRUE >> 32);
    assert!(SMALL_INT >> 32 == 0xFFFF_FFFF);
};

// Guarantees `bits` sits at offset 0 and spans the whole 8 bytes: read_float/
// write_float cast `&Value`/`&mut Value` straight to `*const f64`/`*mut f64` and
// rely on that, not just on the size assert below.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Value<'gc> {
    bits: u64,
    _marker: PhantomData<&'gc ()>,
}

const _: () = assert!(size_of::<Value<'_>>() == 8);

impl<'gc> Value<'gc> {
    #[inline(always)]
    const fn from_bits(bits: u64) -> Self {
        Self {
            bits,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    fn boxed(tag: u64, payload: u64) -> Self {
        debug_assert!(tag != 0 && payload & !PAYLOAD_MASK == 0);
        Self::from_bits(QNAN_NEG | tag << TAG_SHIFT | payload)
    }

    #[inline(always)]
    fn is_boxed(&self) -> bool {
        self.bits >= BOX
    }

    /// Only meaningful when `is_boxed`.
    #[inline(always)]
    fn tag(&self) -> u64 {
        (self.bits >> TAG_SHIFT) & 7
    }

    #[inline(always)]
    fn payload(&self) -> u64 {
        self.bits & PAYLOAD_MASK
    }

    #[inline(always)]
    fn is_tag(&self, tag: u64) -> bool {
        self.bits >> TAG_SHIFT == (QNAN_NEG >> TAG_SHIFT) | tag
    }

    #[inline(always)]
    fn ptr<T>(&self) -> Gc<'gc, T> {
        unsafe { Gc::from_ptr(self.payload() as usize as *const T) }
    }

    #[inline(always)]
    fn from_ptr<T>(tag: u64, v: Gc<'gc, T>) -> Self {
        Self::boxed(tag, Gc::as_ptr(v) as usize as u64)
    }

    #[inline(always)]
    pub fn nil() -> Self {
        Self::from_bits(NIL)
    }

    #[inline(always)]
    pub fn is_nil(&self) -> bool {
        self.bits == NIL
    }

    #[inline(always)]
    pub fn boolean(v: bool) -> Self {
        Self::from_bits(if v { TRUE } else { FALSE })
    }

    #[inline(always)]
    pub fn get_boolean(&self) -> Option<bool> {
        match self.bits {
            FALSE => Some(false),
            TRUE => Some(true),
            _ => None,
        }
    }

    /// Integers outside `i32` are heap-allocated, so this needs the mutation context.
    #[inline(always)]
    pub fn integer(mc: &Mutation<'gc>, v: i64) -> Self {
        if let Ok(small) = i32::try_from(v) {
            Self::small(small)
        } else {
            Self::boxed_integer(mc, v)
        }
    }

    // Kept out of line so the allocator doesn't get inlined into every arithmetic handler.
    //
    // `v` must not fit `i32`: `Hash` hashes a boxed int by its dereferenced value but a
    // small int by its raw bits, so a boxed and a small `Value` holding the same in-range
    // `i64` would be `Eq` (which does dereference) but hash unequal, corrupting any table
    // keyed on them. `integer` is the only caller and already guarantees this.
    #[cold]
    #[inline(never)]
    fn boxed_integer(mc: &Mutation<'gc>, v: i64) -> Self {
        debug_assert!(
            i32::try_from(v).is_err(),
            "boxed_integer called with an i32-range value"
        );
        Self::from_ptr(TAG_BOXED_INT, Gc::new(mc, v))
    }

    /// An integer that is known to fit inline; never allocates.
    #[inline(always)]
    pub fn small(v: i32) -> Self {
        Self::from_bits(SMALL_INT | v as u32 as u64)
    }

    /// The inline integer, if this is one. Heap-boxed integers report `None`; this is the
    /// fast-path check, `get_integer` is the complete one.
    #[inline(always)]
    pub fn get_small(&self) -> Option<i32> {
        if crate::utils::hint::likely(self.bits >> 32 == SMALL_INT >> 32) {
            Some(self.bits as i32)
        } else {
            None
        }
    }

    /// Both inline integers with one compare: the top words are all ones in both operands
    /// exactly when they are in their AND.
    #[inline(always)]
    pub fn both_small(a: &Self, b: &Self) -> Option<(i32, i32)> {
        if a.bits & b.bits >= SMALL_INT {
            Some((a.bits as i32, b.bits as i32))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn get_integer(&self) -> Option<i64> {
        if let Some(i) = self.get_small() {
            Some(i as i64)
        } else if self.is_tag(TAG_BOXED_INT) {
            Some(*self.ptr::<i64>())
        } else {
            None
        }
    }

    /// Every NaN becomes the canonical quiet NaN, so a payload NaN (from bits, or a
    /// signalling one quieting) can never reach box space. Hardware add, sub, mul, div, neg
    /// and abs of canonical floats stay out of box space on their own, so handlers store
    /// those results with `write_float_unchecked`.
    #[inline(always)]
    pub fn float(v: f64) -> Self {
        Self::from_bits(if v.is_nan() {
            CANONICAL_NAN
        } else {
            v.to_bits()
        })
    }

    /// Both floats, one compare: the larger of two bit patterns is below box space exactly
    /// when both are. The floats come from `read_float`, separate FP loads: built from the
    /// integer loads they would cost a GPR-to-FPR move on the result path.
    #[inline(always)]
    pub fn both_float(a: &Self, b: &Self) -> Option<(f64, f64)> {
        if a.bits.max(b.bits) < BOX {
            Some((a.read_float(), b.read_float()))
        } else {
            None
        }
    }

    /// An inline integer and a float.
    #[inline(always)]
    pub fn small_float(a: &Self, b: &Self) -> Option<(i32, f64)> {
        if a.bits >> 32 == SMALL_INT >> 32 && b.bits < BOX {
            Some((a.bits as i32, b.read_float()))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn is_float(&self) -> bool {
        !self.is_boxed()
    }

    /// A float or an integer, inline or boxed.
    #[inline(always)]
    pub fn is_number(&self) -> bool {
        self.is_float() || self.get_small().is_some() || self.is_tag(TAG_BOXED_INT)
    }

    /// The float in this slot, read straight from memory. Volatile so LLVM keeps it a separate
    /// FP-register load instead of reusing the integer load of the tag check, which would cost a
    /// GPR->FPR move on the hot path.
    ///
    /// Garbage (some other bit pattern read as a float) if the slot isn't actually a float —
    /// the caller's job to have checked `is_float` first — but never unsound: every 64-bit
    /// pattern is a valid `f64`, so this can't misinterpret memory the way a wrong-`T` pointer
    /// cast could.
    #[inline(always)]
    pub fn read_float(&self) -> f64 {
        unsafe { core::ptr::read_volatile(self as *const Self as *const f64) }
    }

    /// `*self = Value::float(f)`, storing from the FP register directly; the box-space
    /// check then runs off the result's critical path. The fixup is a second volatile store
    /// so it stays a never-taken branch rather than a select or a call with a frame.
    #[inline(always)]
    pub fn write_float(&mut self, f: f64) {
        unsafe {
            core::ptr::write_volatile(self as *mut Self as *mut f64, f);
            if crate::utils::hint::unlikely(f.to_bits() >= BOX) {
                core::ptr::write_volatile(self as *mut Self as *mut u64, CANONICAL_NAN);
            }
        }
    }

    /// A plain store of a float that is known to be outside box space: the result of a
    /// hardware add, sub, mul, div, neg or abs of canonical operands.
    #[inline(always)]
    pub fn write_float_unchecked(&mut self, f: f64) {
        debug_assert!(f.to_bits() < BOX, "a float in box space");
        unsafe { core::ptr::write_volatile(self as *mut Self as *mut f64, f) }
    }

    #[inline(always)]
    pub fn get_float(&self) -> Option<f64> {
        if self.is_boxed() {
            return None;
        }

        Some(f64::from_bits(self.bits))
    }

    #[inline(always)]
    pub fn string(v: LuaString<'gc>) -> Self {
        Self::from_ptr(TAG_STRING, v.inner())
    }

    #[inline(always)]
    pub fn get_string(&self) -> Option<LuaString<'gc>> {
        if !self.is_tag(TAG_STRING) {
            return None;
        }

        Some(LuaString::from_inner(self.ptr()))
    }

    #[inline(always)]
    pub fn table(v: Table<'gc>) -> Self {
        Self::from_ptr(TAG_TABLE, v.inner())
    }

    #[inline(always)]
    pub fn get_table(&self) -> Option<Table<'gc>> {
        if !self.is_tag(TAG_TABLE) {
            return None;
        }

        Some(Table::from_inner(self.ptr()))
    }

    #[inline(always)]
    pub fn function(v: Function<'gc>) -> Self {
        Self::from_ptr(TAG_FUNCTION, v.inner())
    }

    #[inline(always)]
    pub fn get_function(&self) -> Option<Function<'gc>> {
        if !self.is_tag(TAG_FUNCTION) {
            return None;
        }

        Some(Function::from_inner(self.ptr()))
    }

    #[inline(always)]
    pub fn thread(v: Thread<'gc>) -> Self {
        Self::from_ptr(TAG_THREAD, v.inner())
    }

    #[inline(always)]
    pub fn get_thread(&self) -> Option<Thread<'gc>> {
        if !self.is_tag(TAG_THREAD) {
            return None;
        }

        Some(Thread::from_inner(self.ptr()))
    }

    #[inline(always)]
    pub fn userdata(v: Userdata<'gc>) -> Self {
        Self::from_ptr(TAG_USERDATA, v.inner())
    }

    #[inline(always)]
    pub fn get_userdata(&self) -> Option<Userdata<'gc>> {
        if !self.is_tag(TAG_USERDATA) {
            return None;
        }

        Some(Userdata::from_inner(self.ptr()))
    }

    #[inline(always)]
    pub fn is_falsy(&self) -> bool {
        self.bits.wrapping_sub(NIL) < 2
    }

    #[inline(always)]
    pub fn kind(self) -> ValueKind {
        if !self.is_boxed() {
            return ValueKind::Float;
        }

        match self.tag() {
            TAG_IMMEDIATE => match self.bits {
                NIL => ValueKind::Nil,
                FALSE | TRUE => ValueKind::Boolean,
                _ => ValueKind::Integer,
            },
            TAG_BOXED_INT => ValueKind::Integer,
            TAG_STRING => ValueKind::String,
            TAG_TABLE => ValueKind::Table,
            TAG_FUNCTION => ValueKind::Function,
            TAG_THREAD => ValueKind::Thread,
            TAG_USERDATA => ValueKind::Userdata,
            _ => unsafe { hint::unreachable_unchecked() },
        }
    }

    pub fn type_name(&self) -> &'static str {
        match self.kind() {
            ValueKind::Nil => "nil",
            ValueKind::Boolean => "boolean",
            ValueKind::Integer | ValueKind::Float => "number",
            ValueKind::String => "string",
            ValueKind::Table => "table",
            ValueKind::Function => "function",
            ValueKind::Thread => "thread",
            ValueKind::Userdata => "userdata",
        }
    }
}

impl<'gc> From<Function<'gc>> for Value<'gc> {
    #[inline(always)]
    fn from(f: Function<'gc>) -> Self {
        Value::function(f)
    }
}

// Boxed integers compare and hash by value so that equal integers are interchangeable regardless
// of which side got heap-allocated.
impl<'gc> PartialEq for Value<'gc> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.bits == other.bits {
            return true;
        }

        if self.is_tag(TAG_BOXED_INT) || other.is_tag(TAG_BOXED_INT) {
            self.get_integer() == other.get_integer()
        } else {
            false
        }
    }
}

impl<'gc> Eq for Value<'gc> {}

impl<'gc> Value<'gc> {
    /// Bit identity, unlike `PartialEq`: never dereferences, so two differently-boxed
    /// equal integers compare unequal.
    #[inline(always)]
    pub(crate) fn same_bits(&self, other: &Self) -> bool {
        self.bits == other.bits
    }

    /// The raw encoding, to pass a value through a register that holds a
    /// `u64` (see `meta_call`).
    #[inline(always)]
    pub(crate) fn to_raw(self) -> u64 {
        self.bits
    }

    /// The value of a raw encoding.
    ///
    /// # Safety
    /// `bits` came from `to_raw` of a value that is live.
    #[inline(always)]
    pub(crate) unsafe fn from_raw(bits: u64) -> Self {
        Self::from_bits(bits)
    }

    /// An object a weak table may drop. Strings and boxed integers are collectable but count
    /// as values (§2.5.4).
    #[inline(always)]
    pub(crate) fn is_weak_object(&self) -> bool {
        self.is_boxed()
            && matches!(
                self.tag(),
                TAG_TABLE | TAG_FUNCTION | TAG_THREAD | TAG_USERDATA
            )
    }

    #[inline(always)]
    fn is_object(self) -> bool {
        // Objects' words run from the first box to the immediates (`TYPE_WORDS`).
        self.bits.wrapping_sub(BOX) < (TAG_IMMEDIATE - TAG_USERDATA) << TAG_SHIFT
    }

    /// This value's object, erased; `None` for non-objects.
    #[inline(always)]
    fn object(self) -> Option<Gc<'gc, ()>> {
        // The range check with an unreachable fallthrough, and `from_inner` over `get_*`, let
        // LLVM fold the arms into one address computation.
        if !self.is_object() {
            return None;
        }
        // `from_ptr` steps back over the header using each type's own layout.
        unsafe {
            Some(match self.tag() {
                TAG_BOXED_INT => Gc::erase(self.ptr::<i64>()),
                TAG_STRING => Gc::erase(LuaString::from_inner(self.ptr()).inner()),
                TAG_TABLE => Gc::erase(Table::from_inner(self.ptr()).inner()),
                TAG_FUNCTION => Gc::erase(Function::from_inner(self.ptr()).inner()),
                TAG_THREAD => Gc::erase(Thread::from_inner(self.ptr()).inner()),
                TAG_USERDATA => Gc::erase(Userdata::from_inner(self.ptr()).inner()),
                _ => hint::unreachable_unchecked(),
            })
        }
    }

    /// Whether marking has not reached this value's object; false for non-objects.
    #[inline]
    pub(crate) fn is_dead(self, fc: &Finalization<'gc>) -> bool {
        self.object().is_some_and(|gc| Gc::is_dead(fc, gc))
    }

    /// Keep this value's object, and everything it reaches, alive this cycle.
    #[inline]
    pub(crate) fn resurrect(self, fc: &Finalization<'gc>) {
        if let Some(gc) = self.object() {
            Gc::resurrect(fc, gc);
        }
    }
}

impl<'gc> Hash for Value<'gc> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.is_tag(TAG_BOXED_INT) {
            state.write_u64(*self.ptr::<i64>() as u64);
        } else {
            state.write_u64(self.bits);
        }
    }
}

#[inline]
pub(crate) fn value_hash(v: Value<'_>) -> u64 {
    use std::hash::BuildHasher;
    foldhash::fast::FixedState::default().hash_one(v)
}

/// Trace the objects among `values`. Big runs, arrays, mostly hold none: they are tested eight at
/// a time, in a fold (`any` stops early, which does not vectorize).
#[inline]
pub(crate) fn trace_values<'gc, T: Trace<'gc>>(cc: &mut T, values: &[Value<'gc>]) {
    let (chunks, rest) = values.as_chunks::<8>();
    for c in chunks {
        if c.iter().fold(false, |any, v| any | v.is_object()) {
            cc.trace(c);
        }
    }
    cc.trace(rest);
}

unsafe impl<'gc> Collect<'gc> for Value<'gc> {
    #[inline(always)]
    fn trace<T: Trace<'gc>>(&self, cc: &mut T) {
        if let Some(gc) = self.object() {
            cc.trace_gc(gc);
        }
    }
}
