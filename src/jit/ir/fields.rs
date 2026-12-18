//! The fields compiled code reads and writes at a fixed offset from a
//! pointer: one row gives a field's offset, width, representation and
//! abstract heap.
//! A `Load` or `Store` names its field in `aux`; an indexed field takes the
//! index of its 8-byte slot in `c`, and each index is a heap key of its own.

use super::ops::Heaps;
use super::types::{Rep, TypeSet};
use crate::jit::layout;

pub(crate) struct FieldInfo {
    pub(crate) name: &'static str,
    pub(crate) off: i32,
    /// Bytes: a load of fewer than its representation's zero-extends.
    pub(crate) width: u8,
    pub(crate) rep: Rep,
    /// What a `Val` field holds, by its definition.
    pub(crate) set: TypeSet,
    pub(crate) heap: Heaps,
    pub(crate) indexed: bool,
}

macro_rules! fields {
    ($($name:ident $off:expr, $width:literal $rep:ident $set:ident $heap:ident $indexed:literal;)*) => {
        #[repr(u16)]
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub(crate) enum Field { $($name),* }

        pub(crate) static FIELDS: [FieldInfo; [$(Field::$name),*].len()] = [$(FieldInfo {
            name: stringify!($name),
            off: $off as i32,
            width: $width,
            rep: Rep::$rep,
            set: TypeSet::$set,
            heap: Heaps::$heap,
            indexed: $indexed,
        }),*];
    };
}

// name, offset, width, representation, types, heap, indexed. A table's fields are
// from its lock, a table value's payload; `IMMUTABLE` is memory nothing writes.
fields! {
    Shape    layout::T_SHAPE,  8 Ptr ANY SHAPE     false;
    // The spill array moves only as a transition grows it.
    Spill    layout::T_SPILL,  8 Ptr ANY SHAPE     false;
    Array    layout::T_ARRAY,  8 Ptr ANY ARR_SIZE  false;
    ASize    layout::T_ASIZE,  4 I32 ANY ARR_SIZE  false;
    // Where a table's length was last found: only a hint, which the code
    // reading it checks, so the slow search's write of it is no write here;
    // a store to the array makes the next length read it again.
    LenHint  layout::T_LEN_HINT, 4 I32 ANY ARR_ITEMS false;
    // A table's hash-part cell (null without one), and from it how many
    // integer keys it holds.
    Aux      layout::T_AUX,    8 Ptr ANY ARR_SIZE  false;
    AuxInts  layout::AUX_INTS, 8 I64 ANY ARR_SIZE  false;
    // A string's length in bytes, from its payload.
    StrLen   crate::env::LuaString::LEN_OFFSET, 8 I64 ANY IMMUTABLE false;
    // A string's byte, from its payload by the byte's offset in it
    // (`LoadIdx`, unscaled).
    StrByte  0,                1 I32 ANY IMMUTABLE false;
    // A named slot in the table, and one in its spill array (from that).
    Inline   layout::T_INLINE, 8 Val ANY FIELD     true;
    Spilled  0,                8 Val ANY FIELD     true;
    // An array part's element, from the array (`LoadIdx`).
    Item     0,                8 Val ANY ARR_ITEMS false;
    // A table's collector header: bit 0 set while no barrier is due.
    GcHeader layout::T_HEADER, 8 I64 ANY GC        false;
    // A boxed integer, from its pointer: a value's pointer is to the
    // object itself, past the collector's header.
    BoxedInt 0,                8 I64 ANY IMMUTABLE false;
    // A table's shape, read for one guard against a stable shape: past it
    // the word changes only with an invalidation, so no write kills it.
    StableShape layout::T_SHAPE, 8 Ptr ANY IMMUTABLE false;
    // A shape's class (null for none), and the class's metamethod bits.
    ShapeClass crate::env::Shape::MT_CACHE_OFFSET, 8 Ptr ANY IMMUTABLE false;
    ClassBits crate::env::MtCache::BITS_OFFSET, 4 I32 ANY META false;
    // The table a class's `__index` names (any other value: not compared
    // as one), as a value.
    ClassIndex crate::env::MtCache::INDEX_OFFSET, 8 Val ANY META false;
    // The frame's function, from the base: its closure under header flags.
    // It is the frame's for as long as that runs.
    FrameFn  -32,              8 Val FUN IMMUTABLE false;
    // The frame's word 0 whole: its top 16 bits are `d` (`vm::frame`), which
    // the frame never changes.
    FrameWord -32,             8 I64 ANY IMMUTABLE false;
    // The frame's word 0 as a tail call writes it for its callee: the cell.
    FrameCell -32,             8 Ptr ANY FRAME     false;
    // The frame's flags (`vm::frame::flag`), from the base.
    FrameFlags -24,            8 I64 ANY FRAME     false;
    // A Lua closure's upvalues, from the closure (the offset is the
    // runtime's, `compile::upvalues_offset`): a value, or a shared cell.
    // Immutable: a by-value upvalue never changes in its closure. A
    // `debug.setupvalue` or `upvaluejoin`, if added, must invalidate the
    // `Dep::Upval` dependencies.
    Upval    0,                8 Val ANY IMMUTABLE true;
    // The cell never changes, but no call's site could describe a pointer
    // to one: it is loaded again behind a call.
    UpvalCell 0,               8 Ptr ANY FRAME     true;
    // Where a cell's value is (a stack slot while open), and the value there.
    CellAt   crate::env::function::UpvalueCell::V_OFFSET, 8 Ptr ANY UPVAL false;
    CellValue 0,               8 Val ANY UPVAL     false;
    // The header a call writes, from the base by its slot `a` (the
    // caller's slots `a` to `a + 3`, `vm::frame`): a fast call's word 0, the function's cell,
    // then the continuation and flags, the caller's base and its pc. In the
    // frame's heap, which every call writes: a slot's knowledge outlives
    // them where the call's homes keep it.
    HdrCell  0,                8 Ptr ANY FRAME     true;
    HdrRet   8,                8 I64 ANY FRAME     true;
    HdrCaller 16,              8 Ptr ANY FRAME     true;
    HdrPc    24,               8 I64 ANY FRAME     true;
    // A function's kind byte (0 a Lua function of fixed arity, 1 a vararg
    // one, another a native's), its prototype, and the prototype's fast
    // entry, which changes only while no compiled code runs.
    FnKind   layout::FN_IS_VARARG, 1 I32 ANY IMMUTABLE false;
    FnProto  layout::FN_PROTO, 8 Ptr ANY IMMUTABLE false;
    ProtoFast layout::PROTO_FAST, 8 Ptr ANY FRAME  false;
    // A call's result, from its results pointer (`LoadIdx`).
    StackItem 0,               8 Val ANY FRAME     false;
    // The thread's first slot and its `top`, a slot's index.
    ThreadStack layout::THREAD_STACK, 8 Ptr ANY IMMUTABLE false;
    ThreadTop layout::THREAD_TOP, 8 I64 ANY FRAME  false;
    // The end of the stack's committed slots, which a call may move.
    ThreadStackEnd layout::THREAD_STACK_END, 8 Ptr ANY FRAME false;
    // The collector's allocation counter and its threshold, from the
    // arena's metrics.
    GcUsed   layout::GC_CHECK, 8 I64 ANY GC        false;
    GcLimit  layout::GC_CHECK + 8, 8 I64 ANY GC    false;
}

// A boxed value, a pointer, a 64-bit integer and a float fill 8 bytes; a
// 32-bit integer or a boolean is read from at most 4.
const _: () = {
    let mut k = 0;
    while k < FIELDS.len() {
        let f = &FIELDS[k];
        assert!(match f.rep {
            Rep::Val | Rep::Ptr | Rep::I64 | Rep::F64 => f.width == 8,
            Rep::I32 | Rep::B1 => matches!(f.width, 1 | 2 | 4),
            Rep::None => false,
        });
        k += 1;
    }
};

impl Field {
    pub(crate) fn info(aux: u16) -> &'static FieldInfo {
        &FIELDS[aux as usize]
    }

    /// The byte offset of an access to field `aux` at index `c`.
    pub(crate) fn offset(aux: u16, c: u32) -> i32 {
        let f = Field::info(aux);
        let upvalue = aux == Field::Upval as u16 || aux == Field::UpvalCell as u16;
        let base = if upvalue {
            crate::jit::compile::upvalues_offset() as i32
        } else {
            f.off
        };
        base + if f.indexed { 8 * c as i32 } else { 0 }
    }
}
