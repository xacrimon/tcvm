//! Site records: what the builder digested of each site's feedback, which
//! a generic op names by index (`aux`) and its rewrite reads in place of
//! the feedback and the heap. One table per compile, lent to the emitter
//! that runs.

use crate::env::shape::Kind;
use crate::env::table::SlotLoc;
use crate::jit::feedback::MAX_SHAPES;

/// What a field access does for receivers of one shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Form {
    /// The shape holds the key at `loc`.
    Own,
    /// The shape lacks the key: a load's nil, unless `__index` answers.
    Absent,
    /// A store adds the key at `loc`, moving the table to shape `to`.
    Transition,
    /// The helper's: a dictionary, or a store the interpreter keeps to its
    /// slow path.
    Helper,
    /// A load the shape lacks the key for, its class's `__index` walk
    /// answering at compile time (`walk`).
    Inherit,
}

/// What the compile-time `__index` walk found for a key (step 4b).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Found {
    /// No walk: a site whose receivers were never strings.
    None,
    /// No level holds the key.
    Nil,
    /// A slot no store changed: its value.
    Const,
    /// A changed slot of the holder: its load.
    Slot,
    /// A volatile class or holder, at the first level: the holder's slot,
    /// under run-time compares of the class's `__index` and its shape.
    Live,
    /// A volatile class whose `__index` was nil, at the first level: nil
    /// under a run-time compare of the class's `__index`.
    LiveNil,
    /// Past what may be assumed: the helper.
    Helper,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub(crate) found: Found,
    /// `Const`'s value, or `Slot`'s and `Live`'s holder: its word, its
    /// types and its constant-pool index (`u32::MAX` for no heap object).
    pub(crate) value: u64,
    pub(crate) set: u16,
    pub(crate) index: u32,
    /// `Live`'s: the class whose `__index` is compared, and the holder's
    /// shape, as words.
    pub(crate) class: u64,
    pub(crate) holder_shape: u64,
    pub(crate) loc: SlotLoc,
    /// The dependencies it rests on: `Sites::deps_used`'s range.
    pub(crate) deps: (u32, u32),
}

impl Walk {
    pub(crate) const NONE: Walk = Walk {
        found: Found::None,
        value: 0,
        set: 0,
        index: u32::MAX,
        class: 0,
        holder_shape: 0,
        loc: SlotLoc::from_raw(0),
        deps: (0, 0),
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    /// The shape, as a table's shape word.
    pub(crate) shape: u64,
    pub(crate) form: Form,
    /// Whether the shape has a class: its metamethod bits are read where a
    /// nil lets a metamethod answer.
    pub(crate) classed: bool,
    pub(crate) loc: SlotLoc,
    /// A store's: the kind the slot's values keep to, and the shape its
    /// tables have while it tracks one (0 for none). Both read at compile
    /// time: a kind only widens and a tracked shape only goes away.
    pub(crate) kind: Kind,
    pub(crate) expect: u64,
    /// A transition's new shape.
    pub(crate) to: u64,
    /// `Inherit`'s.
    pub(crate) walk: Walk,
}

/// A constant-key access: `n` cases in the order tested, none for a site
/// with no usable feedback or more shapes than a site takes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FieldSite {
    /// The key's index in the constant pool: a string.
    pub(crate) key: u32,
    pub(crate) n: u8,
    pub(crate) cases: [Case; MAX_SHAPES],
    /// A load's walk from the strings' metatable, where the site saw
    /// strings.
    pub(crate) string: Walk,
    /// A call takes the load's one constant for its callee (`Builder::call`):
    /// a receiver the record does not cover leaves rather than take the
    /// helper, which could answer otherwise.
    pub(crate) pinned: bool,
}

/// A call (`Op::Call`): the header's slot, the bytecode's argument and
/// result counts (0 for up to `top`), and its pc; for a callee the builder
/// guarded as one native, its cell, else zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CallSite {
    pub(crate) a: u8,
    pub(crate) b: u8,
    pub(crate) c: u8,
    pub(crate) pc: u32,
    pub(crate) native_cell: u64,
}

#[derive(Default)]
pub(crate) struct Sites {
    pub(crate) fields: Vec<FieldSite>,
    pub(crate) calls: Vec<CallSite>,
    /// The shapes the emitted code names, which the region keeps alive.
    pub(crate) kept: Vec<u64>,
    /// The builder's dependencies (`build::Dep`), by index: whether emitted
    /// code rests on each, which install registers.
    pub(crate) deps_used: Vec<bool>,
    /// The dependencies of the strings' arithmetic, where the compile
    /// assumes the library's (`arith::STRINGS`).
    pub(crate) string_arith: (u32, u32),
}

impl Sites {
    pub(crate) fn clear(&mut self) {
        self.fields.clear();
        self.calls.clear();
        self.kept.clear();
        self.deps_used.clear();
        self.string_arith = (0, 0);
    }

    /// Note that emitted code rests on the dependencies in `range`.
    pub(crate) fn use_deps(&mut self, (at, n): (u32, u32)) {
        for u in &mut self.deps_used[at as usize..(at + n) as usize] {
            *u = true;
        }
    }

    /// Whether emitted code rests on any dependency: nothing can
    /// invalidate a region that does not.
    pub(crate) fn any_deps(&self) -> bool {
        self.deps_used.iter().any(|&u| u)
    }

    /// The index a generic op names `site` by; none past what `aux` holds.
    pub(crate) fn field(&mut self, site: FieldSite) -> Option<u16> {
        let at = u16::try_from(self.fields.len()).ok()?;
        self.fields.push(site);
        Some(at)
    }

    /// The index a `Call` names `site` by; none past what `aux` holds.
    pub(crate) fn call(&mut self, site: CallSite) -> Option<u16> {
        let at = u16::try_from(self.calls.len()).ok()?;
        self.calls.push(site);
        Some(at)
    }

    pub(crate) fn keep(&mut self, shape: u64) {
        if !self.kept.contains(&shape) {
            self.kept.push(shape);
        }
    }
}
