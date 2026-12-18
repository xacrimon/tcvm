//! Site records: what the builder digested of each site's feedback, which
//! a generic op names by index (`aux`) and its rewrite reads in place of
//! the feedback and the heap. One table per compile, lent to the emitter
//! that runs.

use super::types::{Fact, TypeSet};
use crate::env::MetamethodBits;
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

/// What the compile-time `__index` walk found for a key.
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

/// The metamethods a compile may assume a class lacks, in the order of a
/// shape record's dependencies on it.
pub(crate) const ASSUMED: [MetamethodBits; 4] = [
    MetamethodBits::INDEX,
    MetamethodBits::NEWINDEX,
    MetamethodBits::LEN,
    MetamethodBits::EQ,
];

/// The most shapes facts can name.
const MAX_FACTS: usize = 254;

/// What the builder read of a shape.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShapeRec {
    pub(crate) word: u64,
    /// No table ever left it.
    pub(crate) stable: bool,
    /// Its class's word, 0 for none.
    pub(crate) class: u64,
    /// The class's metamethods are read at run time.
    pub(crate) volatile: bool,
    /// The metamethods the class has.
    pub(crate) has: MetamethodBits,
    /// The index of its dependency on staying stable, which those on the
    /// class lacking each of `ASSUMED` follow.
    pub(crate) dep: u32,
}

/// What a slot's kind says of a value loaded from it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotType {
    pub(crate) fact: Fact,
    /// The dependency on the kind staying; `u32::MAX` where it says nothing.
    pub(crate) dep: u32,
}

impl SlotType {
    pub(crate) const ANY: SlotType = SlotType {
        fact: Fact::ANY,
        dep: u32::MAX,
    };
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
    /// The holder's slot's.
    pub(crate) ty: SlotType,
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
        ty: SlotType::ANY,
        deps: (0, 0),
    };
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    /// The shape, as a table's shape word, and its record.
    pub(crate) shape: u64,
    pub(crate) rec: u32,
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
    /// A load's slot's.
    pub(crate) ty: SlotType,
    /// A transition's new shape, and its record.
    pub(crate) to: u64,
    pub(crate) to_rec: u32,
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
    /// The receiver is one table: what a load finds from it on; for a
    /// store, its slot, `cases[0]` the store.
    pub(crate) constant: Walk,
    /// A call takes the load's one constant for its callee (`Builder::call`):
    /// a receiver the record does not cover leaves rather than take the
    /// helper, which could answer otherwise.
    pub(crate) pinned: bool,
    /// What every value a load gives is, where no case may take the helper.
    pub(crate) result: Fact,
    /// Where the helper fails, a function `__index` or `__newindex` may be
    /// called from here (`access::field_helped`): a call can be staged
    /// above the window and no cell is open on a register.
    pub(crate) call: bool,
}

/// A call (`Op::Call`): the header's slot, the bytecode's argument and
/// result counts (0 for up to `top`), its pc, and what the builder knows of
/// the callee.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CallSite {
    pub(crate) a: u8,
    pub(crate) b: u8,
    pub(crate) c: u8,
    pub(crate) pc: u32,
    pub(crate) known: Known,
}

/// A call's callee, constant or guarded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Known {
    None,
    /// A native, by its cell.
    Native(u64),
    Lua(KnownLua),
}

/// A closure of one prototype: its cell, or zero where only the prototype
/// is known.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KnownLua {
    pub(crate) cell: u64,
    /// The prototype, and its index in `Region::protos`.
    pub(crate) proto: u64,
    pub(crate) index: u32,
    pub(crate) params: u8,
    pub(crate) vararg: bool,
}

/// What a slot's value is where a nil there asks the class's `__index`.
fn not_nil(t: SlotType) -> Fact {
    if t.fact.set.intersects(TypeSet::NIL) {
        Fact::ANY
    } else {
        t.fact
    }
}

#[derive(Default)]
pub(crate) struct Sites {
    pub(crate) fields: Vec<FieldSite>,
    pub(crate) calls: Vec<CallSite>,
    pub(crate) shapes: Vec<ShapeRec>,
    /// The pcs whose checks stay in their loops: a moved one fired.
    pub(crate) stay: Vec<u32>,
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
        self.shapes.clear();
        self.stay.clear();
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

    /// The fact that a table is in the shape of record `rec`: none for one
    /// that is not stable, or past what a fact can name.
    pub(crate) fn shape_fact(&self, rec: u32) -> u8 {
        if self.shapes[rec as usize].stable && (rec as usize) < MAX_FACTS {
            rec as u8 + 1
        } else {
            0
        }
    }

    /// Note that emitted code rests on the tables of record `rec`'s shape
    /// staying in it.
    pub(crate) fn use_shape(&mut self, rec: u32) {
        let at = self.shapes[rec as usize].dep;
        self.use_deps((at, 1));
    }

    /// Whether tables of record `rec`'s shape have no metamethod `bit`, on a
    /// dependency where a class says so.
    pub(crate) fn lacks(&mut self, rec: u32, bit: MetamethodBits) -> bool {
        let s = self.shapes[rec as usize];
        if s.class == 0 {
            return true;
        }
        if s.volatile || s.has.intersects(bit) {
            return false;
        }
        let k = (ASSUMED.iter().position(|&b| b == bit))
            .unwrap_or_else(|| crate::jit::bug!("{bit:?} is not assumed"));
        self.use_deps((s.dep + 1 + k as u32, 1));
        true
    }

    /// What a load the walk answered gives.
    fn walked(&self, w: &Walk) -> Fact {
        match w.found {
            Found::Nil => Fact::of(TypeSet::NIL),
            Found::Const => Fact::of(TypeSet::from_bits_retain(w.set)),
            Found::Slot => not_nil(w.ty),
            Found::None | Found::Live | Found::LiveNil | Found::Helper => Fact::ANY,
        }
    }

    /// What a load by `site` gives on every path but its exits: `ANY` where
    /// one may take the helper.
    pub(crate) fn result(&self, site: &FieldSite) -> Fact {
        if site.constant.found != Found::None {
            return self.walked(&site.constant);
        }
        let nil = Fact::of(TypeSet::NIL);
        let of = |w: &Walk| self.walked(w);
        let cases = site.cases[..site.n as usize].iter().map(|c| match c.form {
            Form::Own => {
                let s = self.shapes[c.rec as usize];
                let plain = s.class == 0 || !s.volatile && !s.has.contains(MetamethodBits::INDEX);
                if plain { c.ty.fact } else { not_nil(c.ty) }
            }
            Form::Absent if !c.classed => nil,
            Form::Inherit => of(&c.walk),
            Form::Absent | Form::Helper | Form::Transition => Fact::ANY,
        });
        let string = (site.string.found != Found::None).then(|| of(&site.string));
        (cases.chain(string))
            .reduce(Fact::join)
            .unwrap_or(Fact::ANY)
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

    /// Keep `shape` alive as long as the code that names it.
    pub(crate) fn keep(&mut self, shape: u64) {
        if !self.kept.contains(&shape) {
            self.kept.push(shape);
        }
    }
}
