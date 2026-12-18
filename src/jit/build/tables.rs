//! Table, upvalue and global access. A constant-key site is a generic
//! op naming the record made here of the shapes its feedback saw; an
//! indexed one a generic op the key's kind decides. Upvalues are loads.

use super::Builder;
use super::Dep;
use crate::env::MtCache;
use crate::env::function::InlineCache;
use crate::env::shape::mirrored;
use crate::env::shape::{Field as Slot, Kind};
use crate::env::table::SlotLoc;
use crate::env::value::Value;
use crate::env::{LuaString, MetamethodBits, Shape, Table};
use crate::instruction::{Instruction, Op as Bc};
use crate::jit::compile::Bail;
use crate::jit::deps;
use crate::jit::feedback as fb;
use crate::jit::feedback::MAX_SHAPES;
use crate::jit::ir::access::ARRAY;
use crate::jit::ir::fields::Field;
use crate::jit::ir::ops::{Cc, ExitTag, Helper, Op};
use crate::jit::ir::sites::{ASSUMED, Case, FieldSite, Form, Found, ShapeRec, SlotType, Walk};
use crate::jit::ir::types::{Fact, Rep, TypeSet};
use crate::jit::ir::{BlockFlags, Val, Want};

/// The most `__index` levels a compile walks: a deeper chain, or a cycle,
/// takes the helper.
const MAX_WALK: usize = 8;

/// Where an `__index` walk starts: from tables of a class that lack the
/// key, or at a table itself.
#[derive(Clone, Copy)]
enum Start<'gc> {
    Class(Option<MtCache<'gc>>),
    Table(Table<'gc>),
}

impl<'gc> Builder<'_, 'gc> {
    fn load(&mut self, f: Field, base: Val, k: u32) -> Val {
        self.e.load(f, base, k)
    }

    /// The running closure.
    pub(super) fn closure(&mut self) -> Val {
        let base = self.e.emit(Op::Base, Rep::Ptr, 0, 0, 0, 0);
        let f = self.load(Field::FrameFn, base, 0);
        self.e.unboxed(f, TypeSet::FUN)
    }

    /// The value of the shared upvalue `k`, and where it is.
    fn cell(&mut self, k: u8) -> (Val, Val) {
        let c = self.closure();
        let cell = self.load(Field::UpvalCell, c, k as u32);
        let at = self.load(Field::CellAt, cell, 0);
        (cell, at)
    }

    /// By-value upvalue `k`: the value every closure of the prototype has, on
    /// their agreeing while each new one is compared; past that a function or
    /// a table is compared with this closure's; known to vary, it is loaded.
    fn upval(&mut self, k: u8) -> Val {
        let feedback = &self.proto.feedback;
        let load = |b: &mut Self| {
            let c = b.closure();
            b.load(Field::Upval, c, k as u32)
        };
        if feedback.upvalue_varies(k as usize) {
            return load(self);
        }
        // SAFETY: the instruction reads a by-value upvalue.
        let v = unsafe { self.closure.upvalues()[k as usize].value };
        if feedback.compared_all() {
            self.depend(Dep::Upval(self.proto, k));
            let at = self.deps.len() as u32 - 1;
            self.e.sites.use_deps((at, 1));
            return self.konst(v);
        }
        let x = load(self);
        if v.get_function().is_none() && v.get_table().is_none() {
            return x;
        }
        let (state, c) = (self.state(), self.konst(v));
        self.e.note(x, Want::Const(c), state);
        let same = self.e.cmp(Op::Cmp, Cc::Eq, x, c);
        let tag = ExitTag::Const as u16;
        (self.e).emit(Op::Guard, Rep::None, tag, same.0, state.0, u32::MAX);
        c
    }

    /// The table `v` is a constant of.
    fn constant_table(&self, v: Val) -> Option<Table<'gc>> {
        let i = self.e.g.inst(v);
        let word = (i.op == Op::KObj).then(|| self.pool.words[i.a as usize])?;
        // SAFETY: a constant's word, which the pool keeps.
        unsafe { Value::from_raw(word) }.get_table()
    }

    /// Whether `key` of `t`, read at `pc`, makes `t` a namespace: it holds a
    /// function of which there is one, or a table the next instruction reads
    /// such a key of. An object's methods are its class's, or closures made
    /// for it.
    fn namespace(&self, t: Table<'gc>, key: LuaString<'gc>, pc: u32) -> bool {
        let s = t.shape();
        if s.is_dict() || s.mt_cache().is_some() {
            return false;
        }
        let Some(k) = s.find_slot(key) else {
            return false;
        };
        let v = t.inner().borrow().named_get(k);
        if let Some(f) = v.get_function() {
            return f.as_lua().is_none_or(|f| f.proto.closures.get() == 1);
        }
        let (Some(t), Some(&next)) = (v.get_table(), self.cfg.code.get(pc as usize + 1)) else {
            return false;
        };
        if !matches!(next.op().unquickened(), Bc::GETFIELD | Bc::SELF) {
            return false;
        }
        let (dst, _, _, _) = self.cfg.code[pc as usize].abde();
        let (_, b, _, e) = next.abde();
        b == dst
            && (self.proto.constants[e as usize].get_string())
                .is_some_and(|key| self.namespace(t, key, pc + 1))
    }

    /// What a load of `key` from table `t` itself finds, where `t` is
    /// watched or may be at install.
    fn constant_load(&mut self, t: Table<'gc>, key: LuaString<'gc>) -> Walk {
        let s = t.shape();
        if s.is_watched() && !s.is_volatile_holder() {
            let w = self.walk(Start::Table(t), key, false);
            return if w.found == Found::Helper {
                Walk::NONE
            } else {
                w
            };
        }
        if s.is_watched() || !self.namespace(t, key, self.pc) {
            return Walk::NONE;
        }
        let k = s.find_slot(key).expect("a namespace holds the key");
        let at = self.deps.len() as u32;
        self.depend(Dep::Table(t, deps::slot_group(k)));
        let mut w = Walk {
            found: Found::Const,
            deps: (at, 1),
            ..Walk::NONE
        };
        self.found(&mut w, t.inner().borrow().named_get(k));
        w
    }

    /// Where a store of `key` to table `t` itself goes, where `t` is watched
    /// and the slot was changed before, so nothing assumes its value.
    fn constant_store(&mut self, t: Table<'gc>, key: LuaString<'gc>) -> Walk {
        let s = t.shape();
        let slot = s.find_slot(key).filter(|&k| {
            let told = s.as_mt().is_some() && mirrored(key);
            s.is_watched() && !s.is_volatile_holder() && s.slot_mutable(k) && !told
        });
        let Some(k) = slot else {
            return Walk::NONE;
        };
        let at = self.deps.len() as u32;
        // Its place, which every move but a new key's ends.
        self.depend(Dep::Shape(s, deps::slot_group(k)));
        Walk {
            found: Found::Slot,
            deps: (at, 1),
            ..Walk::NONE
        }
    }

    /// `v` as what the walk found.
    fn found(&mut self, w: &mut Walk, v: Value<'gc>) {
        w.value = v.to_raw();
        w.set = TypeSet::of(v).bits();
        if TypeSet::HEAP.contains(TypeSet::of(v)) {
            w.index = self.pool.intern(v.to_raw());
        }
    }

    /// The receiver of a constant-key site: a register, a by-value upvalue,
    /// or a shared cell's value.
    fn receiver(&mut self, i: Instruction) -> Val {
        match i.op().unquickened() {
            Bc::GETTABUP | Bc::SETTABUP => self.upval(i.b()),
            Bc::GETTABUP_REF | Bc::SETTABUP_REF => {
                let (_, at) = self.cell(i.b());
                self.load(Field::CellValue, at, 0)
            }
            _ => self.reg(i.b()),
        }
    }

    pub(super) fn getupval(&mut self, i: Instruction) {
        let v = match i.op() {
            Bc::GETUPVAL => self.upval(i.b()),
            _ => {
                let (_, at) = self.cell(i.b());
                self.load(Field::CellValue, at, 0)
            }
        };
        self.set(i.a(), v);
    }

    pub(super) fn setupval(&mut self, i: Instruction) {
        let v = self.reg(i.a());
        let (cell, at) = self.cell(i.b());
        self.e
            .emit(Op::Store, Rep::None, Field::CellValue as u16, at.0, v.0, 0);
        if self.e.fact(v).set.intersects(TypeSet::HEAP) {
            self.e.call(Helper::UpvalBarrier, 0, &[cell]);
        }
    }

    /// `SETLIST`: the items, in their slots, into the table in `R[a]`;
    /// `n` 0 for those up to `top`, the last of them there already.
    pub(super) fn setlist(&mut self, i: Instruction) {
        let (a, n) = (i.a(), i.b());
        let end = match n {
            0 => match self.open_top.take() {
                Some(t) => t,
                None => return self.deopt(ExitTag::Unsupported),
            },
            _ => a + n + 1,
        };
        for r in a..end {
            let v = self.reg(r);
            self.e.emit(Op::SlotStore, Rep::None, r as u16, v.0, 0, 0);
        }
        let imm = a as u32 | (n as u32) << 8 | (i.d() as u32) << 16;
        self.e.call(Helper::SetList, imm, &[]);
    }

    /// Whether the site at `pc` speculates the array part: it never left
    /// the interpreter's fast path, which is a small-integer key inside it.
    fn array_site(&self, pc: u32) -> u16 {
        let seen = self.proto.feedback.bits(pc as usize);
        if seen & fb::KINDS == 0 { ARRAY } else { 0 }
    }

    /// `R[a] = R[b][R[c]]`.
    pub(super) fn gettable(&mut self, pc: u32, i: Instruction) {
        let (recv, key) = (self.reg(i.b()), self.reg(i.c()));
        let (aux, s) = (self.array_site(pc), self.state());
        let v = self.e.emit(Op::GetIndex, Rep::Val, aux, recv.0, key.0, s.0);
        self.set(i.a(), v);
    }

    /// `R[b][R[c]] = R[a]`.
    pub(super) fn settable(&mut self, pc: u32, i: Instruction) {
        let (recv, key, v) = (self.reg(i.b()), self.reg(i.c()), self.reg(i.a()));
        let (aux, s) = (self.array_site(pc), self.state());
        self.e.set_index(recv, key, v, aux, s);
    }

    /// `R[a] = {}` from the site's template, then the collector's check:
    /// past its threshold the code leaves after the instruction, for the
    /// interpreter to collect.
    pub(super) fn newtable(&mut self, pc: u32, i: Instruction) {
        let template = &self.proto.templates[i.d() as usize] as *const _ as u64;
        let template = self.e.k64(Rep::I64, template);
        let t = self.e.op1(Op::NewTable, Rep::Val, template);
        self.set(i.a(), t);
        let after = self.state_at(pc + 1);
        let tag = ExitTag::Gc as u16;
        self.e.emit(Op::GcCheck, Rep::None, tag, after.0, 0, 0);
    }

    /// The record of the constant-key site being emitted, of key `K[e]` and
    /// cache word `ic`: a case per shape its cache entry and its shape list
    /// name, each found by looking the key up in the shape. None where the
    /// compile has more sites than an op can name.
    fn field_site(&mut self, recv: Val, ic: u16, e: u16, get: bool) -> Option<u16> {
        let kv = self.proto.constants[e as usize];
        let Some(key) = kv.get_string() else {
            crate::jit::bug!("a field site's key is no string");
        };
        let one = self.constant_table(recv);
        let constant = match one {
            Some(t) if get => self.constant_load(t, key),
            Some(t) => self.constant_store(t, key),
            None => Walk::NONE,
        };
        let feedback = &self.proto.feedback;
        let cached = match feedback.cache(ic as usize).get() {
            InlineCache::Own { shape, .. } | InlineCache::Absent { shape } => Some(shape),
            InlineCache::Transition { from, .. } => Some(from),
            InlineCache::ProtoLoad { recv, .. } => Some(recv),
            InlineCache::Empty => None,
        };
        let mut shapes: Vec<Shape<'gc>> = Vec::new();
        for s in cached.into_iter().chain(feedback.shapes(self.pc as usize)) {
            if !s.is_deprecated() && !shapes.iter().any(|&x| Shape::ptr_eq(x, s)) {
                shapes.push(s);
            }
        }
        // A constant table in a stable shape is in it, whatever the site saw.
        if let Some(t) = one {
            let s = t.shape();
            if constant.found != Found::None {
                shapes.clear();
                if !get {
                    shapes.push(s);
                }
            } else if s.is_stable() && !s.is_dict() && !s.grows() {
                shapes = vec![s];
                let rec = self.shape_rec(s);
                let shape = self.e.sites.shape_fact(rec);
                self.e.know_shape(recv, shape);
            }
        }
        let none = Case {
            shape: 0,
            rec: 0,
            form: Form::Helper,
            classed: false,
            loc: SlotLoc::from_raw(0),
            kind: Kind::ANY,
            expect: 0,
            ty: SlotType::ANY,
            to: 0,
            to_rec: 0,
            walk: Walk::NONE,
        };
        let mut site = FieldSite {
            key: self.pool.intern(kv.to_raw()),
            n: 0,
            cases: [none; MAX_SHAPES],
            string: Walk::NONE,
            constant,
            pinned: false,
            result: Fact::ANY,
            call: self.can_stage() && self.cfg.open_in[self.pc as usize].iter().next().is_none(),
        };
        // More shapes than a site takes: megamorphic, the helper's.
        if shapes.len() <= MAX_SHAPES {
            for (k, &s) in shapes.iter().enumerate() {
                site.cases[k] = self.case(s, key, get, none);
            }
            site.n = shapes.len() as u8;
        }
        if get && one.is_none() && self.proto.feedback.bits(self.pc as usize) & fb::STR != 0 {
            site.string = self.string_walk(key);
        }
        if get {
            site.result = self.e.sites.result(&site);
        }
        let at = self.e.sites.field(site);
        if at.is_none() {
            self.e.bail(Bail::TooLarge);
        }
        at
    }

    /// What an access of `key` does for tables of shape `s`.
    fn case(&mut self, s: Shape<'gc>, key: LuaString<'gc>, get: bool, none: Case) -> Case {
        let mut c = Case {
            rec: self.shape_rec(s),
            shape: s.as_word(),
            classed: s.mt_cache().is_some(),
            ..none
        };
        if s.is_dict() {
            return c;
        }
        let slot = s.find_slot(key);
        if get {
            match slot {
                Some(k) => {
                    (c.form, c.loc) = (Form::Own, SlotLoc::new(s, k));
                    c.ty = self.slot_type(s.field(k));
                }
                None => c.form = Form::Absent,
            }
            if slot.is_none() && c.classed {
                let w = self.walk(Start::Class(s.mt_cache()), key, false);
                if w.found != Found::Helper {
                    (c.form, c.walk) = (Form::Inherit, w);
                }
            }
            return c;
        }
        // A metatable's keys tell its class and a watched holder's its
        // dependents: the helper's store does.
        // A slot of a holder changed before is assumed by nobody.
        let told = match slot {
            Some(k) => s.as_mt().is_some() && mirrored(key) || s.is_watched() && !s.slot_mutable(k),
            None => s.as_mt().is_some() || s.is_watched(),
        };
        if told {
            return c;
        }
        match slot {
            Some(k) => {
                let f = s.field(k);
                if f.kind() != Kind::NONE {
                    (c.form, c.loc) = (Form::Own, SlotLoc::new(s, k));
                    (c.kind, c.expect) = (f.store_kind(), f.shape().map_or(0, Shape::as_word));
                }
            }
            // A move repeats one a slow path made from the shape, which
            // marked it as left; looked up, never made.
            None if !s.is_stable() => {
                let Some(to) = s.prop_child(self.mc, key) else {
                    return c;
                };
                let k = s.slot_count();
                let (loc, f) = (SlotLoc::new(to, k), to.field(k));
                if !to.is_dict() && !loc.spilled() && f.kind() != Kind::NONE {
                    (c.form, c.loc, c.to) = (Form::Transition, loc, to.as_word());
                    (c.kind, c.expect) = (f.store_kind(), f.shape().map_or(0, Shape::as_word));
                    c.to_rec = self.shape_rec(to);
                }
            }
            None => {}
        }
        c
    }

    /// The record of shape `s`, with its dependencies: those on a class are
    /// on what it lacks.
    fn shape_rec(&mut self, s: Shape<'gc>) -> u32 {
        let word = s.as_word();
        if let Some(k) = self.e.sites.shapes.iter().position(|r| r.word == word) {
            return k as u32;
        }
        self.shapes.push(s);
        let dep = self.deps.len() as u32;
        self.depend(Dep::Shape(s, deps::SHAPE_GROUP));
        let class = s.mt_cache();
        if let Some(c) = class {
            for bit in ASSUMED {
                self.depend(Dep::Class(c, bit));
            }
        }
        self.e.sites.shapes.push(ShapeRec {
            word,
            // A watched table that gained keys under code moves on again.
            stable: s.is_stable() && !s.is_dict() && !s.grows(),
            class: class.map_or(0, MtCache::as_word),
            volatile: class.is_some_and(|c| c.is_stale() || c.is_volatile()),
            has: class.map_or(MetamethodBits::empty(), |c| c.get()),
            dep,
        });
        self.e.sites.shapes.len() as u32 - 1
    }

    /// What slot `f` says of its values: its kind's types, and the shape of
    /// its tables while that is stable. A weak table's slot the collector
    /// clears widens its kind; collections run in exits and calls only, so
    /// the code meets the nil past a `LazyExit`.
    fn slot_type(&mut self, f: Slot<'gc>) -> SlotType {
        let kind = f.kind();
        // `NONE`: only a constructor's own table before its stores holds it.
        if kind == Kind::ANY || kind == Kind::NONE {
            return SlotType::ANY;
        }
        let shape = match f.shape().filter(|s| s.is_stable()) {
            Some(s) => {
                let rec = self.shape_rec(s);
                self.e.sites.shape_fact(rec)
            }
            None => 0,
        };
        self.depend(Dep::Field(f));
        SlotType {
            fact: Fact {
                shape,
                ..Fact::of(TypeSet::of_classes(kind.classes()))
            },
            dep: self.deps.len() as u32 - 1,
        }
    }

    /// Assume `d`, for the record being made: its index in `Sites::deps_used`.
    pub(super) fn depend(&mut self, d: Dep<'gc>) {
        self.deps.push(d);
        self.e.sites.deps_used.push(false);
    }

    /// The `__index` walk for `key` from tables of class `class` that lack
    /// it, up to `MAX_WALK` levels: what the region may take for the value,
    /// and the dependencies that rest on. `string`: from the strings'
    /// metatable, which has no run-time form here.
    fn walk(&mut self, from: Start<'gc>, key: LuaString<'gc>, string: bool) -> Walk {
        let at = self.deps.len();
        let mut w = Walk::NONE;
        w.found = self.walk_levels(from, key, &mut w);
        if string && matches!(w.found, Found::Live | Found::LiveNil) {
            w.found = Found::Helper;
        }
        // The helper reads what it finds; the run-time forms compare it.
        if matches!(w.found, Found::Helper | Found::Live | Found::LiveNil) {
            self.deps.truncate(at);
            self.e.sites.deps_used.truncate(at);
        }
        w.deps = (at as u32, (self.deps.len() - at) as u32);
        if let (Found::Slot | Found::Live, Some(f)) = (w.found, self.holder_slot.take()) {
            w.ty = self.slot_type(f);
        }
        w
    }

    fn walk_levels(&mut self, from: Start<'gc>, key: LuaString<'gc>, w: &mut Walk) -> Found {
        let (mut class, mut first) = match from {
            Start::Class(None) => return Found::Nil,
            Start::Class(c) => (c, None),
            Start::Table(t) => (None, Some(t)),
        };
        for depth in 0..MAX_WALK {
            let (h, volatile) = match (first.take(), class) {
                (Some(t), _) => (t, false),
                (None, None) => return Found::Nil,
                (None, Some(c)) => {
                    if c.is_stale() || (c.is_volatile() && depth > 0) {
                        return Found::Helper;
                    }
                    let volatile = c.is_volatile();
                    if !volatile {
                        self.depend(Dep::Class(c, MetamethodBits::INDEX));
                    }
                    let index = c.mm(MetamethodBits::INDEX);
                    if index.is_nil() {
                        if volatile {
                            w.class = c.as_word();
                            return Found::LiveNil;
                        }
                        return Found::Nil;
                    }
                    // A function `__index` takes the helper, whose failure
                    // leaves with `Mm` until metamethod calls compile.
                    let Some(h) = index.get_table() else {
                        return Found::Helper;
                    };
                    (h, volatile)
                }
            };
            let hs = h.shape();
            if hs.is_dict() {
                return Found::Helper;
            }
            let slot = hs.find_slot(key);
            if volatile || !hs.is_watched() || hs.is_volatile_holder() {
                return match (slot, class) {
                    (Some(k), Some(c)) if depth == 0 => {
                        self.holder(w, h);
                        (w.class, w.holder_shape) = (c.as_word(), hs.as_word());
                        w.loc = SlotLoc::new(hs, k);
                        self.holder_slot = Some(hs.field(k));
                        self.shapes.push(hs);
                        Found::Live
                    }
                    _ => Found::Helper,
                };
            }
            // Every move of the holder but a new key's ends all its groups:
            // a slot's covers its place and the holder's class too.
            match slot {
                Some(k) => {
                    self.depend(Dep::Shape(hs, deps::slot_group(k)));
                    if hs.slot_mutable(k) {
                        self.holder(w, h);
                        w.loc = SlotLoc::new(hs, k);
                        self.holder_slot = Some(hs.field(k));
                        return Found::Slot;
                    }
                    let v = h.inner().borrow().named_get(k);
                    // A nil walks on, as the interpreter's lookup does.
                    if !v.is_nil() {
                        self.found(w, v);
                        return Found::Const;
                    }
                }
                None if hs.grows() => return Found::Helper,
                None => self.depend(Dep::Shape(hs, deps::SHAPE_GROUP)),
            }
            class = hs.mt_cache();
        }
        Found::Helper
    }

    /// The holder `h` as the walk's value: a constant the pool keeps.
    fn holder(&mut self, w: &mut Walk, h: crate::env::Table<'gc>) {
        let v = Value::table(h);
        (w.value, w.set) = (v.to_raw(), TypeSet::TAB.bits());
        w.index = self.pool.intern(v.to_raw());
    }

    /// The walk for `key` from the strings' metatable, on its staying.
    fn string_walk(&mut self, key: LuaString<'gc>) -> Walk {
        let cell = self
            .ctx
            .type_metatable_cell(crate::env::value::ValueKind::String);
        let at = self.deps.len();
        self.depend(Dep::TypeMt(cell));
        let class = cell.get().and_then(|mt| mt.inner().borrow().mt_cache());
        let mut w = match class {
            Some(c) => self.walk(Start::Class(Some(c)), key, true),
            None => Walk {
                found: Found::Helper,
                ..Walk::NONE
            },
        };
        if w.found == Found::Helper {
            self.deps.truncate(at);
            self.e.sites.deps_used.truncate(at);
            return w;
        }
        // The walk's own, with the metatable's before them.
        w.deps = (at as u32, w.deps.0 + w.deps.1 - at as u32);
        w
    }

    /// `SELF`: `R[a+4] = R[b]`, then `R[a] = R[b][K[e]]` on the same record.
    pub(super) fn self_(&mut self, i: Instruction) {
        let recv = self.reg(i.b());
        self.set(i.a() + 4, recv);
        self.getfield(i);
    }

    /// `R[a] = recv[K[e]]`.
    pub(super) fn getfield(&mut self, i: Instruction) {
        let (dst, _, ic, e) = i.abde();
        let recv = self.receiver(i);
        let Some(site) = self.field_site(recv, ic, e, true) else {
            return;
        };
        let s = self.state();
        // Lowered here where the receiver's fact is final, else by copy 1.
        let v = (self.e).lower(Op::GetField, Rep::Val, site, recv.0, s.0, 0);
        self.set(dst, v);
        // A function `__index` may have run.
        self.lazy_after = self.e.sites.fields[site as usize].call;
    }

    /// `recv[K[e]] = R[a]`.
    pub(super) fn setfield(&mut self, i: Instruction) {
        let (src, _, ic, e) = i.abde();
        let recv = self.receiver(i);
        let v = self.reg(src);
        let Some(site) = self.field_site(recv, ic, e, false) else {
            return;
        };
        let s = self.state();
        (self.e).lower(Op::SetField, Rep::None, site, recv.0, v.0, s.0);
    }
}
