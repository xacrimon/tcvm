//! What every target's selection and encoder share: a region's machine code
//! before allocation with its exits (`Selected`), and its code after
//! (`Emitted`).

use crate::jit::backend::order::Layout;
use crate::jit::backend::ra::{InstOrEdit, Output};
use crate::jit::backend::reg::Block;
use crate::jit::backend::target::asm::Asm;
use crate::jit::backend::vcode::{Flow, VCode};
use crate::jit::ir::ops::{ExitKind, ExitTag};
use crate::jit::region::{SRep, SnapEntry};

/// Where an exit finds an entry's value.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Src {
    /// The exiting instruction's `k`-th operand past its own.
    Operand(u16),
    /// A boxed constant.
    Const(u64),
}

/// An exit of the code: the frame it rebuilds, from its frame state.
pub(crate) struct Exit {
    pub(crate) pc: u32,
    pub(crate) kind: ExitKind,
    pub(crate) tag: ExitTag,
    /// Its entries, `Selected::entries[at..at + len]`, the last `blame` of
    /// them its site's operands.
    pub(crate) at: u32,
    pub(crate) len: u32,
    pub(crate) blame: u32,
    /// A moved check's site.
    pub(crate) site: Option<u32>,
    /// The instruction that leaves, and how many operands are its own.
    pub(crate) inst: u32,
    pub(crate) own: u32,
}

pub(crate) struct Selected {
    pub(crate) vcode: VCode,
    pub(crate) exits: Vec<Exit>,
    pub(crate) entries: Vec<(u8, SRep, Src)>,
    pub(crate) layout: Layout,
    pub(crate) calls: Vec<Call>,
    /// Per `CallDirect`, its callee (`KnownLua::index`).
    pub(crate) direct: Vec<u32>,
    /// The calls' homes, by runs (`Call`).
    pub(crate) homes: Vec<u8>,
    /// Per register, what its value is in a site map, for a region with
    /// calls.
    pub(crate) site_reps: Vec<SiteRep>,
    /// The compile rests on a dependency: its lazy exits are selected, and
    /// its entries patchable. Set before selection.
    pub(crate) lazy: bool,
    /// The slots past its base a frame of the region writes, where that is
    /// more than its function's window (calls staged above it), else 0:
    /// every entry checks them.
    pub(crate) window: u32,
}

/// What a value live across a call is in its site map.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SiteRep {
    /// Its representation, with the tag that boxes an `SRep::Obj`.
    Rep(SRep, u8),
    /// No value of the code's: a temporary of one operation.
    None,
    /// A raw pointer of more than one heap kind.
    Mixed,
    /// An address inside an object, which nothing would keep.
    Derived,
}

/// A Lua call of the code (`CallEntry`, `CallDirect`, `CallLevel`): what its site record
/// is made of beside what the allocator finds live across it.
pub(crate) struct Call {
    pub(crate) inst: u32,
    /// The header's slot and the call's pc.
    pub(crate) hdr: u8,
    pub(crate) pc: u32,
    pub(crate) level: bool,
    /// Its homes, `Selected::homes[homes.0..homes.1]`.
    pub(crate) homes: (u32, u32),
}

impl Default for Selected {
    fn default() -> Self {
        Selected {
            vcode: VCode::new(&crate::jit::backend::target::inst::ROWS),
            exits: Vec::new(),
            entries: Vec::new(),
            layout: Layout::default(),
            calls: Vec::new(),
            direct: Vec::new(),
            homes: Vec::new(),
            site_reps: Vec::new(),
            lazy: false,
            window: 0,
        }
    }
}

/// An exit after allocation.
pub(crate) struct ExitOut {
    pub(crate) pc: u32,
    pub(crate) kind: ExitKind,
    pub(crate) tag: ExitTag,
    /// A moved check's site, and its operands (`ExitInfo`).
    pub(crate) site: Option<u32>,
    pub(crate) blame: Vec<SnapEntry>,
    pub(crate) entries: Vec<SnapEntry>,
    pub(crate) consts: Vec<u64>,
}

/// The machine code of a region, before its address is known. Places are
/// byte offsets into it.
pub(crate) struct Emitted {
    pub(crate) asm: Asm,
    /// Where the interpreter enters (`JIT_ENTRY`/`JIT_LOOP`).
    pub(crate) entry: u32,
    /// Where the cold blocks start, for the asm dump: past the hot blocks
    /// (`Layout::hot`).
    #[cfg(feature = "tcvm-dev")]
    pub(crate) cold: u32,
    pub(crate) num_spills: u32,
    /// Bytes of the native frame.
    pub(crate) frame_size: u32,
    /// The 8-byte word holding the region pointer.
    pub(crate) region_word: u32,
    pub(crate) exits: Vec<ExitOut>,
    /// A function region's fast entry (`Region::fast_entry`).
    pub(crate) fast_entry: Option<u32>,
    /// Its register entry (`Region::reg_entry`).
    pub(crate) reg_entry: Option<u32>,
    pub(crate) direct: Vec<DirectOut>,
    pub(crate) sites: Vec<SiteOut>,
    /// What `Region::invalidate` patches: (patch point, target), code
    /// offsets; the entries' first.
    pub(crate) lazy: Vec<(u32, u32)>,
}

/// A direct call's `bl`, and its stub, which it calls while the callee
/// (`KnownLua::index`) has no register entry: code offsets.
pub(crate) struct DirectOut {
    pub(crate) at: u32,
    pub(crate) stub: u32,
    pub(crate) callee: u32,
}

/// A call's site after allocation: its return address's offset, and its
/// site map's entries.
pub(crate) struct SiteOut {
    pub(crate) key: u32,
    pub(crate) hdr: u8,
    pub(crate) pc: u32,
    pub(crate) level: bool,
    pub(crate) entries: Vec<SnapEntry>,
}

/// Loop rotation (V8's `ComputeAssemblyOrder`, with any exiting block as the
/// cut): a hot loop whose last block jumps back to its first is laid out
/// from the block after one that branches out to the block following the
/// loop, so that branch becomes the back edge and the jump a fall-through
/// into the header; entering then takes a jump to the header. `loops` and
/// `hot` are the layout's, `laid` its emit order less the blocks left out.
/// Returns the rotated loops' new first blocks.
pub(crate) fn rotate_loops<L: Copy + PartialEq>(
    v: &VCode,
    loops: &[(u32, u32)],
    labels: &[L],
    dest: &[L],
    laid: &mut [u32],
    hot: usize,
) -> Vec<u32> {
    let mut tops = Vec::new();
    let term = |b: u32| v.row(v.blocks[b as usize].end as usize - 1).flow;
    for &(first, last) in loops {
        let inside = |b: u32| (first..=last).contains(&b);
        let Some(s) = laid[..hot].iter().position(|&b| inside(b)) else {
            continue;
        };
        let e = s + laid[s..hot].iter().take_while(|&&b| inside(b)).count();
        if e == laid.len() || laid[e..hot].iter().any(|&b| inside(b)) {
            continue;
        }
        let latch = laid[e - 1];
        if term(latch) != Flow::Jump
            || dest[v.succs(latch as usize)[0].index()] != labels[laid[s] as usize]
        {
            continue;
        }
        let after = labels[laid[e] as usize];
        // The cut nearest the latch.
        let cut = (s..e - 1).rev().find(|&k| {
            let b = laid[k];
            if term(b) != Flow::Branch {
                return false;
            }
            let ss = v.succs(b as usize);
            let (t, f) = (dest[ss[0].index()], dest[ss[1].index()]);
            let next = labels[laid[k + 1] as usize];
            (t, f) == (after, next) || (t, f) == (next, after)
        });
        if let Some(k) = cut {
            laid[s..e].rotate_left(k + 1 - s);
            tops.push(laid[s]);
        }
    }
    tops
}

/// Where branches to each block go, and whether it is left out: a block
/// whose only code is a deopt is its exit (`exit_of`), and one that is only
/// a jump is where the jump goes.
pub(crate) fn thread_jumps<L: Copy>(
    v: &VCode,
    out: &Output,
    labels: &[L],
    exit_of: impl Fn(u32) -> L,
) -> (Vec<L>, Vec<bool>) {
    let mut dest = labels.to_vec();
    let mut skip = vec![false; labels.len()];
    let mut jumps = vec![usize::MAX; labels.len()];
    for b in 1..labels.len() {
        if v.blocks[b].resume {
            continue;
        }
        // Its instructions that emit code: a move is one, a value left for
        // the allocator to make where used is not.
        let mut code = out
            .block_insts_and_edits(v, Block::new(b))
            .filter(|ie| match ie {
                InstOrEdit::Edit(_) => true,
                &InstOrEdit::Inst(i) => {
                    !(v.row(i.index()).remat && out.inst_allocs(v, i)[0].is_none())
                }
            });
        let (Some(InstOrEdit::Inst(i)), None) = (code.next(), code.next()) else {
            continue;
        };
        match v.row(i.index()).flow {
            Flow::Exit => {
                dest[b] = exit_of(v.exit_of(i.index()));
                skip[b] = true;
            }
            Flow::Jump => jumps[b] = v.succs(b)[0].index(),
            _ => {}
        }
    }
    for b in 1..labels.len() {
        // The end of a chain of jumps; one that comes around is left alone.
        let (mut to, mut steps) = (b, 0);
        while jumps[to] != usize::MAX && steps <= labels.len() {
            (to, steps) = (jumps[to], steps + 1);
        }
        if to != b && steps <= labels.len() {
            dest[b] = dest[to];
            skip[b] = true;
        }
    }
    (dest, skip)
}
