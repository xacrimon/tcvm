//! The region's control flow as the builder walks it: the bytecode's, with
//! each loop's cheap first test run once in front of the loop, so that what
//! moves to the loop's entry edge runs only where its body does; and with
//! one loop to a header. Only this copy changes: `Cfg::loops`, which the
//! runtime reads, stays the bytecode's.

use super::cfg::{BcBlock, Cfg};
use crate::instruction::{Family, Instruction, Op as Bc};

/// The longest test copied, in bytecodes.
const MAX_TEST: u32 = 4;

pub(super) struct Flow {
    pub(super) blocks: Vec<BcBlock>,
    /// The bytecode block each one stands for.
    pub(super) of: Vec<u32>,
    /// A loop region's blocks.
    pub(super) within: Option<Vec<bool>>,
    pub(super) root: u32,
}

/// Whether running `i` twice costs little and does nothing else: a move, a
/// constant, an upvalue read, a compare or a truth test.
fn cheap(i: Instruction) -> bool {
    use Bc::*;
    matches!(
        i.op(),
        MOVE | GETUPVAL | GETUPVAL_REF | NOT | LOOP | JMP | FORLOOP | FORLOOP_I | FORLOOP_F
    ) || matches!(i.op().info().family, Family::CmpReg | Family::CmpImm)
        || i.op().branch_sense().is_some()
        || matches!(i.op(), LOAD | LOADI | LOADNIL | LFALSESKIP)
}

impl Flow {
    pub(super) fn new(cfg: &Cfg, root: u32, within: Option<Vec<bool>>) -> Self {
        let copy = |b: &BcBlock| BcBlock {
            start: b.start,
            end: b.end,
            succs: b.succs.clone(),
            preds: b.preds.clone(),
        };
        Flow {
            blocks: cfg.blocks.iter().map(copy).collect(),
            of: (0..cfg.blocks.len() as u32).collect(),
            within,
            root,
        }
    }

    /// A new block standing for `b`, with no edges, inside what `b` is.
    fn add(&mut self, b: u32, start: u32, end: u32) -> u32 {
        self.blocks.push(BcBlock {
            start,
            end,
            succs: Vec::new(),
            preds: Vec::new(),
        });
        self.of.push(self.of[b as usize]);
        if let Some(w) = &mut self.within {
            w.push(w[b as usize]);
        }
        self.blocks.len() as u32 - 1
    }

    /// Move the edges from `from` into `to` over to `new`.
    fn redirect(&mut self, from: &[u32], to: u32, new: u32) {
        for &p in from {
            let mut n = 0;
            for s in &mut self.blocks[p as usize].succs {
                if *s == to {
                    *s = new;
                    n += 1;
                }
            }
            (self.blocks[new as usize].preds).extend(std::iter::repeat_n(p, n));
        }
        self.blocks[to as usize].preds.retain(|p| !from.contains(p));
    }

    /// An empty block in front of `h`, which the edges from `from` go
    /// through.
    fn header(&mut self, h: u32, from: &[u32]) -> u32 {
        let start = self.blocks[h as usize].start;
        let e = self.add(h, start, start);
        self.redirect(from, h, e);
        self.blocks[e as usize].succs.push(h);
        self.blocks[h as usize].preds.push(e);
        if self.root == h {
            self.root = e;
        }
        e
    }

    /// The bytecode's loops, one to a header: a numeric or generic `for`
    /// whose body begins with another loop's `LOOP` shares that block with
    /// it, and gets an empty header.
    fn split(&mut self, cfg: &Cfg) -> Vec<Loop> {
        let mut loops: Vec<Loop> = (cfg.loops.iter())
            .map(|l| Loop {
                header: l.header,
                body: l.body.clone(),
            })
            .collect();
        for l in 0..loops.len() {
            let h = loops[l].header;
            let b = &self.blocks[h as usize];
            if cfg.code[b.start as usize].op() != Bc::LOOP {
                continue;
            }
            let fors = |p: u32| {
                let last = cfg.code[self.blocks[p as usize].end as usize - 1].op();
                use Bc::*;
                matches!(last, FORLOOP | FORLOOP_I | FORLOOP_F | TFORLOOP)
            };
            let (inner, outer): (Vec<u32>, Vec<u32>) =
                (b.preds.iter()).partition(|&&p| loops[l].body[p as usize] && !fors(p));
            if inner.is_empty() || !outer.iter().any(|&p| loops[l].body[p as usize]) {
                continue;
            }
            let mut body = vec![false; self.blocks.len()];
            body[h as usize] = true;
            let mut stack = inner;
            while let Some(x) = stack.pop() {
                if !std::mem::replace(&mut body[x as usize], true) {
                    stack.extend(&self.blocks[x as usize].preds);
                }
            }
            let e = self.header(h, &outer);
            extend(&mut loops, h, None);
            loops[l].header = e;
            body.push(false);
            loops.push(Loop { header: h, body });
        }
        // A `for` loop's region is entered at its test, which heads the
        // loop there.
        if self.within.is_some()
            && cfg.code[self.blocks[self.root as usize].start as usize].op() != Bc::LOOP
            && let Some(l) = cfg.loop_of[self.root as usize]
        {
            loops[l].header = self.root;
        }
        loops
    }

    /// Give the edges that enter a loop whose header is a cheap test that
    /// can leave it a copy of that test: the header is its latch then, and
    /// what follows it in the loop its header.
    pub(super) fn invert(&mut self, cfg: &Cfg) {
        let mut loops = self.split(cfg);
        for l in 0..loops.len() {
            let h = loops[l].header;
            if self.within.as_ref().is_some_and(|w| !w[h as usize]) {
                continue;
            }
            let b = &self.blocks[h as usize];
            let (start, end, succs) = (b.start, b.end, b.succs.clone());
            let next = match succs[..] {
                [x, y] if loops[l].body[x as usize] != loops[l].body[y as usize] => {
                    if loops[l].body[x as usize] { x } else { y }
                }
                _ => continue,
            };
            let code = &cfg.code[start as usize..end as usize];
            // A loop of the one block has its test last already.
            if next == h || end - start > MAX_TEST || !code.iter().all(|&i| cheap(i)) {
                continue;
            }
            let outside: Vec<u32> = (self.blocks[h as usize].preds.iter().copied())
                .filter(|&p| !loops[l].body[p as usize])
                .collect();
            let c = self.add(h, start, end);
            extend(&mut loops, h, Some(l));
            self.redirect(&outside, h, c);
            for &s in &succs {
                self.blocks[s as usize].preds.push(c);
            }
            self.blocks[c as usize].succs = succs;
            if self.root == h {
                self.root = c;
            }
            // A loop the body begins with keeps its header.
            if (0..loops.len()).any(|k| k != l && loops[k].header == next) {
                self.header(next, &[c, h]);
                extend(&mut loops, h, None);
            }
        }
    }
}

struct Loop {
    header: u32,
    body: Vec<bool>,
}

/// A block was added beside `b`: in every loop `b` is in but `not`.
fn extend(loops: &mut [Loop], b: u32, not: Option<usize>) {
    for (k, l) in loops.iter_mut().enumerate() {
        l.body.push(Some(k) != not && l.body[b as usize]);
    }
}
