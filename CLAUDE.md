# CLAUDE.md

TCVM is a Lua 5.5 implementation in Rust: parser, compiler, direct-threaded interpreter, tracing GC, and a method JIT for aarch64 and x86-64 (System V, x86-64-v3). The goal is the best Lua implementation possible, not a luac clone: match observable semantics, not luac's bytecode or register layout.

## Verification
- Never claim Lua or luac behavior without running it; show the command and output. Reference `lua`/`luac` 5.5.1 and `luajit` are on PATH; the manual is `lua_manual.of` (300 KB: grep it for the section, never read it whole).
- Differential runs: `lua x.lua` vs `target/release/tcvm-cli -f x.lua`, `luac -l -p x.lua` vs `tcvm-cli -l -f x.lua`. `tools/difflua.sh` does the same with every JIT region compiled at its first count.
- macOS has no `timeout`: cap runs with `perl -e 'alarm 20; exec @ARGV' …`, and confirm a check produced output before reading silence as success.
- Tests never shell out to `lua`. Derive expected output locally, then hardcode it in assertions or insta snapshots.
- x86-64 runs in Docker (`--platform linux/amd64`, the image `rust:1-bookworm`).
- Some differences from PUC Lua are deliberate (yielding across natives and message handlers, main-thread yield to the host, `%.14g` float tostring, buffered non-flushing `print`, text-only chunks, 0x7fffff00 string cap, `global` always reserved, PCG `math.random`, no C modules (`package.cpath`, `loadlib`, C searchers), a `package.path` default without system directories). Don't report or "fix" them.

## Build and test
```sh
cargo build --release --workspace   # plain `cargo build` does not rebuild cli/, so tcvm-cli goes stale
cargo build --release --workspace --features tcvm/tcvm-dev   # with the development knobs below
cargo test --workspace               # tests always have `tcvm-dev`
INSTA_UPDATE=always cargo test       # accept new snapshots, then check them against `lua`
cargo clippy --workspace --all-targets --features tcvm/tcvm-dev
cargo fmt
cargo +1.100 test --workspace --no-default-features --features tcvm/lib-all   # stable: no `nightly`
```
- `nightly` (default): tail-call dispatch and the JIT; without it, a stable trampoline (`vm/abi.rs`).
- `tcvm-dev`: every development-only facility (verifiers, dumps, test modes, `TCVM_*` knobs but `TCVM_JIT=off`, `Lua` test hooks). New dev facilities go behind it, never a new feature. `tools/` needs it.
- Workspace: `tcvm` (root), `derive/`, `cli/` (`tcvm-cli`), `fuzz/` (`tcvm-fuzz`). Pinned nightly in `rust-toolchain.toml`, edition 2024.

Tests: `tests/suite/*.rs` (runtime), `test-files/*.lua` (snapshots), `src/compiler/snapshots`, `cli/tests`. Fix a behavior bug together with a regression test. Never reach the tested path through a limitation that planned work removes; force it explicitly (e.g. `Lua::set_jit_inline(false)`), and see the test fail without the fix.

## Layout
- `src/parser`, `src/compiler`: source → bytecode (`src/instruction.rs`; `OP_INFO` describes each opcode).
- `src/vm`: interpreter; `ops/` handlers by family, `frame.rs`, native protocols (`native.rs`, `async_native.rs`, `ff.rs`), `coro.rs`/`unwind.rs`.
- `src/env`: values, tables, shapes, strings, functions, threads.
- `src/dmm`: GC. Derived from gc-arena but owned by tcvm, not vendored: refactor it freely.
- `src/jit`: method JIT. `build/` → `ir/` → `backend/` (own register allocator, `aarch64/`; `x86_64/` not rebuilt yet). On `jit2.5` the design and status are in `.claude/docs/` (git-ignored): start at `status.md`.
- `src/builtin`: standard library. `src/lua`: embedding API and executor.
- `tools/`: perf and differential scripts. `fuzz/`: differential fuzzer (`--help`; module docs of `fuzz/src/generate/mod.rs` and `fuzz/src/oracle.rs`).
- rust-analyzer is rooted at this checkout; files in sibling worktrees aren't indexed, so query via the main checkout's paths when it is on the same commit.

## JIT knobs (env, `tcvm-dev` builds)
`TCVM_JIT=off` (every build), `TCVM_JIT_HOT_CALL=N`/`TCVM_JIT_HOT_LOOP=N` (1 = compile at first count), `TCVM_JIT_DEOPT_ALL=1`, `TCVM_JIT_INLINE=0`, `TCVM_JIT_DUMP=ir,opt,vcode,ra,asm`, `TCVM_JIT_LOG=1`, `TCVM_JIT_CHECK=1`, `TCVM_JIT_TIME=1`, `TCVM_JIT_ONLY=…`, `TCVM_JIT_FAR=1`, `TCVM_JIT_RA_CAPTURE=dir`, `TCVM_GC_STRESS=N`, `TCVM_HASH_SEED=N` (repeatable `pairs` order), `TCVM_STATS=FILE` (per-opcode dispatches and JIT events at exit). The Bash tool runs zsh: `env $m` with several variables in `$m` sets only the first, so use `env ${=m}`.

## Working style
- Do the step asked and stop: setting up isn't permission to change code, and a design request means a written design, not code. Ask before optional cleanups.
- Design questions: ask them together, numbered, each with facts, options and a recommendation ("leave as is" last). Research them first.
- Ask before departing from an agreed design; a "deviation" line in a report afterwards is not asking.
- Reports and written-up results are short: what changed, what departs, what's left, numbers in a table. No narrative of the investigation.
- Don't run unbounded-recursion scripts on builds without the stack limit, and never switch the user's checkout to compare builds; use a worktree.

## Context and agents
- Read what the change touches. Find Rust symbols with LSP, then `Read` that range; don't page through files with `cat`/`sed`/`head`, and don't re-read what is already in context.
- Hand broad searches and read-only research (where is X used, how does `main` do Y, survey the call sites) to an `Explore` or `general-purpose` agent on Sonnet or Haiku: no need to ask first. Brief it with the question and the paths, ask for the conclusion with `file:line`, not file dumps. Agents that edit code, or on Opus/Fable, need the user's approval.
- Still read yourself the code you're about to edit, and verify an agent's claim before a specification rests on it.
- Parallel agents in worktrees: `git stash` is shared across worktrees, so forbid it in their briefs.

## Bugs and verification
- **Root-cause first.** When something fails, reduce it to a minimal repro (`tools/difflua.sh`, `TCVM_JIT_ONLY`, `TCVM_JIT_HOT_*=1`), read the IR/asm dumps and the code, and find the cause before changing anything. Don't rerun suites, stress runs or benchmarks to see whether a guess helped; rerun the repro.
- Per change: the repro and the tests of the area touched. Per commit: `cargo test --workspace` and clippy, plus the per-step check of the work in progress (`.claude/docs/status.md` for the JIT).
- Slow sweeps only before a merge or when asked: test modes, JIT differentials over all programs, collector stress, the fuzzer, x86-64 in Docker, and bisection over them. Timing benchmarks and A/Bs only when asked; deterministic instruction counts of the loops a change targets are fine.
- Codegen-only changes are checked by IR/asm dumps of the affected programs, not by asm-shape tests.

## Code style
- Inline match expressions over small helpers for primitive operations (no `primitive_lt`-style helpers unless asked).
- Comments: only the non-obvious (invariants, why-not-the-alternative, GC/safety/ordering constraints). One-line contracts; no narration of code or generated asm, no restated signatures. Match the density of neighboring comments.
- When basing code on an upstream implementation, vendor it verbatim and change only what the design requires; justify each changed function against upstream.
- Skip confirmations for routine edits once a refactor is approved.

## Git
- No Claude attribution in commits or PRs (no `Co-Authored-By`, no footers).
- `main` is linear with signed commits. Land PRs by fast-forward (`git push origin <sha>:refs/heads/main`), not GitHub's rebase merge, which strips signatures. Rebase onto `origin/main`, not local `main`.
- Label every new issue: run `gh label list` first and apply every label that fits, with exactly one `priority/*`.
