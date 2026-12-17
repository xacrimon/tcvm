//! Machine code: code memory, the block layout, the target-neutral VCode,
//! the register allocator, and the per-target instruction selection and
//! emission.
//!
//! Everything outside a target's own module names it as `target`, and uses
//! of it only what is listed here; a new target exports the same items.
//!
//! - `target::inst`: the opcodes (`MOp`) and their rows (`ROWS`), which
//!   `vcode::MInst` records are read through.
//! - `target::select`: `Select`, the low-level IR to `VCode`.
//! - `target::emit`: `emit`, an allocated region to `emit::Emitted`, with the
//!   region's hand-written entries and stubs.
//! - `target::asm`: `Asm`.
//! - `target::abi`: the allocator's and the calls' registers, the exit's
//!   register image, the frame's spill slots, register names for the dumps,
//!   and the routines between compiled code, the interpreter's handlers and
//!   levels.
//! - `target::code`: branch reach and the encodings code memory patches
//!   (`REACH`, `RANGE_SIZES`, `reaches`, `BRANCH`, `retarget`, `call`, `JUMP`,
//!   `jump`, `ISLAND`, `island`), `sync_icache`, and `objdump` for the
//!   dumps.
//! - `target::unwind`: the DWARF registers and rules of `unwind::Fde`
//!   (`CODE_ALIGN`, `RETURN_COLUMN`, `entry_rules`, `frame_rules`).

pub(crate) mod alloc;
pub(crate) mod code;
pub(crate) mod emit;
pub(crate) mod order;
pub(crate) mod ra;
pub(crate) mod reg;
pub(crate) mod unwind;
pub(crate) mod vcode;

// The one place a target is chosen. No arm for other targets: `cfg(jit)`
// (`build.rs`) holds only where one exists.
cfg_select! {
    target_arch = "aarch64" => {
        pub(crate) mod aarch64;
        pub(crate) use aarch64 as target;
    }
    target_arch = "x86_64" => {
        pub(crate) mod x86_64;
        pub(crate) use x86_64 as target;
    }
}
