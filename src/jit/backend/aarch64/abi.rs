//! Registers of a region, the allocator's machine environment, the register
//! image order, and `exit_common`.

use crate::jit::backend::aarch64::asm::Gpr;
use crate::jit::backend::reg::{PReg, PRegSet, RegClass};

/// A compiled frame's spill slots, from its frame pointer: past the frame
/// record. Its region is found from return addresses into it
/// (`Region::of_return`).
pub(crate) const FRAME_SPILLS: usize = 16;

/// The address of spill slot `i` of the compiled frame whose frame pointer
/// is `fp`.
#[inline]
pub(crate) fn spill_addr(fp: usize, i: usize) -> usize {
    fp + FRAME_SPILLS + 8 * i
}

/// How many arguments a call passes in registers, x0 up.
pub(crate) const REG_ARGS: u8 = 8;

/// Words of the register image `exit_common` writes: x0-x15, x19-x21,
/// x23-x24, x26-x28, d0-d31, then the region's spill slots from word
/// `IMAGE_SPILLS`.
pub(crate) const EXIT_REGS: usize = IMAGE_SPILLS + MAX_SPILLS;
/// Image word of the first spill slot.
pub(crate) const IMAGE_SPILLS: usize = 64;

/// Pinned for a region's whole body.
pub(crate) const BASE: Gpr = Gpr(22);
pub(crate) const THREAD: Gpr = Gpr(25);
// The handler ABI's runtime (x23) and closure (x24) are allocatable in a
// region, set where code goes on into a handler or a stub that reads them. The
// runtime is a constant of the region; a level's record keeps it
// (`abi::jit_level`), where stubs without it find it (`RT_OF_LEVEL`).
/// Where a level's record keeps the runtime (its x23), from the record.
pub(crate) const RT_OF_LEVEL: usize = crate::vm::stack::rec::X + 8;
const PTR_MASK: u64 = (1 << 48) - 1;
// `direct_miss` makes a function value with one `movz`.
const _: () = assert!(crate::env::value::FUNCTION_BITS & PTR_MASK == 0);
/// The handler slots loaded at every tail-out: this and the pc in x21.
pub(crate) const INSN: Gpr = Gpr(20);
/// Scratch inside one instruction; never allocated. Only x16 needs to be:
/// freeing x17 and d31 means moving the allocator's cycle breaking to it.
pub(crate) const X16: Gpr = Gpr(16);
pub(crate) const X17: Gpr = Gpr(17);

/// Allocatable integer registers, caller-saved first; the argument registers
/// last among those, from the top: calls and helpers fix them, so a value
/// with no hint taking one would stand in the way of a fixed operand.
pub(crate) const INT_PREFERRED: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 4, 3, 2, 1, 0];
pub(crate) const INT_OTHER: [u8; 8] = [19, 20, 21, 23, 24, 26, 27, 28];
pub(crate) const FLOAT_PREFERRED: [u8; 23] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 7, 6, 5, 4, 3, 2, 1, 0,
];
pub(crate) const FLOAT_OTHER: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

/// The allocator's registers: its classes' allocatable ones, preferred
/// first; x17 and d31 park a value in a cycle of moves, x16 carries
/// stack-to-stack moves.
pub(crate) fn ra_env() -> crate::jit::backend::ra::Env {
    crate::jit::backend::ra::Env {
        regs: [
            INT_PREFERRED
                .iter()
                .chain(&INT_OTHER)
                .map(|&r| preg_int(r))
                .collect(),
            FLOAT_PREFERRED
                .iter()
                .chain(&FLOAT_OTHER)
                .map(|&r| preg_float(r))
                .collect(),
        ],
        scratch: [preg_int(17), preg_float(31)],
        transport: preg_int(16),
        c: c_abi(),
    }
}

/// The C convention as the opcode table's rows name it: arguments in x0
/// to x7 and d0 to d7, a result in x0 or d0.
pub(crate) fn c_abi() -> crate::jit::backend::vcode::CAbi {
    crate::jit::backend::vcode::CAbi {
        args: [
            std::array::from_fn(|k| preg_int(k as u8)),
            std::array::from_fn(|k| preg_float(k as u8)),
        ],
        ret: [preg_int(0), preg_float(0)],
        caller_saved: caller_saved(),
        allocatable: allocatable(),
    }
}

/// Every register the allocator hands out: what a call into another region
/// may change.
pub(crate) fn allocatable() -> PRegSet {
    let mut s = PRegSet::empty();
    for r in INT_PREFERRED.iter().chain(&INT_OTHER) {
        s.add(PReg::new(*r as usize, RegClass::Int));
    }
    for r in FLOAT_PREFERRED.iter().chain(&FLOAT_OTHER) {
        s.add(PReg::new(*r as usize, RegClass::Float));
    }
    s
}

/// What a C-ABI call clobbers: x0-x17 and d0-d7, d16-d31.
pub(crate) fn caller_saved() -> PRegSet {
    let mut s = PRegSet::empty();
    for r in 0..=17 {
        s.add(PReg::new(r, RegClass::Int));
    }
    for r in (0..=7).chain(16..=31) {
        s.add(PReg::new(r, RegClass::Float));
    }
    s
}

pub(crate) fn preg_int(r: u8) -> PReg {
    PReg::new(r as usize, RegClass::Int)
}

pub(crate) fn preg_float(r: u8) -> PReg {
    PReg::new(r as usize, RegClass::Float)
}

/// `p`'s name in the dumps.
#[cfg(feature = "tcvm-dev")]
pub(crate) fn reg_name(p: PReg) -> String {
    match p.class() {
        RegClass::Int => format!("x{}", p.hw_enc()),
        RegClass::Float => format!("d{}", p.hw_enc()),
        RegClass::Vector => unreachable!(),
    }
}

/// The register image slot `exit_common` stores a register in.
pub(crate) fn image_index(p: PReg) -> u8 {
    let n = p.hw_enc() as u8;
    match p.class() {
        RegClass::Int => match n {
            0..=15 => n,
            19..=21 => 16 + (n - 19),
            23..=24 => 19 + (n - 23),
            26..=28 => 21 + (n - 26),
            _ => panic!("x{n} is not allocatable"),
        },
        RegClass::Float => 24 + n,
        RegClass::Vector => unreachable!(),
    }
}

/// The spill slots a region may have, all copied to the image.
pub(crate) const MAX_SPILLS: usize = 256;

/// Entered from a region's exit trampoline with x16 = region | exit << 48 and
/// the region's frame still open: stores the register image in `image_index`
/// order, copies the frame's spill slots after it, and pops the frame. A frame
/// dispatch entered tails `jit_exit` in its level; a fast-called one starts a
/// level that returns to its caller, and the interpreter runs the rest of it
/// there. Every allocatable register may hold a value: the runtime comes from
/// the level's record.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn exit_common() {
    core::arch::naked_asm!(
        "ldr x17, [x25, #{record}]",
        "ldr x17, [x17, #{rt_of_level}]",
        "ldr x17, [x17, #{regs}]",
        "stp x0, x1, [x17, #0]",
        "stp x2, x3, [x17, #16]",
        "stp x4, x5, [x17, #32]",
        "stp x6, x7, [x17, #48]",
        "stp x8, x9, [x17, #64]",
        "stp x10, x11, [x17, #80]",
        "stp x12, x13, [x17, #96]",
        "stp x14, x15, [x17, #112]",
        "stp x19, x20, [x17, #128]",
        "stp x21, x23, [x17, #144]",
        "stp x24, x26, [x17, #160]",
        "stp x27, x28, [x17, #176]",
        "stp d0, d1, [x17, #192]",
        "stp d2, d3, [x17, #208]",
        "stp d4, d5, [x17, #224]",
        "stp d6, d7, [x17, #240]",
        "stp d8, d9, [x17, #256]",
        "stp d10, d11, [x17, #272]",
        "stp d12, d13, [x17, #288]",
        "stp d14, d15, [x17, #304]",
        "stp d16, d17, [x17, #320]",
        "stp d18, d19, [x17, #336]",
        "stp d20, d21, [x17, #352]",
        "stp d22, d23, [x17, #368]",
        "stp d24, d25, [x17, #384]",
        "stp d26, d27, [x17, #400]",
        "stp d28, d29, [x17, #416]",
        "stp d30, d31, [x17, #432]",
        // The spill slots, [x29 + 16 + 8i], to the image's spill words.
        "and x9, x16, #0xffffffffffff",
        "ldr w10, [x9, #{num_spills}]",
        "add x11, x29, #{frame_spills}",
        "add x12, x17, #{spills}",
        "cbz w10, 2f",
        "1:",
        "ldr x13, [x11], #8",
        "str x13, [x12], #8",
        "subs w10, w10, #1",
        "b.ne 1b",
        // Pop the frame.
        "2:",
        "ldr w10, [x9, #{frame_size}]",
        "add x10, x29, x10",
        "ldp x29, x30, [x29]",
        "mov sp, x10",
        "mov x20, x16",
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "ldr x24, [x22, #-32]",
        "and x24, x24, #{ptr_mask}",
        "ldr x11, [x23, #{level_land}]",
        "cmp x30, x11",
        "b.eq 3f",
        "adr x16, 4f",
        "mov x17, x22",
        "b {jit_level}",
        "3:",
        "ldr x30, [x23, #{level_ret}]",
        "4:",
        "b {jit_exit}",
        regs = const crate::jit::layout::EXIT_REGS,
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        ptr_mask = const PTR_MASK,
        num_spills = const crate::jit::region::layout::NUM_SPILLS,
        frame_size = const crate::jit::region::layout::FRAME_SIZE,
        spills = const IMAGE_SPILLS * 8,
        level_ret = const crate::jit::layout::LEVEL_RET,
        level_land = const crate::jit::layout::LEVEL_LAND,
        frame_spills = const FRAME_SPILLS,
        jit_level = sym jit_level,
        jit_exit = sym crate::jit::jit_exit,
    )
}

/// Start a level for compiled code: entered by `bl` or `b` with the return
/// address in x30, the handler to run in x16, the base of the level's first
/// frame in x17 and the handler's arguments in x20-x25. Pushes an entry record
/// keeping x22-x25 (`BASE`, `RT`, `CLOSURE`, `THREAD`), as the call clobbers
/// every allocatable register, makes it the thread's, and branches to the
/// handler with x30 = `level_return`. The level ends in `ret_to_native`.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn jit_level() {
    core::arch::naked_asm!(
        "sub sp, sp, #{size}",
        "stp x29, x30, [sp, #0]",
        "ldr x9, [x25, #{record}]",
        "stp x9, x17, [sp, #{prev}]",
        "stp x22, x23, [sp, #{x}]",
        "stp x24, x25, [sp, #{x} + 16]",
        "mov x29, sp",
        "str x29, [x25, #{record}]",
        "ldr x30, [x23, #{level_ret}]",
        "br x16",
        size = const crate::vm::stack::rec::SIZE,
        prev = const crate::vm::stack::rec::PREV,
        x = const crate::vm::stack::rec::X,
        record = const crate::jit::layout::RECORD,
        level_ret = const crate::jit::layout::LEVEL_RET,
    )
}

/// The unwind rules of code running with `sp` at a level's record
/// (`vm::stack::rec`, `{size}` bytes): the caller's frame is read from it.
/// The callee-saved registers are left as they are: compiled frames hold
/// nothing in them, and the Rust caller of the bottom level, which calls
/// with every register but x29 and x30 clobbered, restores its own.
macro_rules! level_record_cfi {
    () => {
        concat!(
            ".cfi_startproc\n",
            ".cfi_def_cfa sp, {size}\n",
            ".cfi_offset x29, -{size}\n",
            ".cfi_offset x30, -{size} + 8\n",
        )
    };
}

/// Where a handler returns its `Exit` (in x0), which only the bottom level
/// does: pops its record and returns to `dispatch_entry`'s caller. Handlers
/// return 4 bytes in (`level_return_addr`), so an unwinder looking up the
/// return address less one finds this routine, whose unwind rule reads the
/// caller's frame from the record: with compiled code's (`unwind::Fde`), a
/// panic in any level reaches the thread's start.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn level_return() {
    core::arch::naked_asm!(
        level_record_cfi!(),
        "nop",
        "ldr x9, [sp, #{x} + 24]",
        "ldr x10, [sp, #{prev}]",
        "str x10, [x9, #{record}]",
        "ldp x29, x30, [sp], #{size}",
        "ret",
        ".cfi_endproc",
        size = const crate::vm::stack::rec::SIZE,
        prev = const crate::vm::stack::rec::PREV,
        x = const crate::vm::stack::rec::X,
        record = const crate::jit::layout::RECORD,
    )
}

/// Where an entry's failed checks go, and what a prototype without a region
/// has for its fast entry (`jit::tail_miss`): `BASE` the callee's, its
/// arguments in its slots and their count in x20, nothing laid out. A tail
/// call from a frame dispatch entered has its landing for a return address,
/// and the frame's header, the callee's now, has the interpreter's
/// continuation: `enter` runs the call from it in the level. Otherwise on to
/// the caller's slow path.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn direct_miss() {
    core::arch::naked_asm!(
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "ldr x17, [x23, #{level_land}]",
        "cmp x30, x17",
        "b.eq 1f",
        "b {call_miss}",
        "1:",
        // Word 0 a function value again, `BASE` the caller's (word 2).
        "sub x21, x22, #32",
        "ldr x9, [x21]",
        "and x9, x9, #{ptr_mask}",
        "movz x10, #{fn_hi}, lsl #48",
        "orr x9, x9, x10",
        "str x9, [x21]",
        "ldr x22, [x21, #16]",
        "ldr x30, [x23, #{level_ret}]",
        "b {enter}",
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        level_land = const crate::jit::layout::LEVEL_LAND,
        level_ret = const crate::jit::layout::LEVEL_RET,
        ptr_mask = const PTR_MASK,
        fn_hi = const crate::env::value::FUNCTION_BITS >> 48,
        call_miss = sym call_miss,
        enter = sym crate::vm::ops::call::enter,
    )
}

/// A direct tail call whose callee has no register entry (the region's tail
/// stub): `BASE` the callee's, word 0 its cell, its first parameters in their
/// registers and the rest in their slots. They go to their slots, and the call
/// on as a fast entry's miss with every parameter given.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn known_tail_miss() {
    core::arch::naked_asm!(
        "ldur x9, [x22, #-32]",
        "and x9, x9, #{ptr_mask}",
        "ldrb w20, [x9, #{params}]",
        "cmp w20, #{regs}",
        "mov w10, #{regs}",
        "csel w10, w20, w10, lo",
        "adr x11, 1f",
        "sub x11, x11, x10, lsl #2",
        "br x11",
        "str x7, [x22, #56]",
        "str x6, [x22, #48]",
        "str x5, [x22, #40]",
        "str x4, [x22, #32]",
        "str x3, [x22, #24]",
        "str x2, [x22, #16]",
        "str x1, [x22, #8]",
        "str x0, [x22]",
        "1:",
        "b {direct_miss}",
        params = const crate::jit::layout::FN_NUM_PARAMS,
        regs = const REG_ARGS,
        ptr_mask = const PTR_MASK,
        direct_miss = sym direct_miss,
    )
}

/// A fast call that cannot go on at its callee's entry, before anything is
/// laid out: x30 the call's return address, `BASE` the callee's and the count
/// in x20. The header becomes a level's (word 0 the callee value again, word
/// 1 the level's continuation), which runs `jit_enter` and returns to the
/// call's return address with `BASE` the callee's again, as a compiled
/// callee's `ret` would.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn call_miss() {
    core::arch::naked_asm!(
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "sub x21, x22, #32",
        "ldr x9, [x21]",
        "and x9, x9, #{ptr_mask}",
        "movz x10, #{fn_hi}, lsl #48",
        "orr x9, x9, x10",
        "ldr x10, [x23, #{ret}]",
        "stp x9, x10, [x21]",
        "mov x17, x22",
        "ldr x16, [x23, #{jit_enter}]",
        "b {jit_level}",
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        ptr_mask = const PTR_MASK,
        fn_hi = const crate::env::value::FUNCTION_BITS >> 48,
        ret = const crate::jit::layout::RET_BITS,
        jit_enter = const crate::jit::layout::JIT_ENTER,
        jit_level = sym jit_level,
    )
}

/// A direct call whose callee has no register entry (its site stub): x16 the
/// caller's region and above it the site's index, `BASE` the callee's, word 0
/// its closure, x30 the call's return address. The parameters go from their
/// registers to their slots, and the call on in a level, as `call_miss`'s,
/// running `jit_enter_known`.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn known_miss() {
    core::arch::naked_asm!(
        "ldur x9, [x22, #-32]",
        "and x9, x9, #{ptr_mask}",
        "ldrb w20, [x9, #{params}]",
        "cmp w20, #{regs}",
        "mov w10, #{regs}",
        "csel w10, w20, w10, lo",
        // The last `w10` of the stores.
        "adr x11, 1f",
        "sub x11, x11, x10, lsl #2",
        "br x11",
        "str x7, [x22, #56]",
        "str x6, [x22, #48]",
        "str x5, [x22, #40]",
        "str x4, [x22, #32]",
        "str x3, [x22, #24]",
        "str x2, [x22, #16]",
        "str x1, [x22, #8]",
        "str x0, [x22]",
        "1:",
        "lsr x9, x16, #48",
        "and x10, x16, #{ptr_mask}",
        "ldr x10, [x10, #{sites}]",
        "mov w11, #{site}",
        "madd x10, x9, x11, x10",
        // Words 1 to 3: back to x30, the caller's base, its pc.
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "sub x21, x22, #32",
        "ldrh w9, [x10, #{hdr}]",
        "sub x9, x21, x9, lsl #3",
        "ldr x11, [x23, #{ret}]",
        "stp x11, x9, [x21, #8]",
        "ldr x11, [x10, #{pc_after}]",
        "str x11, [x21, #24]",
        "mov x17, x22",
        "ldr x16, [x23, #{enter}]",
        "b {jit_level}",
        params = const crate::jit::layout::FN_NUM_PARAMS,
        regs = const REG_ARGS,
        ptr_mask = const PTR_MASK,
        sites = const crate::jit::region::layout::SITES_AT,
        site = const size_of::<crate::jit::region::Site>(),
        hdr = const std::mem::offset_of!(crate::jit::region::Site, hdr),
        pc_after = const std::mem::offset_of!(crate::jit::region::Site, pc_after),
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        ret = const crate::jit::layout::RET_BITS,
        enter = const crate::jit::layout::ENTER_KNOWN,
        jit_level = sym jit_level,
    )
}

/// `CallLevel`: the call whose header compiled code wrote, at x21 with the
/// count in x20, run by `enter` in a level that returns to x30, `BASE` the
/// caller's throughout.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn level_call() {
    core::arch::naked_asm!(
        "add x17, x21, #32",
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "ldr x16, [x23, #{enter}]",
        "b {jit_level}",
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        enter = const crate::jit::layout::ENTER,
        jit_level = sym jit_level,
    )
}

/// A cold helper call's stub (`MOp::CallCold`): the helper with every
/// allocatable caller-saved register kept (x0-x15, d0-d7, d16-d30) but the
/// result's. No CFI: a plain helper is `extern "C"`, so nothing unwinds
/// through it.
macro_rules! cold_stub {
    ($name:ident, $target:path, $first:literal) => {
        #[unsafe(naked)]
        unsafe extern "C" fn $name() {
            core::arch::naked_asm!(
                "stp x29, x30, [sp, #-336]!",
                "mov x29, sp",
                "stp x0, x1, [sp, #16]",
                "stp x2, x3, [sp, #32]",
                "stp x4, x5, [sp, #48]",
                "stp x6, x7, [sp, #64]",
                "stp x8, x9, [sp, #80]",
                "stp x10, x11, [sp, #96]",
                "stp x12, x13, [sp, #112]",
                "stp x14, x15, [sp, #128]",
                "stp d0, d1, [sp, #144]",
                "stp d2, d3, [sp, #160]",
                "stp d4, d5, [sp, #176]",
                "stp d6, d7, [sp, #192]",
                "stp d16, d17, [sp, #208]",
                "stp d18, d19, [sp, #224]",
                "stp d20, d21, [sp, #240]",
                "stp d22, d23, [sp, #256]",
                "stp d24, d25, [sp, #272]",
                "stp d26, d27, [sp, #288]",
                "stp d28, d29, [sp, #304]",
                "str d30, [sp, #320]",
                "bl {target}",
                $first,
                "ldp x2, x3, [sp, #32]",
                "ldp x4, x5, [sp, #48]",
                "ldp x6, x7, [sp, #64]",
                "ldp x8, x9, [sp, #80]",
                "ldp x10, x11, [sp, #96]",
                "ldp x12, x13, [sp, #112]",
                "ldp x14, x15, [sp, #128]",
                "ldp d0, d1, [sp, #144]",
                "ldp d2, d3, [sp, #160]",
                "ldp d4, d5, [sp, #176]",
                "ldp d6, d7, [sp, #192]",
                "ldp d16, d17, [sp, #208]",
                "ldp d18, d19, [sp, #224]",
                "ldp d20, d21, [sp, #240]",
                "ldp d22, d23, [sp, #256]",
                "ldp d24, d25, [sp, #272]",
                "ldp d26, d27, [sp, #288]",
                "ldp d28, d29, [sp, #304]",
                "ldr d30, [sp, #320]",
                "ldp x29, x30, [sp], #336",
                "ret",
                target = sym $target,
            )
        }
    };
}

// The first restore: x0 and x1 for a helper without a result, x1 alone
// past an integer result in x0.
cold_stub!(
    cold_barrier,
    crate::jit::helpers::jit_barrier,
    "ldp x0, x1, [sp, #16]"
);
cold_stub!(
    cold_box_int,
    crate::jit::helpers::jit_box_i64,
    "ldr x1, [sp, #24]"
);
cold_stub!(cold_mm, crate::jit::helpers::jit_mm, "ldr x1, [sp, #24]");
cold_stub!(
    cold_index_fn,
    crate::jit::helpers::jit_index_fn,
    "ldr x1, [sp, #24]"
);
cold_stub!(
    cold_newindex_fn,
    crate::jit::helpers::jit_newindex_fn,
    "ldr x1, [sp, #24]"
);
cold_stub!(
    cold_index,
    crate::jit::helpers::jit_index,
    "ldr x1, [sp, #24]"
);

/// The stub a cold call of `h` goes through: only the helpers a cold arm
/// calls have one.
pub(crate) fn cold_address(h: crate::jit::ir::ops::Helper) -> usize {
    use crate::jit::ir::ops::Helper as H;
    let p: unsafe extern "C" fn() = match h {
        H::Barrier => cold_barrier,
        H::BoxInt => cold_box_int,
        H::Index => cold_index,
        H::Mm => cold_mm,
        H::IndexFn => cold_index_fn,
        H::NewIndexFn => cold_newindex_fn,
        H::FMod
        | H::Sin
        | H::Cos
        | H::Tan
        | H::Asin
        | H::Acos
        | H::Exp
        | H::Log
        | H::Log2
        | H::Log10
        | H::Pow
        | H::Atan2
        | H::LibmFmod
        | H::ArithCoerce
        | H::Unm
        | H::BNot
        | H::Len
        | H::Concat
        | H::UpvalBarrier
        | H::NewClosure
        | H::NoteClosure
        | H::OpenUpval
        | H::Close
        | H::TbcPush
        | H::TbcPop
        | H::NewTable
        | H::SetList
        | H::VarargGet
        | H::VarargTable
        | H::TforNext
        | H::TforIpairs
        | H::GetStr
        | H::SetStr
        | H::NewIndex
        | H::Type
        | H::GetMetatable
        | H::SetMetatable
        | H::RawGet
        | H::RawSet
        | H::RawLen
        | H::ToString
        | H::ToNumber
        | H::StrSub
        | H::StrByte
        | H::TInsert
        | H::TRemove
        | H::LandResults => crate::jit::bug!("no cold stub for {h:?}"),
    };
    p as usize
}

/// The address handlers in a level return to: past `level_return`'s `nop`.
pub(crate) fn level_return_addr() -> usize {
    level_return as *const () as usize + 4
}

/// Enter the region whose entry is in x16 from dispatch, its return address
/// `level_land` (the address past the `blr`), so the region returns with a
/// plain `ret` the return address stack predicts. Dispatch runs with `sp` at
/// the level's record, so the unwind rule is `level_return`'s: an unwinder
/// at a return address of `level_land` reads the caller's frame there.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn level_enter() {
    core::arch::naked_asm!(
        level_record_cfi!(),
        "blr x16",
        // A compiled callee returns its one result in x0 alone.
        "cbz x20, 1f",
        "str x0, [x21]",
        "1:",
        "ldr x23, [sp, #{x} + 8]",
        "ldr x24, [x22, #-32]",
        "and x24, x24, #{ptr_mask}",
        "ldr x30, [x23, #{level_ret}]",
        "ldr x16, [x22, #-24]",
        "and x16, x16, #~31",
        "br x16",
        ".cfi_endproc",
        size = const crate::vm::stack::rec::SIZE,
        x = const crate::vm::stack::rec::X,
        ptr_mask = const PTR_MASK,
        level_ret = const crate::jit::layout::LEVEL_RET,
    )
}

/// Where a region dispatch entered returns: on in its level through the
/// frame's continuation, as an interpreted callee returns (the results'
/// count in `insn`, the values at `pc`), the handler ABI's runtime and
/// closure back.
pub(crate) fn level_land() -> usize {
    level_enter as *const () as usize + 4
}

/// The continuation of a level's first frame: its results go back to the
/// compiled code that started the level, as a fast callee leaves them (the
/// first or nil in x0, the count in `insn`, the values in `pc`), with that
/// code's pinned registers and the level below back.
#[unsafe(naked)]
#[rustc_align(32)]
pub(crate) extern "rust-preserve-none" fn ret_to_native<'gc>(
    _nret: crate::vm::abi::Slot,
    _values: *const crate::instruction::Instruction,
    _base: *mut crate::env::value::Value<'gc>,
    _rt: crate::lua::Context<'gc>,
    _closure: crate::vm::abi::Slot,
    _thread: *mut crate::env::thread::ThreadState<'gc>,
) -> crate::vm::abi::Exit {
    core::arch::naked_asm!(
        "ldr x9, [x25, #{record}]",
        "mov sp, x9",
        "movz x0, #0xfffe, lsl #32",
        "movk x0, #0xffff, lsl #48",
        "cbz x20, 1f",
        "ldr x0, [x21]",
        "1:",
        "ldr x10, [x9, #{prev}]",
        "str x10, [x25, #{record}]",
        "ldp x22, x23, [x9, #{x}]",
        "ldp x24, x25, [x9, #{x} + 16]",
        "ldp x29, x30, [x9, #0]",
        "add sp, x9, #{size}",
        "ret",
        size = const crate::vm::stack::rec::SIZE,
        prev = const crate::vm::stack::rec::PREV,
        x = const crate::vm::stack::rec::X,
        record = const crate::jit::layout::RECORD,
    )
}

/// The continuation of a native's frame while `jit_call_native` runs it for
/// compiled code: it only marks the frame for walks, which find its caller
/// in `ThreadState::shim`. A native that does not return plainly gets
/// `ret_to_native` in its place before it goes on in a level.
#[unsafe(naked)]
#[rustc_align(32)]
pub(crate) extern "rust-preserve-none" fn ret_shim<'gc>(
    _nret: crate::vm::abi::Slot,
    _values: *const crate::instruction::Instruction,
    _base: *mut crate::env::value::Value<'gc>,
    _rt: crate::lua::Context<'gc>,
    _closure: crate::vm::abi::Slot,
    _thread: *mut crate::env::thread::ThreadState<'gc>,
) -> crate::vm::abi::Exit {
    core::arch::naked_asm!("brk #0xf1")
}

/// `CallEntry`'s target for every native, at a constant address (a native
/// has no entry of its own: a word for one broke `FunctionKind`'s niche), with
/// `BASE` the window, word 0 the function's cell and the count in x20: records
/// the caller's frame pointer and return address in the thread for walks
/// (`ret_shim`), runs `jit_native`, and returns as a compiled callee does (the
/// first result in x0, the count in x20, the results at x21). Another outcome
/// goes on in a level running `native_act` on the native's frame, returning to
/// the call's return address through `ret_to_native`, as `call_miss` does.
#[unsafe(naked)]
pub(crate) unsafe extern "C" fn native_adapter() {
    core::arch::naked_asm!(
        ".cfi_startproc",
        "stp x29, x30, [x25, #{shim}]",
        "stp x29, x30, [sp, #-16]!",
        ".cfi_def_cfa_offset 16",
        ".cfi_offset x29, -16",
        ".cfi_offset x30, -8",
        "mov x29, sp",
        "ldr x0, [x25, #{record}]",
        "ldr x0, [x0, #{rt_of_level}]",
        "mov x1, x22",
        "mov x2, x20",
        "ldur x3, [x22, #-32]",
        "mov x4, x25",
        "bl {body}",
        "cmn x1, #1",
        "b.eq 1f",
        "mov x20, x1",
        "mov x21, x22",
        ".cfi_remember_state",
        "ldp x29, x30, [sp], #16",
        ".cfi_def_cfa_offset 0",
        ".cfi_restore x29",
        ".cfi_restore x30",
        "ret",
        ".cfi_restore_state",
        "1:",
        "mov x20, x0",
        "ldp x29, x30, [sp], #16",
        ".cfi_def_cfa_offset 0",
        ".cfi_restore x29",
        ".cfi_restore x30",
        "sub x21, x22, #32",
        "mov x17, x22",
        "ldr x23, [x25, #{record}]",
        "ldr x23, [x23, #{rt_of_level}]",
        "ldr x16, [x23, #{native_act}]",
        "b {jit_level}",
        ".cfi_endproc",
        shim = const crate::jit::layout::SHIM,
        record = const crate::jit::layout::RECORD,
        rt_of_level = const RT_OF_LEVEL,
        native_act = const crate::jit::layout::NATIVE_ACT,
        body = sym crate::jit::helpers::jit_native,
        jit_level = sym jit_level,
    )
}

/// Compiled code's call of a coroutine builtin (`coro::Switch`), with
/// `jit_call_native`'s arguments, recording the caller as `native_adapter` does.
/// The switch function either ran the native, whose result goes back, or names
/// the thread to switch to: this one then waits at its switch point, `BASE` and
/// `CLOSURE` in the frame, and when switched back to returns what the landing
/// function makes of it. Switches are branches, and the stub is entered and
/// returns with branches too (`native_path`), so the return address stack sees
/// only the Rust calls' pairs: a return after a switch would find the other
/// thread's call on top.
macro_rules! coro_stub {
    ($(#[$doc:meta])* $name:ident, $switch:path, $landed:path) => {
        $(#[$doc])*
        #[unsafe(naked)]
        pub(crate) unsafe extern "C" fn $name() {
            // The frame is addressed from x9, not `sp`, as in `stack_switch`.
            core::arch::naked_asm!(
                ".cfi_startproc",
                "stp x29, x30, [x25, #{shim}]",
                "sub x9, sp, #32",
                "mov sp, x9",
                ".cfi_def_cfa_offset 32",
                "stp x29, x30, [x9]",
                "stp x22, x0, [x9, #16]",
                ".cfi_offset x29, -32",
                ".cfi_offset x30, -24",
                ".cfi_offset x22, -16",
                "bl {switch}",
                "cmn x1, #2",
                "b.eq 1f",
                ".cfi_remember_state",
                "ldp x29, x30, [sp], #32",
                ".cfi_def_cfa_offset 0",
                ".cfi_restore x29",
                ".cfi_restore x30",
                ".cfi_restore x22",
                "br x30",
                ".cfi_restore_state",
                // Wait to continue at 2, and switch to the thread in x0,
                // whose fresh stack starts with the runtime in x23
                // (`thread_entry`).
                "1:",
                "mov x9, sp",
                "ldr x23, [x9, #24]",
                "add x10, x25, #{tsw}",
                "adr x11, 2f",
                "stp x9, x11, [x10, #{sp}]",
                "ldp x12, x13, [x9]",
                "stp x13, x12, [x10, #{lr}]",
                "add x11, x0, #{tsw}",
                "ldp x9, x12, [x11, #{sp}]",
                "ldp x30, x29, [x11, #{lr}]",
                "mov sp, x9",
                "mov x25, x0",
                "mov x0, #0",
                "br x12",
                "2:",
                "ldr x0, [sp, #24]",
                "bl {landed}",
                "mov x9, sp",
                "ldr x22, [x9, #16]",
                "ldp x29, x30, [x9]",
                "add sp, x9, #32",
                "br x30",
                ".cfi_endproc",
                shim = const crate::jit::layout::SHIM,
                tsw = const crate::vm::stack::sw::THREAD,
                sp = const crate::vm::stack::sw::SP,
                lr = const crate::vm::stack::sw::LR,
                switch = sym $switch,
                landed = sym $landed,
            )
        }
    };
}

coro_stub!(
    /// `coroutine.resume`.
    #[allow(
        dead_code,
        reason = "step 6: the coroutine switch call, whose convention is open"
    )]
    coro_resume,
    crate::jit::helpers::jit_resume_switch,
    crate::jit::helpers::jit_resume_landed
);
coro_stub!(
    /// A `coroutine.wrap` function.
    #[allow(
        dead_code,
        reason = "step 6: the coroutine switch call, whose convention is open"
    )]
    coro_wrap,
    crate::jit::helpers::jit_wrap_switch,
    crate::jit::helpers::jit_coro_landed
);
coro_stub!(
    /// `coroutine.yield`.
    #[allow(
        dead_code,
        reason = "step 6: the coroutine switch call, whose convention is open"
    )]
    coro_yield,
    crate::jit::helpers::jit_yield_switch,
    crate::jit::helpers::jit_coro_landed
);

/// Continue in the handler in `JitRuntime::jump_target` at the start of the
/// thread's current level: where the unwinder resets a thread to the level of
/// the frame that catches.
#[unsafe(naked)]
pub(crate) extern "rust-preserve-none" fn level_jump<'gc>(
    _insn: crate::vm::abi::Slot,
    _pc: *const crate::instruction::Instruction,
    _base: *mut crate::env::value::Value<'gc>,
    _rt: crate::lua::Context<'gc>,
    _closure: crate::vm::abi::Slot,
    _thread: *mut crate::env::thread::ThreadState<'gc>,
) -> crate::vm::abi::Exit {
    core::arch::naked_asm!(
        "ldr x9, [x25, #{record}]",
        "mov sp, x9",
        "mov x29, x9",
        "ldr x30, [x23, #{level_ret}]",
        "ldr x16, [x23, #{target}]",
        "br x16",
        record = const crate::jit::layout::RECORD,
        level_ret = const crate::jit::layout::LEVEL_RET,
        target = const crate::jit::layout::JUMP_TARGET,
    )
}

/// The bottom level's start, from `dispatch::call_handler`: `jit_level`
/// for the handler `target`.
#[unsafe(naked)]
pub(crate) unsafe extern "rust-preserve-none" fn dispatch_entry<'gc>(
    _insn: crate::vm::abi::Slot,
    _pc: *const crate::instruction::Instruction,
    _base: *mut crate::env::value::Value<'gc>,
    _rt: crate::lua::Context<'gc>,
    _closure: crate::vm::abi::Slot,
    _thread: *mut crate::env::thread::ThreadState<'gc>,
    _target: crate::vm::abi::Handler,
) -> crate::vm::abi::Exit {
    core::arch::naked_asm!(
        "mov x16, x26",
        "mov x17, #0",
        "b {jit_level}",
        jit_level = sym jit_level,
    )
}

/// The native stack pointer.
#[inline(always)]
pub(crate) fn stack_pointer() -> usize {
    let sp: usize;
    unsafe {
        core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack, preserves_flags))
    };
    sp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_order() {
        // `exit_common`'s stores, by image word.
        assert_eq!(image_index(preg_int(15)), 15);
        assert_eq!(image_index(preg_int(19)), 16);
        assert_eq!(image_index(preg_int(21)), 18);
        assert_eq!(image_index(preg_int(23)), 19);
        assert_eq!(image_index(preg_int(24)), 20);
        assert_eq!(image_index(preg_int(26)), 21);
        assert_eq!(image_index(preg_int(28)), 23);
        assert_eq!(image_index(preg_float(0)), 24);
        assert_eq!(image_index(preg_float(31)), 55);
    }
}
