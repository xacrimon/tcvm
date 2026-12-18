//! The frame of a vararg function (`vm::frame`): its header above its
//! arguments, its function slot where the call put it, and every tail callee
//! laid out there again. Expected values from Lua 5.5.1.

use crate::common::ok;

#[test]
fn missing_parameters_and_extras() {
    let src = "local function va(a, b, ...) local x, y = ...; return cat(a, b, x, y, select('#', ...)) end
        return cat(va(), va(1), va(1, 2), va(1, 2, 3), va(1, 2, 3, 4, 5))";
    assert_eq!(
        ok(src),
        "nil nil nil nil 0 1 nil nil nil 0 1 2 nil nil 0 1 2 3 nil 1 1 2 3 4 3"
    );
}

/// A vararg and a fixed function tail calling each other stay in one frame's
/// place.
#[test]
fn mixed_tail_recursion_runs_in_constant_stack() {
    let src = "local fx
        local function vv(n, ...) if n == 0 then return select('#', ...) end return fx(n - 1) end
        fx = function(n) return vv(n, 1, 2, 3) end
        return cat(vv(200000, 1))";
    assert_eq!(ok(src), "3");
}

#[test]
fn vararg_tail_calls_with_more_and_fewer_extras() {
    let src = "local function grow(n, ...) if n == 0 then return select('#', ...) end return grow(n - 1, 0, ...) end
        local function shrink(n, a, ...) if n == 0 then return cat(a, select('#', ...)) end return shrink(n - 1, ...) end
        return cat(grow(150), shrink(3, 1, 2, 3, 4, 5, 6))";
    assert_eq!(ok(src), "150 4 2");
}

/// The results' end is kept below each `__close` call while it runs.
#[test]
fn return_to_top_through_vararg_close_metamethods() {
    let src = "local log = {}
        local function mk(name)
          return setmetatable({}, {__close = function(...) log[#log + 1] = name .. select('#', ...) end})
        end
        local function r(...) local a <close> = mk('a'); local b <close> = mk('b'); return ... end
        return cat(cat(r(1, 2, 3)), table.concat(log, ','))";
    assert_eq!(ok(src), "1 2 3 b1,a1");
}

#[test]
fn return_to_top_through_a_native_close_metamethod() {
    let src = "local t = setmetatable({}, {__close = rawlen})
        local function r(...) local a <close> = t; return ... end
        return cat(r(1, 2, 3))";
    assert_eq!(ok(src), "1 2 3");
}

#[test]
fn natives_tail_called_from_a_vararg_frame() {
    let src = "local function f(...) return select('#', ...) end
        local function g(...) return pcall(error, ...) end
        return cat(f(1, 2, 3), g('m', 0))";
    assert_eq!(ok(src), "3 false m");
}
