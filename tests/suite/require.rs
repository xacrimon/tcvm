//! `require` and the `package` library. Expected strings come from `lua`
//! 5.5.1 running the same code, without the lines and fields of its C
//! searchers, which tcvm leaves out.

use std::path::Path;

use tcvm::Lua;
use tcvm::lua::Lib;

use crate::common::{TempDir, ok, start_on};

/// A fresh directory holding `files`, as `(path, contents)`.
fn dir_with(test: &str, files: &[(&str, &str)]) -> TempDir {
    let dir = TempDir::new(&format!("require-{test}"));
    for (name, contents) in files {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }
    dir
}

/// Run `src` with `dir` (ending in `/`) bound to the local `dir`.
fn run(dir: &Path, src: &str) -> String {
    ok(&format!(
        "local dir = {:?} {src}",
        format!("{}/", dir.display())
    ))
}

#[test]
fn package_table() {
    assert_eq!(
        ok("local t = {}
            for k, v in pairs(package.loaded) do t[#t + 1] = k .. '=' .. tostring(v == _G[k]) end
            table.sort(t)
            return cat(table.concat(t, ' '), package.config == '/\\n;\\n?\\n!\\n-\\n',
                       #package.searchers, package.cpath, package.loadlib)"),
        "_G=true coroutine=true debug=true io=true math=true os=true package=true \
         string=true table=true utf8=true true 2 nil nil"
    );
}

/// `package.loaded` has every library whichever order the host opens them in.
#[test]
fn loaded_whatever_the_load_order() {
    let mut lua = Lua::new();
    lua.load(Lib::Package);
    lua.load(Lib::Basic);
    lua.load(Lib::Table);
    let ex = start_on(
        &mut lua,
        "local l = package.loaded
         return l._G == _G and l.table == table and l.package == package and l.string == nil",
    );
    assert!(lua.execute::<bool>(&ex).unwrap());
}

#[test]
fn preload() {
    assert_eq!(
        ok("package.preload.p = function(...) return cat('P', ...) end
            local a, b = require 'p'
            package.preload.n = function() end
            package.preload.s = function(name) package.loaded[name] = 'set' end
            package.preload.f = function() return false end
            return cat(a, b, require 'p', select('#', require 'p'), require 'n', require 's',
                       require 'f')"),
        "P p :preload: :preload: P p :preload: 1 true set false :preload:"
    );
}

/// `require` keeps the `loaded` and `preload` tables it started with, and
/// reads `package.searchers` from its own `package` table at each call.
#[test]
fn fixed_tables_and_live_searchers() {
    assert_eq!(
        ok("local preload, loaded = package.preload, package.loaded
            package.preload, package.loaded = {}, {}
            preload.m = function() return 'M' end
            local m = require 'm'
            local again = require 'm'
            local r = require
            package.searchers = {function(n) return function() return 'S:' .. n end, 'x' end}
            _G.package = nil
            return cat(m, again, loaded.m, r 'q')"),
        "M M M S:q x"
    );
}

#[test]
fn lua_files() {
    let dir = dir_with(
        "files",
        &[
            ("mod.lua", "return {name = ..., file = select(2, ...)}"),
            ("a/b.lua", "return 'ab'"),
            ("pkg/init.lua", "return 'init', ..."),
            ("sb.lua", "#!/usr/bin/env lua\nreturn 'shebang'"),
        ],
    );
    assert_eq!(
        run(
            &dir,
            "package.path = dir .. '?.lua;' .. dir .. '?/init.lua'
             local m, file = require 'mod'
             local i1, i2 = require 'pkg'
             local sb, sbfile = require 'sb'
             return cat(m.name, file == dir .. 'mod.lua', m.file == file, require 'mod' == m,
                        require 'a.b', i1, i2 == dir .. 'pkg/init.lua', sb, sbfile == dir .. 'sb.lua')"
        ),
        "mod true true true ab init true shebang true"
    );
}

/// A file that fails to load or to run leaves no entry in `package.loaded`.
#[test]
fn failing_files() {
    let dir = dir_with(
        "errors",
        &[
            ("err.lua", "error('boom')"),
            ("syntax.lua", "return 1 +"),
            ("errt.lua", "error({code = 7})"),
        ],
    );
    assert_eq!(
        run(
            &dir,
            r#"package.path = dir .. '?.lua'
               local _, e1 = pcall(require, 'err')
               local _, e2 = pcall(require, 'syntax')
               local _, e3 = pcall(require, 'errt')
               return cat(e1:match('err%.lua:1: boom$') ~= nil,
                          e2:find("error loading module 'syntax' from file '" .. dir
                                  .. "syntax.lua':\n\t", 1, true) == 1,
                          e2:find('syntax%.lua:1') ~= nil,
                          e3.code, package.loaded.err, package.loaded.syntax)"#
        ),
        "true true true 7 nil nil"
    );
}

#[test]
fn not_found() {
    assert_eq!(
        ok("package.path = 'x/?.lua;y/?.lua'
            local _, e1 = pcall(require, 'a.b')
            package.path = 5
            local _, e2 = pcall(require, 'n')
            package.path = {}
            local _, e3 = pcall(require, 'n')
            package.searchers = {function() return 5 end, function() end,
                                 function() return {}, 1 end, function(n) return 'tried ' .. n end}
            local _, e4 = pcall(require, 'z')
            package.searchers = {}
            local _, e5 = pcall(require, 'z')
            package.searchers = nil
            local _, e6 = pcall(require, 'z')
            return table.concat({e1, e2, e3, e4, e5, e6}, '|')"),
        "module 'a.b' not found:\n\
         \tno field package.preload['a.b']\n\
         \tno file 'x/a/b.lua'\n\
         \tno file 'y/a/b.lua'|\
         module 'n' not found:\n\
         \tno field package.preload['n']\n\
         \tno file '5'|\
         'package.path' must be a string|\
         module 'z' not found:\n\
         \t5\n\
         \ttried z|\
         module 'z' not found:|\
         'package.searchers' must be a table"
    );
}

#[test]
fn searchpath() {
    let dir = dir_with("searchpath", &[("a/b.lua", ""), ("pkg/x", "")]);
    assert_eq!(
        run(
            &dir,
            "local sp = package.searchpath
             local function s(...)
                 return select('#', ...) == 1 and tostring(...) or tostring(select(2, ...))
             end
             return table.concat({
                 s(sp('a.b', dir .. '?.lua') == dir .. 'a/b.lua'),
                 s(sp('a.b', 'x/?.lua;x/?/y.lua', '')),
                 s(sp('a_b', dir .. '?.lua', '_') == dir .. 'a/b.lua'),
                 s(sp('a.b', 'x/?.lua', '.', 'XX')),
                 s(sp('a.b', ';;x?;')),
                 s(sp('a.b', '')),
                 s(sp(1.5, 'x?')),
                 s(sp('pkg', dir .. '?') == dir .. 'pkg'),
             }, '|')"
        ),
        "true|no file 'x/a.b.lua'\n\tno file 'x/a.b/y.lua'|true|no file 'x/aXXb.lua'|\
         no file ''\n\tno file ''\n\tno file 'xa/b'\n\tno file ''|no file ''|no file 'x1/5'|true"
    );
}

/// A result past the string cap raises; the check comes before the building.
#[test]
fn oversized_search_raises() {
    assert_eq!(
        ok("local name, path = ('x'):rep(50000), ('?'):rep(50000)
            local ok1, e1 = pcall(package.searchpath, name, path)
            package.path = path
            local ok2, e2 = pcall(require, name)
            return cat(ok1, e1, ok2, e2)"),
        "false resulting string too large false resulting string too large"
    );
}

#[test]
fn argument_errors() {
    assert_eq!(
        ok("local _, e1 = pcall(require)
            local _, e2 = pcall(require, {})
            local _, e3 = pcall(package.searchers[1])
            local _, e4 = pcall(package.searchers[2], {})
            local _, e5 = pcall(function() local x = package.searchpath('a') return x end)
            return table.concat({e1, e2, e3, e4, e5}, '|')"),
        "bad argument #1 to 'require' (string expected, got no value)|\
         bad argument #1 to 'require' (string expected, got table)|\
         bad argument #1 to '?' (string expected, got no value)|\
         bad argument #1 to '?' (string expected, got table)|\
         c:5: bad argument #2 to 'searchpath' (string expected, got no value)"
    );
}

/// `require` reads `package`, `package.loaded` and `package.preload` through
/// `__index` and stores through `__newindex`, in `lua`'s order.
#[test]
fn metamethods() {
    assert_eq!(
        ok("local log = {}
            local function L(s) log[#log + 1] = s end
            local searchers = package.searchers
            setmetatable(package.loaded, {
                __index = function(_, k) L('get ' .. k) end,
                __newindex = function(t, k, v) L('set ' .. k .. '=' .. tostring(v)) rawset(t, k, v) end})
            setmetatable(package.preload, {__index = function(_, k)
                L('preload ' .. k)
                if k == 'lazy' then return function() return 'LAZY' end end
                if k == 'none' then return function() end end
            end})
            L(cat(require 'lazy'))
            L(cat(require 'none'))
            package.searchers, package.path = nil, nil
            setmetatable(package, {__index = function(_, k)
                L('package ' .. k)
                return k == 'searchers' and searchers or 'x/?'
            end})
            L(cat(pcall(require, 'm')))
            return table.concat(log, '|')"),
        "get lazy|preload lazy|set lazy=LAZY|LAZY :preload:|\
         get none|preload none|get none|set none=true|true :preload:|\
         get m|package searchers|preload m|package path|\
         false module 'm' not found:\n\tno field package.preload['m']\n\tno file 'x/m'"
    );
}

/// `__index` may be a table and give the module itself; a store `__newindex`
/// drops leaves `true`; what a metamethod raises comes out of `require`.
#[test]
fn metamethod_results() {
    assert_eq!(
        ok(
            "setmetatable(package.loaded, {__index = {have = 'H'}, __newindex = function() end})
            package.preload.p = function() return 'P' end
            local n, have = select('#', require 'have'), require 'have'
            local p, data = require 'p'
            setmetatable(package.loaded, {__index = function() error('boom', 0) end})
            local _, e = pcall(require, 'q')
            return cat(n, have, p, data, rawget(package.loaded, 'p'), e)"
        ),
        "1 H true :preload: nil boom"
    );
}

/// A loader, a searcher and a metamethod may yield: `require` is no C-call
/// boundary in tcvm (`lua` raises "attempt to yield across a C-call boundary").
#[test]
fn yields() {
    assert_eq!(
        ok(
            "package.preload.y = function(...) return coroutine.yield(...) end
            local co = coroutine.wrap(function() return require 'y' end)
            local y = cat(co(), co('resumed'), package.loaded.y)
            package.searchers = {function(n) return coroutine.yield('search ' .. n) end}
            co = coroutine.wrap(function() return require 's' end)
            local s = cat(co(), co(function() return 'S' end, 'data'))
            setmetatable(package.loaded, {__index = function(_, k) return coroutine.yield('get ' .. k) end})
            co = coroutine.wrap(function() return require 'i' end)
            return table.concat({y, s, cat(co(), co('I'))}, '|')"
        ),
        "y resumed resumed|search s S data|get i I"
    );
}
