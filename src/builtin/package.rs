//! `require` and the `package` library. Without a C API there are no C
//! modules: no `cpath`, no `loadlib`, and only the preload and Lua searchers.

use std::ffi::OsStr;
use std::os::unix::ffi::{OsStrExt, OsStringExt};

use crate::Context;
use crate::builtin::util;
use crate::env::string::MAX_LEN;
use crate::env::{Error, Function, LuaString, MetamethodBits, NativeClosure, Stack, Table, Value};
use crate::vm::async_native::{AsyncError, Cx, Local};
use crate::vm::native::{NativeOut, try_out};

/// `LUA_PATH_DEFAULT` without system directories.
const DEFAULT_PATH: &[u8] = b"./?.lua;./?/init.lua";

pub fn load<'gc>(ctx: Context<'gc>) {
    let mc = ctx.mutation();
    let lib = Table::new(ctx);
    let s = |bytes: &[u8]| Value::string(LuaString::new(ctx, bytes));
    let set = |k: &[u8], v: Value<'gc>| lib.raw_set(ctx, s(k), v);

    let searchers = Table::new(ctx);
    searchers.raw_set_index(
        ctx,
        1,
        Value::function(Function::new_cont(mc, searcher_preload, &[])),
    );
    searchers.raw_set_index(
        ctx,
        2,
        Value::function(Function::new_cont(mc, searcher_lua, &[Value::table(lib)])),
    );

    set(
        b"searchpath",
        Value::function(Function::new_native(mc, lua_searchpath, &[])),
    );
    set(b"config", s(b"/\n;\n?\n!\n-\n"));
    set(b"path", s(&env_path()));
    set(b"loaded", Value::table(ctx.loaded()));
    set(b"preload", Value::table(ctx.preload()));
    set(b"searchers", Value::table(searchers));
    util::register_lib(ctx, b"package", lib);

    let require = Function::new_cont(mc, lua_require, &[Value::table(lib)]);
    ctx.globals()
        .raw_set(ctx, s(b"require"), Value::function(require));
}

/// `setpath`: `LUA_PATH_5_5`, else `LUA_PATH`, else the default.
fn env_path() -> Vec<u8> {
    let var = std::env::var_os("LUA_PATH_5_5").or_else(|| std::env::var_os("LUA_PATH"));
    var.map_or_else(|| DEFAULT_PATH.to_vec(), |p| expand_path(p.into_vec()))
}

/// `path` with the default in place of its first `;;`.
fn expand_path(path: Vec<u8>) -> Vec<u8> {
    let Some(k) = path.windows(2).position(|w| w == b";;") else {
        return path;
    };
    let mut out = Vec::with_capacity(path.len() + DEFAULT_PATH.len());
    if k > 0 {
        out.extend_from_slice(&path[..k]);
        out.push(b';');
    }
    out.extend_from_slice(DEFAULT_PATH);
    if k + 2 < path.len() {
        out.push(b';');
        out.extend_from_slice(&path[k + 2..]);
    }
    out
}

/// `luaL_gsub`: every occurrence of the non-empty `pat`, left to right,
/// replaced by `rep`. The length is checked before anything is built.
fn gsub<'gc>(ctx: Context<'gc>, s: &[u8], pat: &[u8], rep: &[u8]) -> Result<Vec<u8>, Error<'gc>> {
    let mut parts = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.windows(pat.len()).position(|w| w == pat) {
        parts.push(&rest[..i]);
        rest = &rest[i + pat.len()..];
    }
    parts.push(rest);
    let len = parts.iter().map(|p| p.len()).sum::<usize>() + (parts.len() - 1) * rep.len();
    if len > MAX_LEN {
        return Err(Error::from_str(ctx, "resulting string too large"));
    }
    Ok(parts.join(rep))
}

/// The first readable file among `path`'s templates with `name` in place of
/// `?` and `sep` in `name` replaced by `dirsep`, or the `no file '…'` list.
fn search_path<'gc>(
    ctx: Context<'gc>,
    name: &[u8],
    path: &[u8],
    sep: &[u8],
    dirsep: &[u8],
) -> Result<Result<LuaString<'gc>, LuaString<'gc>>, Error<'gc>> {
    // As PUC: `sep`'s first byte decides whether to replace.
    let name = match sep.first() {
        Some(c) if name.contains(c) => &gsub(ctx, name, sep, dirsep)?,
        _ => name,
    };
    let names = gsub(ctx, path, b"?", name)?;
    for file in names.split(|&b| b == b';') {
        // Like `fopen(…, "r")`, this opens a directory too.
        if std::fs::File::open(OsStr::from_bytes(file)).is_ok() {
            return Ok(Ok(LuaString::new(ctx, file)));
        }
    }
    let list = gsub(ctx, &names, b";", b"'\n\tno file '")?;
    let msg = [b"no file '", &list[..], b"'"].concat();
    Ok(Err(LuaString::checked(ctx, &msg)?))
}

/// `searchpath(name, path [, sep [, rep]])`.
fn lua_searchpath<'gc>(
    ctx: Context<'gc>,
    _closure: &NativeClosure<'gc>,
    mut stack: Stack<'gc, '_>,
) -> Result<(), Error<'gc>> {
    const F: &str = "searchpath";
    let name = util::check_string_arg(ctx, &stack, F, 1)?;
    let path = util::check_string_arg(ctx, &stack, F, 2)?;
    let sep = util::opt_string(ctx, stack.get(2), F, 3)?;
    let rep = util::opt_string(ctx, stack.get(3), F, 4)?;
    let sep = sep.map_or(&b"."[..], |s| s.as_bytes());
    let rep = rep.map_or(&b"/"[..], |s| s.as_bytes());
    match search_path(ctx, name.as_bytes(), path.as_bytes(), sep, rep)? {
        Ok(file) => stack.ret1(Value::string(file)),
        Err(msg) => stack.replace(&[Value::nil(), Value::string(msg)]),
    }
    Ok(())
}

/// What a searcher returns, from the module name and the value it looked up.
type SearchResult = for<'gc> fn(
    Context<'gc>,
    &mut Stack<'gc, '_>,
    LuaString<'gc>,
    Value<'gc>,
) -> Result<(), Error<'gc>>;

/// Return `result(name, t[key])`, async only if `t[key]` is up to `__index`.
fn search<'gc>(
    ctx: Context<'gc>,
    mut stack: Stack<'gc, '_>,
    name: LuaString<'gc>,
    (t, key): (Table<'gc>, LuaString<'gc>),
    result: SearchResult,
) -> NativeOut {
    let v = t.raw_get(Value::string(key));
    if !v.is_nil() || !t.shape().has_mm(MetamethodBits::INDEX) {
        return NativeOut::plain(result(ctx, &mut stack, name, v));
    }
    stack.replace(&[Value::string(name), Value::table(t), Value::string(key)]);
    stack.spawn_action(ctx, move |cx| async move {
        let [name, t, key] = take(&cx);
        let v = util::gettable(&cx, t, key).await?;
        cx.try_enter(|ctx, stack| {
            let name = stack.get_local(name).get_string().expect("module name");
            let v = stack.get_local(v);
            result(ctx, stack, name, v)
        })
    })
}

/// The first searcher: `package.preload[name]`, with loader data `:preload:`.
fn searcher_preload<'gc>(
    ctx: Context<'gc>,
    _closure: &NativeClosure<'gc>,
    stack: Stack<'gc, '_>,
) -> NativeOut {
    let name = try_out!(util::check_string_arg(ctx, &stack, "?", 1));
    search(ctx, stack, name, (ctx.preload(), name), preload_result)
}

fn preload_result<'gc>(
    ctx: Context<'gc>,
    stack: &mut Stack<'gc, '_>,
    name: LuaString<'gc>,
    loader: Value<'gc>,
) -> Result<(), Error<'gc>> {
    if loader.is_nil() {
        let msg = [b"no field package.preload['", name.as_bytes(), b"']"].concat();
        stack.ret1(Value::string(LuaString::checked(ctx, &msg)?));
    } else {
        stack.replace(&[loader, Value::string(LuaString::new(ctx, b":preload:"))]);
    }
    Ok(())
}

/// The second searcher: a Lua file through `package.path`, with its file
/// name as loader data. Upvalue 0 is the `package` table.
fn searcher_lua<'gc>(
    ctx: Context<'gc>,
    closure: &NativeClosure<'gc>,
    stack: Stack<'gc, '_>,
) -> NativeOut {
    let name = try_out!(util::check_string_arg(ctx, &stack, "?", 1));
    let package = closure.upvalues()[0].get_table().expect("package table");
    let key = LuaString::new(ctx, b"path");
    search(ctx, stack, name, (package, key), file_result)
}

fn file_result<'gc>(
    ctx: Context<'gc>,
    stack: &mut Stack<'gc, '_>,
    name: LuaString<'gc>,
    path: Value<'gc>,
) -> Result<(), Error<'gc>> {
    let Some(path) = util::to_lstring(ctx, path) else {
        return Err(Error::from_str(ctx, "'package.path' must be a string"));
    };
    let file = match search_path(ctx, name.as_bytes(), path.as_bytes(), b".", b"/")? {
        Ok(file) => file,
        Err(msg) => {
            stack.ret1(Value::string(msg));
            return Ok(());
        }
    };
    match ctx.load_file_with(Some(file.as_bytes()), Value::table(ctx.globals())) {
        Ok(f) => {
            stack.replace(&[Value::function(f), Value::string(file)]);
            Ok(())
        }
        Err(e) => {
            let e = crate::builtin::basic::load_error_value(ctx, &e);
            let e = e.get_string().map_or(&[][..], |s| s.as_bytes());
            let name = name.as_bytes();
            let msg = [
                b"error loading module '",
                name,
                b"' from file '",
                file.as_bytes(),
                b"':\n\t",
                e,
            ];
            Err(Error::from_bytes(ctx, &msg.concat()))
        }
    }
}

/// Move the window's first `N` values (nil for a missing one) into locals,
/// leaving it empty.
fn take<const N: usize>(cx: &Cx) -> [Local; N] {
    cx.enter(|_, mut stack| {
        let locals = std::array::from_fn(|i| {
            let v = stack.get(i);
            stack.local(v)
        });
        stack.clear();
        locals
    })
}

/// Make `locals` the window: a call, or the results.
fn put<const N: usize>(cx: &Cx, locals: [Local; N]) {
    cx.enter(|_, mut stack| {
        let values = locals.map(|l| stack.get_local(l));
        stack.replace(&values);
    });
}

/// `require(name)`: `package.loaded[name]` if true, else the value of the
/// loader that the first of `package.searchers` to find one returns, and the
/// loader data. Upvalue 0 is the `package` table.
fn lua_require<'gc>(
    ctx: Context<'gc>,
    closure: &NativeClosure<'gc>,
    mut stack: Stack<'gc, '_>,
) -> NativeOut {
    let name = Value::string(try_out!(util::check_string_arg(ctx, &stack, "require", 1)));
    let loaded = ctx.loaded();
    let module = loaded.raw_get(name);
    if !module.is_falsy() {
        stack.ret1(module);
        return NativeOut::RETURN;
    }
    stack.replace(&[name, Value::table(loaded), closure.upvalues()[0]]);
    stack.spawn_action(ctx, |cx| async move {
        let is_nil = |l| cx.enter(|_, mut stack| stack.get_local(l).is_nil());
        let [name, loaded, package] = take(&cx);
        let module = util::gettable(&cx, loaded, name).await?;
        if !cx.enter(|_, mut stack| stack.get_local(module).is_falsy()) {
            put(&cx, [module]);
            return Ok(());
        }
        let (loader, data) = find_loader(&cx, name, package).await?;
        put(&cx, [loader, name, data]);
        cx.call(0).await;
        let [returned] = take(&cx);
        if !is_nil(returned) {
            util::settable(&cx, loaded, name, returned).await?;
        }
        // Read back: the loader may have set it, and `__newindex` decides
        // what a store does.
        let mut module = util::gettable(&cx, loaded, name).await?;
        if is_nil(module) {
            module = cx.enter(|_, mut stack| stack.local(Value::boolean(true)));
            util::settable(&cx, loaded, name, module).await?;
        }
        put(&cx, [module, data]);
        Ok(())
    })
}

/// The first function one of `package.searchers` returns, and its data. A
/// string (or number) returned instead is a message for the not-found error;
/// anything else says nothing.
async fn find_loader(cx: &Cx, name: Local, package: Local) -> Result<(Local, Local), AsyncError> {
    let key =
        cx.enter(|ctx, mut stack| stack.local(Value::string(LuaString::new(ctx, b"searchers"))));
    let searchers = util::gettable(cx, package, key).await?;
    if cx.enter(|_, mut stack| stack.get_local(searchers).get_table().is_none()) {
        return Err(cx.error("'package.searchers' must be a table"));
    }
    let mut msgs = Vec::new();
    let mut i = 1;
    loop {
        cx.try_enter(|ctx, stack| {
            let name = stack.get_local(name);
            let searchers = stack
                .get_local(searchers)
                .get_table()
                .expect("searchers table");
            let searcher = searchers.raw_get_index(i);
            if searcher.is_nil() {
                let name = name.get_string().expect("module name").as_bytes();
                let msg = [b"module '", name, b"' not found:", &msgs].concat();
                return Err(Error::from_bytes(ctx, &msg));
            }
            stack.replace(&[searcher, name]);
            Ok(())
        })?;
        cx.call(0).await;
        let found = cx.enter(|ctx, stack| {
            let found = stack.get(0);
            if let Some(s) = util::to_lstring(ctx, found) {
                msgs.extend_from_slice(b"\n\t");
                msgs.extend_from_slice(s.as_bytes());
            }
            found.get_function().is_some()
        });
        if found {
            let [loader, data] = take(cx);
            return Ok((loader, data));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::expand_path;

    #[test]
    fn double_separator_expands_to_the_default() {
        let x = |p: &str| String::from_utf8(expand_path(p.into())).unwrap();
        assert_eq!(x("plain"), "plain");
        assert_eq!(x(";;"), "./?.lua;./?/init.lua");
        assert_eq!(x(";;b"), "./?.lua;./?/init.lua;b");
        assert_eq!(x("a;;"), "a;./?.lua;./?/init.lua");
        assert_eq!(x("x;;y;;z"), "x;./?.lua;./?/init.lua;y;;z");
    }
}
