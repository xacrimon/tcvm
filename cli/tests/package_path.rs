//! `package.path`'s initial value from the environment, as `lua` 5.5.1 reads
//! it, with tcvm's default in place of one with system directories.

use std::process::Command;

const DEFAULT: &str = "./?.lua;./?/init.lua";

fn path_under(name: &str, vars: &[(&str, &str)]) -> String {
    let path = std::env::temp_dir().join(format!("tcvm_cli_{}_{name}.lua", std::process::id()));
    std::fs::write(&path, "io.write(package.path)").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_tcvm-cli"))
        .arg("-f")
        .arg(&path)
        .env_remove("LUA_PATH")
        .env_remove("LUA_PATH_5_5")
        .envs(vars.iter().copied())
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn default_without_variables() {
    assert_eq!(path_under("default", &[]), DEFAULT);
}

#[test]
fn versioned_variable_wins() {
    assert_eq!(path_under("plain", &[("LUA_PATH", "u/?.lua")]), "u/?.lua");
    assert_eq!(
        path_under("both", &[("LUA_PATH", "u"), ("LUA_PATH_5_5", "v;;")]),
        format!("v;{DEFAULT}")
    );
    // Set but empty still counts as set.
    assert_eq!(
        path_under("empty", &[("LUA_PATH", "u"), ("LUA_PATH_5_5", "")]),
        ""
    );
}
