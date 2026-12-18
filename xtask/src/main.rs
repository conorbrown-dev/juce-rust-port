//! Build helper: `cargo xtask bundle <package> [--release] [--name "Plugin Name"]`
//!
//! Builds the package's cdylib and lays it out as a `.vst3` bundle in
//! `target/bundled/`, the way each OS expects:
//!
//! - Windows: `Name.vst3/Contents/x86_64-win/Name.vst3` (the DLL, renamed)
//! - macOS:   `Name.vst3/Contents/MacOS/Name` plus `Info.plist` and `PkgInfo`
//! - Linux:   `Name.vst3/Contents/x86_64-linux/Name.so`
//!
//! Copy the bundle into your VST3 folder (or point the host at
//! `target/bundled`) to load it.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bundle") => bundle(&args[1..]),
        _ => {
            eprintln!("usage: cargo xtask bundle <package> [--release] [--name \"Plugin Name\"] [--target <triple>]");
            exit(1);
        }
    }
}

fn bundle(args: &[String]) {
    let mut package = None;
    let mut release = false;
    let mut name = None;
    let mut target = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--release" => release = true,
            "--name" => {
                i += 1;
                name = args.get(i).cloned();
            }
            "--target" => {
                i += 1;
                target = args.get(i).cloned();
            }
            p if package.is_none() => package = Some(p.to_string()),
            other => {
                eprintln!("unexpected argument {other}");
                exit(1);
            }
        }
        i += 1;
    }
    let package = package.unwrap_or_else(|| {
        eprintln!("which package? e.g. cargo xtask bundle ferrite_gain --release");
        exit(1);
    });
    let name = name.unwrap_or_else(|| package.clone());

    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut cmd = Command::new(cargo);
    cmd.args(["build", "--package", &package, "--lib"]);
    if release {
        cmd.arg("--release");
    }
    if let Some(t) = &target {
        cmd.args(["--target", t]);
    }
    let status = cmd.status().expect("failed to run cargo");
    if !status.success() {
        exit(status.code().unwrap_or(1));
    }

    let root = workspace_root();
    let mut out_dir = root.join("target");
    if let Some(t) = &target {
        out_dir = out_dir.join(t);
    }
    out_dir = out_dir.join(if release { "release" } else { "debug" });

    let os = target_os(target.as_deref());
    let arch = target_arch(target.as_deref());
    let lib_name = package.replace('-', "_");
    let lib_file = match os.as_str() {
        "windows" => format!("{lib_name}.dll"),
        "macos" => format!("lib{lib_name}.dylib"),
        _ => format!("lib{lib_name}.so"),
    };
    let lib_path = out_dir.join(&lib_file);
    if !lib_path.exists() {
        eprintln!("built library not found at {}", lib_path.display());
        exit(1);
    }

    let bundle_dir = root.join("target").join("bundled").join(format!("{name}.vst3"));
    let _ = fs::remove_dir_all(&bundle_dir);
    let contents = bundle_dir.join("Contents");

    match os.as_str() {
        "windows" => {
            let dir = contents.join(format!("{arch}-win"));
            fs::create_dir_all(&dir).unwrap();
            fs::copy(&lib_path, dir.join(format!("{name}.vst3"))).unwrap();
        }
        "macos" => {
            let dir = contents.join("MacOS");
            fs::create_dir_all(&dir).unwrap();
            fs::copy(&lib_path, dir.join(&name)).unwrap();
            fs::write(contents.join("Info.plist"), info_plist(&name, &lib_name)).unwrap();
            fs::write(contents.join("PkgInfo"), "BNDL????").unwrap();
        }
        _ => {
            let dir = contents.join(format!("{arch}-linux"));
            fs::create_dir_all(&dir).unwrap();
            fs::copy(&lib_path, dir.join(format!("{name}.so"))).unwrap();
        }
    }
    println!("{}", bundle_dir.display());
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn target_os(target: Option<&str>) -> String {
    match target {
        Some(t) if t.contains("windows") => "windows".into(),
        Some(t) if t.contains("apple") => "macos".into(),
        Some(_) => "linux".into(),
        None => env::consts::OS.into(),
    }
}

fn target_arch(target: Option<&str>) -> String {
    let arch = match target {
        Some(t) => t.split('-').next().unwrap_or("x86_64").to_string(),
        None => env::consts::ARCH.to_string(),
    };
    // VST3 bundle folder names
    match arch.as_str() {
        "aarch64" => "arm64".into(),
        other => other.into(),
    }
}

fn info_plist(name: &str, id: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>English</string>
  <key>CFBundleExecutable</key><string>{name}</string>
  <key>CFBundleIdentifier</key><string>com.ferrite.{id}</string>
  <key>CFBundleName</key><string>{name}</string>
  <key>CFBundlePackageType</key><string>BNDL</string>
  <key>CFBundleSignature</key><string>????</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
</dict>
</plist>
"#
    )
}
