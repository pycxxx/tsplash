//! Builds the same sources as the Makefile, without the command line program.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const KERNELS: [&str; 4] = [
    "kernels/encoder.metal",
    "kernels/decoder.metal",
    "kernels/draft.metal",
    "kernels/splash/dense_attention.metal",
];

fn main() {
    for path in ["include", "kernels", "src", "tools", "rust/build.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let target = |name: &str| env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "macos" || target("CARGO_CFG_TARGET_ARCH") != "aarch64" {
        return;
    }
    let kernels = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("kernels.cpp");
    let status = Command::new("python3")
        .arg("tools/embed_kernels.py")
        .arg(&kernels)
        .args(KERNELS)
        .status()
        .expect("python3 is needed, which is part of Xcode's command line tools");
    assert!(status.success(), "cannot embed the kernels");

    let mut sources = vec![kernels];
    find(Path::new("src"), &mut sources);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        // Slow without it, also in a debug build of the program.
        .opt_level(2)
        .flag("-fobjc-arc")
        .define("ACCELERATE_NEW_LAPACK", None)
        .includes(["include", "src", "kernels"])
        .files(sources);
    // Older systems are told apart at run time.
    if env::var_os("MACOSX_DEPLOYMENT_TARGET").is_none() {
        build.flag("-mmacosx-version-min=14.0");
    }
    build.compile("tsplash");
    for framework in ["Metal", "Foundation", "Accelerate", "AudioToolbox", "CoreFoundation"] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn find(directory: &Path, sources: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(directory).unwrap().map(|entry| entry.unwrap().path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            find(&path, sources);
        } else if path.extension().is_some_and(|e| e == "mm" || e == "cpp") && !path.ends_with("main.mm") {
            sources.push(path);
        }
    }
}
