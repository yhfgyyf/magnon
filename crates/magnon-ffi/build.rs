//! Build script linking Rust `magnon-ffi` against C++20/CUDA `libmagnon_engine.so`.

use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let build_dir = env::var("MAGNON_ENGINE_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo_root.join("build"));

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=dylib=magnon_engine");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", build_dir.display());
    println!("cargo:rerun-if-env-changed=MAGNON_ENGINE_BUILD_DIR");
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("engine/include/magnon/c_api.h").display()
    );
}
