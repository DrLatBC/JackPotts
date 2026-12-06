//! Stamps a hash of the kernel's sources into the module as `SOURCE_HASH`, so
//! Python can tell a stale build from a current one.
//!
//! The same hash is computed in Python by
//! `src/balatro_bot/domain/scoring/kernel_source.py`; the two must stay in step.

use std::fs;
use std::path::{Path, PathBuf};

fn hashed_name(name: &str) -> bool {
    name.ends_with(".rs") || name == "Cargo.toml" || name == "Cargo.lock" || name == "pyproject.toml"
}

fn skipped_dir(name: &str) -> bool {
    name == "target" || name.starts_with('.')
}

fn collect(dir: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) {
    for entry in fs::read_dir(dir).expect("read kernel source dir") {
        let entry = entry.expect("read kernel source entry");
        let name = entry.file_name().into_string().expect("non-UTF-8 kernel path");
        let path = entry.path();
        let child = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
        if path.is_dir() {
            if !skipped_dir(&name) {
                collect(&path, &child, out);
            }
        } else if hashed_name(&name) {
            out.push((child, path));
        }
    }
}

fn crc32(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn without_cr_before_lf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            continue;
        }
        out.push(b);
    }
    out
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("kernel/ dir").to_path_buf();
    let mut files = Vec::new();
    collect(&root, "", &mut files);
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    let mut crc = 0u32;
    for (rel, path) in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let text = fs::read(path).expect("read kernel source file");
        crc = crc32(crc, rel.as_bytes());
        crc = crc32(crc, b"\0");
        crc = crc32(crc, &without_cr_before_lf(&text));
        crc = crc32(crc, b"\0");
    }
    // A new source file appears inside one of these directories; cargo rescans them.
    for entry in fs::read_dir(&root).expect("read kernel dir") {
        let entry = entry.expect("read kernel dir entry");
        let name = entry.file_name().into_string().expect("non-UTF-8 kernel path");
        if entry.path().is_dir() && !skipped_dir(&name) {
            println!("cargo:rerun-if-changed={}", entry.path().display());
        }
    }
    println!("cargo:rustc-env=JACKPOTTS_KERNEL_SOURCE_HASH={crc:08x}");
}
