use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../wife_icon.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let icon_path = manifest_dir.join("..").join("..").join("wife_icon.ico");
    if !icon_path.is_file() {
        println!(
            "cargo:warning=wife_icon.ico not found at {}, skipping exe icon embedding",
            icon_path.display()
        );
        return;
    }

    let Some(rc_exe) = find_rc_exe() else {
        println!("cargo:warning=rc.exe not found in PATH or Windows Kits, skipping exe icon embedding");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let staged_icon = out_dir.join("wife_icon.ico");
    let rc_file = out_dir.join("wife_icon.rc");
    let res_file = out_dir.join("wife_icon.res");

    fs::copy(&icon_path, &staged_icon).expect("copy wife_icon.ico to OUT_DIR");
    fs::write(&rc_file, "1 ICON \"wife_icon.ico\"\n").expect("write wife_icon.rc");

    let output = Command::new(&rc_exe)
        .current_dir(&out_dir)
        .arg("/nologo")
        .arg("/fo")
        .arg("wife_icon.res")
        .arg("wife_icon.rc")
        .output()
        .expect("invoke rc.exe");

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "rc.exe failed (status {}):\nstdout: {}\nstderr: {}",
            output.status, stdout, stderr
        );
    }

    println!("cargo:rustc-link-arg={}", res_file.display());
}

fn find_rc_exe() -> Option<PathBuf> {
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };

    // 1. Check PATH directly
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    // 2. Check WindowsSdkDir (+ optional WindowsSDKVersion)
    if let Ok(sdk_dir) = env::var("WindowsSdkDir") {
        let bin_root = PathBuf::from(&sdk_dir).join("bin");
        if let Ok(sdk_ver) = env::var("WindowsSDKVersion") {
            let ver = sdk_ver.trim_end_matches(['\\', '/']);
            let candidate = bin_root.join(ver).join(arch).join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        if let Some(found) = scan_kit_bin_dir(&bin_root, arch) {
            return Some(found);
        }
    }

    // 3. Scan Windows Kits 10 under ProgramFiles(x86) / ProgramFiles env vars (newest SDK version first)
    for var in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(base) = env::var(var) {
            let root = PathBuf::from(base).join("Windows Kits").join("10").join("bin");
            if let Some(found) = scan_kit_bin_dir(&root, arch) {
                return Some(found);
            }
        }
    }

    None
}

fn scan_kit_bin_dir(root: &Path, arch: &str) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }
    let mut versions: Vec<PathBuf> = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    versions.reverse();

    for ver_dir in versions {
        for a in [arch, "x64", "x86"] {
            let candidate = ver_dir.join(a).join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let direct = root.join(arch).join("rc.exe");
    direct.is_file().then_some(direct)
}
