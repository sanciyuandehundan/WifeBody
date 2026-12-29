use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_cuda_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("CUDA_PATH") {
        let pb = PathBuf::from(p);
        if pb.join("bin").join("nvcc.exe").exists() {
            return Some(pb);
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            if dir.join("nvcc.exe").is_file() {
                if let Some(parent) = dir.parent() {
                    if parent.join("include").is_dir() {
                        return Some(parent.to_path_buf());
                    }
                }
            }
        }
    }
    let mut roots = Vec::new();
    for var in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Ok(base) = env::var(var) {
            roots.push(
                PathBuf::from(base)
                    .join("NVIDIA GPU Computing Toolkit")
                    .join("CUDA"),
            );
        }
    }
    for toolkit_root in roots {
        if let Ok(entries) = std::fs::read_dir(&toolkit_root) {
            let mut versions: Vec<_> = entries.filter_map(|e| e.ok()).collect();
            versions.sort_by_key(|e| e.file_name());
            while let Some(latest) = versions.pop() {
                let pb = latest.path();
                if pb.join("bin").join("nvcc.exe").exists() {
                    return Some(pb);
                }
            }
        }
    }
    None
}

fn find_vcvars64() -> Option<PathBuf> {
    if let Ok(v) = env::var("WIFE_VCVARS64") {
        let pb = PathBuf::from(v);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut vswhere_candidates = Vec::new();
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let cand = dir.join("vswhere.exe");
            if cand.is_file() {
                vswhere_candidates.push(cand);
            }
        }
    }
    for var in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(base) = env::var(var) {
            vswhere_candidates.push(
                PathBuf::from(base)
                    .join("Microsoft Visual Studio")
                    .join("Installer")
                    .join("vswhere.exe"),
            );
        }
    }
    for vswhere in vswhere_candidates {
        if !vswhere.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
        {
            if out.status.success() {
                let install = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !install.is_empty() {
                    let cand = PathBuf::from(install)
                        .join("VC")
                        .join("Auxiliary")
                        .join("Build")
                        .join("vcvars64.bat");
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

fn cuda_arch_flags() -> Vec<String> {
    let arches: Vec<u32> = if let Ok(raw) = env::var("WIFE_CUDA_ARCHS") {
        let mut parsed: Vec<u32> = raw
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|a| a.strip_prefix("sm_").unwrap_or(a).parse::<u32>().ok())
            .collect();
        parsed.sort_unstable();
        parsed.dedup();
        if !parsed.is_empty() {
            parsed
        } else {
            vec![86, 89, 120]
        }
    } else {
        vec![86, 89, 120]
    };
    let mut flags: Vec<String> = arches
        .iter()
        .map(|n| format!("-gencode=arch=compute_{n},code=sm_{n}"))
        .collect();
    if let Some(&highest) = arches.last() {
        flags.push(format!("-gencode=arch=compute_{highest},code=compute_{highest}"));
    }
    flags
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cpu_only)");
    println!("cargo:rerun-if-env-changed=CUDA_VISIBLE_DEVICES");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ProgramFiles");
    println!("cargo:rerun-if-env-changed=ProgramFiles(x86)");
    println!("cargo:rerun-if-env-changed=WIFE_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=WIFE_VCVARS64");
    println!("cargo:rerun-if-env-changed=WIFE_INFER_CPU_ONLY");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda/qwen4_common.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_projection.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_decode_group.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_text_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_text_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/qwen4_moe_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_moe_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/qwen4_vision_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_vision_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/qwen4_dma_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_dma_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/qwen4_tc_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_tc_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/qwen4_arch7_kernels.cuh");
    println!("cargo:rerun-if-changed=cuda/qwen4_arch7_kernels.cu");

    let forced_cpu = cfg!(feature = "cpu_only")
        || env::var("CARGO_FEATURE_CPU_ONLY").is_ok()
        || env::var("WIFE_INFER_CPU_ONLY").as_deref() == Ok("1")
        || env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("-1");

    let cuda_path = if forced_cpu { None } else { find_cuda_path() };
    // Propagate the actual compiler decision, including implicit CUDA discovery.
    println!("cargo:cpu_only={}", cuda_path.is_none());
    let Some(cuda_path) = cuda_path else {
        println!("cargo:rustc-cfg=cpu_only");
        if !forced_cpu { println!("cargo:warning=CUDA unavailable, building wife-infer in cpu_only mode"); }
        return;
    };

    let nvcc = cuda_path.join("bin").join("nvcc.exe");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let vcvars = find_vcvars64();
    let arch_flags = cuda_arch_flags().join(" ");

    let sources = [
        ("cuda/qwen4_text_kernels.cu", "qwen4_text_kernels.obj"),
        ("cuda/qwen4_moe_kernels.cu", "qwen4_moe_kernels.obj"),
        ("cuda/qwen4_vision_kernels.cu", "qwen4_vision_kernels.obj"),
        ("cuda/qwen4_dma_kernels.cu", "qwen4_dma_kernels.obj"),
        ("cuda/qwen4_tc_kernels.cu", "qwen4_tc_kernels.obj"),
        ("cuda/qwen4_arch7_kernels.cu", "qwen4_arch7_kernels.obj"),
    ];

    // NVCC emits absolute paths in generated C++ line directives. Compile
    // from Cargo's output directory so a Unicode checkout cannot corrupt
    // the directives when the host compiler uses a different code page.
    let staged = out_dir.join("cuda");
    std::fs::create_dir_all(&staged).expect("create CUDA build directory");
    for entry in std::fs::read_dir("cuda").expect("read CUDA sources") {
        let file = entry.expect("read CUDA directory entry");
        if matches!(file.path().extension().and_then(|s| s.to_str()), Some("cu" | "cuh")) {
            std::fs::copy(file.path(), staged.join(file.file_name())).expect("stage CUDA source");
        }
    }

    let mut objects = Vec::with_capacity(sources.len());
    for (src, obj_name) in sources {
        let obj = out_dir.join(obj_name);
        let status = if let Some(ref vc) = vcvars {
            let wrap = out_dir.join("nvcc_wrap.cmd");
            let script = format!(
                "@echo off\r\ncall \"{}\" >nul || exit /b 1\r\n\"{}\" -c {} -O3 -std=c++17 -Xcompiler \"/MD /EHsc /O2 /utf-8\" -I cuda -I \"{}\" \"{}\" -o \"{}\"\r\n",
                vc.display(),
                nvcc.display(),
                arch_flags,
                cuda_path.join("include").display(),
                src,
                obj.display()
            );
            std::fs::write(&wrap, script).expect("failed to write nvcc_wrap.cmd");
            Command::new("cmd")
                .current_dir(&out_dir)
                .args(["/d", "/c"])
                .arg(&wrap)
                .status()
                .unwrap_or_else(|e| panic!("failed to launch nvcc via vcvars for {src}: {e}"))
        } else {
            let mut cmd = Command::new(&nvcc);
            cmd.current_dir(&out_dir).arg("-c");
            for flag in cuda_arch_flags() {
                cmd.arg(flag);
            }
            cmd.arg("-O3")
                .arg("-std=c++17")
                .arg("-Xcompiler")
                .arg("/MD /EHsc /O2 /utf-8")
                .arg("-I")
                .arg("cuda")
                .arg(format!("-I{}", cuda_path.join("include").display()))
                .arg(src)
                .arg("-o")
                .arg(&obj);
            cmd.status()
                .unwrap_or_else(|e| panic!("failed to launch nvcc for {src}: {e}"))
        };
        assert!(
            status.success(),
            "nvcc compilation of {src} failed with {status}"
        );
        objects.push(obj);
    }

    let mut build = cc::Build::new();
    for obj in &objects {
        build.object(obj);
    }
    build.compile("qwen4_kernels");

    let cuda_lib = cuda_path.join("lib").join("x64");
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cuda");
}
