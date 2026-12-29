fn main() {
    println!("cargo:rustc-check-cfg=cfg(cpu_only)");
    if std::env::var("DEP_WIFE_INFER_CPU_ONLY").expect("wife-infer backend") == "true" {
        println!("cargo:rustc-cfg=cpu_only");
    }
}
