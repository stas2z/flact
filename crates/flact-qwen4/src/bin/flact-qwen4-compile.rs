//! `flact-qwen4-compile`: Fast Multi-Threaded `Qwen4-35B-A3B` GGUF -> `.fqbb`/`.fqe` Compiler!

use flact_qwen4::compile::{
    compile_qwen4_backbone, compile_qwen4_from_gguf, DEFAULT_Q4_EXPERTS_PER_LAYER,
    QWEN4_SHORTLIST_K,
};
use flact_qwen4::gguf::SplitGguf;
use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut gguf1 = PathBuf::from(
        env::var("FLACT_QWEN4_GGUF1")
            .unwrap_or_else(|_| "./Qwen4-35B-A3B-00001-of-00002.gguf".to_string()),
    );
    let mut gguf2 = PathBuf::from(
        env::var("FLACT_QWEN4_GGUF2")
            .unwrap_or_else(|_| "./Qwen4-35B-A3B-00002-of-00002.gguf".to_string()),
    );
    let mut mtp_gguf: Option<PathBuf> = env::var("FLACT_QWEN4_MTP_GGUF")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut out_dir = PathBuf::from(
        env::var("FLACT_QWEN4_DATA_DIR").unwrap_or_else(|_| "./qwen4-compiled".to_string()),
    );
    let mut n_q4 = DEFAULT_Q4_EXPERTS_PER_LAYER; // 48 hot Q4 experts/layer
    let mut n_threads = 8usize;
    let mut backbone_only = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf1" => { i += 1; gguf1 = PathBuf::from(&args[i]); }
            "--gguf2" => { i += 1; gguf2 = PathBuf::from(&args[i]); }
            "--mtp-gguf" => { i += 1; mtp_gguf = Some(PathBuf::from(&args[i])); }
            "--out-dir" => { i += 1; out_dir = PathBuf::from(&args[i]); }
            "--n-q4" => { i += 1; n_q4 = args[i].parse().unwrap_or(n_q4); }
            "--threads" => { i += 1; n_threads = args[i].parse().unwrap_or(n_threads); }
            "--backbone-only" => { backbone_only = true; }
            _ => {}
        }
        i += 1;
    }

    let mut paths: Vec<&Path> = vec![gguf1.as_path()];
    if gguf2.exists() && gguf2.as_path() != gguf1.as_path() {
        paths.push(gguf2.as_path());
    }
    if let Some(ref mtp) = mtp_gguf {
        if !mtp.exists() {
            eprintln!("ERROR: --mtp-gguf not found: {:?}", mtp);
            std::process::exit(2);
        }
        if mtp.as_path() != gguf1.as_path() && mtp.as_path() != gguf2.as_path() {
            paths.push(mtp.as_path());
        }
    }

    if backbone_only {
        let backbone_path = out_dir.join("qwen4_backbone.fqbb");
        println!("================================================================================");
        println!("  FLACT-QWEN4-COMPILE (--backbone-only): Qwen4-35B-A3B Q4_G32 + Q8_G32 Backbone");
        println!("  Output: {:?} | Threads={}", backbone_path, n_threads);
        println!("================================================================================");

        let t0 = Instant::now();
        let gguf = SplitGguf::open(&paths).expect("SplitGguf::open failed");
        let (hdr, n_quant, n_f32) = compile_qwen4_backbone(
            &gguf,
            &backbone_path,
            true,
            QWEN4_SHORTLIST_K,
            n_threads,
        )
        .expect("compile_qwen4_backbone failed");
        println!(
            "\n[DONE] Backbone compiled in {:.1}s | size={:.2} GB | quant={} f32={} | shortlist={}",
            t0.elapsed().as_secs_f64(),
            hdr.total_bytes as f64 / 1e9,
            n_quant,
            n_f32,
            hdr.shortlist_size,
        );
        return;
    }

    println!("================================================================================");
    println!("  FLACT-QWEN4-COMPILE: Qwen4-35B-A3B (40L + L40 MTP, H=2048, I=512, E=256)");
    println!("  Output: {:?} | Q4/layer={} | Threads={}", out_dir, n_q4, n_threads);
    println!("================================================================================");

    let stats = compile_qwen4_from_gguf(&paths, &out_dir, n_q4, n_threads)
        .expect("compile_qwen4_from_gguf failed");
    println!(
        "\n[DONE] Qwen4-35B-A3B compiled in {:.1}s | backbone={:.2} GB | {} layers={:.2} GB | total={:.2} GB",
        stats.elapsed_secs,
        stats.backbone_bytes as f64 / 1e9,
        stats.layers_compiled + stats.layers_skipped,
        stats.total_fqe_bytes as f64 / 1e9,
        (stats.backbone_bytes + stats.total_fqe_bytes) as f64 / 1e9
    );
}
