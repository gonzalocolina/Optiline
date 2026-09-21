//! Dual-perspective net. Layer widths started as Stockfish 18 *small*
//! (phones / WASM): L1=128, L2=16, L3=32, 8 material buckets.
//! Stockfish 19 retired that secondary net (SFNNv16 is a single L1=1024,
//! L2=32, L3=32). Keep this 128-wide graph so gen0.bin / NSCEPER1 stay valid;
//! do not grow to SF19's big net until a 128-wide net wins.
//! SF18 small was (22528, 128, 15, 32, 1); we use 16 not 15 so L2 is SIMD.
//! Copy to third_party/bullet/examples/nsce.rs via tools/setup_bullet.sh.

use bullet_lib::{
    game::{inputs::Chess768, outputs::MaterialCount},
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};
use std::path::{Path, PathBuf};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn latest_checkpoint(dir: &Path) -> Option<(usize, PathBuf)> {
    let mut best: Option<(usize, PathBuf)> = None;
    let rd = std::fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        let Some(num) = name.strip_prefix("nsce-") else { continue };
        let Ok(n) = num.parse::<usize>() else { continue };
        if !path.join("optimiser_state").exists() {
            continue;
        }
        if best.as_ref().map(|(m, _)| *m).unwrap_or(0) < n {
            best = Some((n, path));
        }
    }
    best
}

fn main() {
    // Historical SF18-small widths (128, 15, 32, 1). SF19 no longer ships this.
    let l1 = 128;
    let l2 = 16;
    let l3 = 32;
    let dataset_path = std::env::var("NSCE_DATASET")
        .unwrap_or_else(|_| "../../train/data/gen0.bin".to_string());
    let smoke = std::env::var("NSCE_SMOKE").is_ok();
    let initial_lr = 0.001;
    let final_lr = 0.001 * 0.3f32.powi(5);
    let batch_size = env_usize("NSCE_BATCH", 8_192);
    let batches_per_superbatch = env_usize("NSCE_BATCHES", if smoke { 2 } else { 12_208 });
    let superbatches = env_usize("NSCE_SUPERBATCHES", if smoke { 1 } else { 320 });
    let loader_threads = env_usize("NSCE_THREADS", if smoke { 2 } else { 8 });
    let batch_queue_size = env_usize("NSCE_QUEUE", if smoke { 2 } else { 64 });
    // Result-weight 0: the 768 mix that won used rw0. λ=0.75 on this 5000-node
    // self-play file collapsed to per-bucket constants (gen0 −475 Elo).
    let wdl_proportion = env_f32("NSCE_WDL", 0.0);
    println!("wdl_proportion={wdl_proportion}");
    const NUM_OUTPUT_BUCKETS: usize = 8;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 64),
            SavedFormat::id("l2w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l2b").round().quantise::<i16>(255 * 64),
            SavedFormat::id("l3w").round().quantise::<i16>(64).transpose(),
            SavedFormat::id("l3b").round().quantise::<i16>(255 * 64),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // Graph from bullet progression/4_multi_layer.rs, Chess768, no king buckets.
            // Pairwise CReLU compresses each 128-d acc to 64, concat → 128 into L2.
            let l0 = builder.new_affine("l0", 768, l1);
            let aff1 = builder.new_affine("l1", l1, NUM_OUTPUT_BUCKETS * l2);
            let aff2 = builder.new_affine("l2", l2, NUM_OUTPUT_BUCKETS * l3);
            let aff3 = builder.new_affine("l3", l3, NUM_OUTPUT_BUCKETS);
            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, l1 / 2) * ft(stm_inputs, l1 / 2, l1);
            let ntm_hidden = ft(ntm_inputs, 0, l1 / 2) * ft(ntm_inputs, l1 / 2, l1);
            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = aff1.forward(hl1).select(output_buckets).screlu();
            let hl3 = aff2.forward(hl2).select(output_buckets).screlu();
            aff3.forward(hl3).select(output_buckets)
        });

    let output_directory = std::env::var("NSCE_CHECKPOINT_DIR").unwrap_or_else(|_| {
        if smoke {
            "../../tmp/bullet_smoke".to_string()
        } else {
            "../../train/bullet_checkpoints".to_string()
        }
    });
    std::fs::create_dir_all(&output_directory).ok();

    let resume = std::env::var("NSCE_RESUME").ok().as_deref() != Some("0");
    let mut start_superbatch = env_usize("NSCE_START", 1);
    if resume && start_superbatch == 1 {
        if let Some((n, path)) = latest_checkpoint(Path::new(&output_directory)) {
            println!("resume checkpoint {} (superbatch {})", path.display(), n);
            trainer.load_from_checkpoint(path.to_str().expect("checkpoint path"));
            start_superbatch = n + 1;
        }
    } else if start_superbatch > 1 {
        let path = format!("{output_directory}/nsce-{}", start_superbatch - 1);
        println!("resume checkpoint {path}");
        trainer.load_from_checkpoint(&path);
    }
    if start_superbatch > superbatches {
        println!("already trained through superbatch {superbatches}; skip");
        return;
    }

    let schedule = TrainingSchedule {
        net_id: "nsce".to_string(),
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_proportion },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate: if smoke { 1 } else { 10 },
    };

    let settings = LocalSettings {
        threads: loader_threads,
        test_set: None,
        output_directory: output_directory.as_str(),
        batch_queue_size,
    };
    let dataloader = DirectSequentialDataLoader::new(&[dataset_path.as_str()]);
    trainer.run(&schedule, &settings, &dataloader);
}
