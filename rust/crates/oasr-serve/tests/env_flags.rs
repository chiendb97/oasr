// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Flags read from the environment.
//!
//! In a test binary of its own, and in one test: the environment belongs to
//! the process, so a variable set here would reach every command line another
//! test parsed at the same moment.

use oasr_serve::Cli;

const ARGV0: &str = "oasr-server";

fn parse(args: &[&str]) -> Cli {
    let mut argv = vec![ARGV0];
    argv.extend_from_slice(args);
    Cli::try_from_argv(argv).expect("the command line parses")
}

/// Set `vars` for the length of `body`, then put the environment back.
fn with_env<T>(vars: &[(&str, &str)], body: impl FnOnce() -> T) -> T {
    for (name, value) in vars {
        assert!(
            std::env::var_os(name).is_none(),
            "{name} is already set in the environment these tests run in"
        );
        std::env::set_var(name, value);
    }
    let out = body();
    for (name, _) in vars {
        std::env::remove_var(name);
    }
    out
}

#[test]
fn flags_are_read_from_the_environment_and_a_flag_wins() {
    // Nothing set: the defaults.
    let cli = parse(&[]);
    assert_eq!(cli.dtype, "bfloat16");
    assert!(cli.ckpt_dir.is_none());
    assert!(!cli.log_transcripts);

    // One of each kind of flag: a path, a string with a default, numbers, a
    // switch, an optional boolean, a comma-separated list.
    with_env(
        &[
            ("OASR_CKPT_DIR", "/models/whisper"),
            ("OASR_DTYPE", "float16"),
            ("OASR_MAX_BATCH_SIZE", "48"),
            ("OASR_GPU_MEMORY_UTILIZATION", "0.8"),
            ("OASR_REQUEST_TIMEOUT_SECS", "30"),
            ("OASR_LOG_TRANSCRIPTS", "true"),
            ("OASR_LONG_FORM", "false"),
            ("OASR_USE_CTC_CUDA_GRAPHS", "false"),
            ("OASR_PREFERRED_BATCH_SIZES", "8,16,32"),
            ("OASR_OFFLINE_GRAPH_CAPTURE", "lazy"),
        ],
        || {
            let cli = parse(&[]);
            assert_eq!(
                cli.ckpt_dir.as_deref(),
                Some(std::path::Path::new("/models/whisper"))
            );
            assert_eq!(cli.dtype, "float16");
            assert_eq!(cli.max_batch_size, Some(48));
            assert_eq!(cli.gpu_memory_utilization, Some(0.8));
            assert_eq!(cli.request_timeout_secs, 30);
            assert!(cli.log_transcripts);
            assert_eq!(cli.long_form, Some(false));
            assert_eq!(cli.use_ctc_cuda_graphs, Some(false));
            assert_eq!(cli.preferred_batch_sizes, Some(vec![8, 16, 32]));
            assert_eq!(cli.offline_graph_capture.as_deref(), Some("lazy"));

            // The engine configuration is built from them like from flags.
            let config: serde_json::Value =
                serde_json::from_str(&cli.build_engine_config_json().unwrap()).unwrap();
            assert_eq!(config["ckpt_dir"], "/models/whisper");
            assert_eq!(config["dtype"], "float16");
            assert_eq!(config["max_batch_size"], 48);
            assert_eq!(config["long_form"], false);

            // A flag on the command line wins over its variable.
            let cli = parse(&[
                "--dtype",
                "bfloat16",
                "--max-batch-size",
                "4",
                "--long-form",
            ]);
            assert_eq!(cli.dtype, "bfloat16");
            assert_eq!(cli.max_batch_size, Some(4));
            assert_eq!(cli.long_form, Some(true));
            // ... and the others still come from the environment.
            assert_eq!(cli.request_timeout_secs, 30);
        },
    );

    // A switch is off for the usual spellings of "no".
    for off in ["false", "0", "no", "off"] {
        with_env(&[("OASR_LOG_TRANSCRIPTS", off)], || {
            assert!(!parse(&[]).log_transcripts, "OASR_LOG_TRANSCRIPTS={off}");
        });
    }

    // A flag that may be repeated takes several values from its variable.
    with_env(
        &[
            (
                "OASR_DECODE_OPTION",
                "beam_size=8,suppress=1,2,blank_penalty=0.5",
            ),
            ("OASR_VAD_MODE", "segment"),
            ("OASR_VAD_OPTION", "min_silence_ms=300,threshold=0.6"),
            ("OASR_QUANTIZATION_OPTION", "kv_cache=fp8_e4m3"),
            ("OASR_SERVED_MODEL_NAME", "whisper,large-v3"),
            (
                "OASR_CORS_ALLOW_ORIGIN",
                "https://a.example, https://b.example",
            ),
        ],
        || {
            let cli = parse(&["--ckpt-dir", "/m"]);
            assert_eq!(
                cli.decode_option,
                ["beam_size=8", "suppress=1,2", "blank_penalty=0.5"]
            );
            assert_eq!(cli.vad_option, ["min_silence_ms=300", "threshold=0.6"]);
            assert_eq!(cli.quantization_option, ["kv_cache=fp8_e4m3"]);
            assert_eq!(cli.served_model_name, ["whisper", "large-v3"]);
            assert_eq!(
                cli.cors_allow_origin,
                ["https://a.example", "https://b.example"]
            );
            let config: serde_json::Value =
                serde_json::from_str(&cli.build_engine_config_json().unwrap()).unwrap();
            assert_eq!(config["decode_options"]["suppress"], "1,2");
            assert_eq!(config["vad"]["threshold"], "0.6");

            // On the command line a repeated flag replaces the variable, and
            // nothing given there is split.
            let cli = parse(&[
                "--decode-option",
                "prompt=a,b=c",
                "--served-model-name",
                "x,y",
            ]);
            assert_eq!(cli.decode_option, ["prompt=a,b=c"]);
            assert_eq!(cli.served_model_name, ["x,y"]);
        },
    );

    // Replica sets: several in one variable, parted by `;`, and what the
    // command line itself gave is on record for them to be checked against.
    with_env(
        &[
            (
                "OASR_REPLICA_SET",
                "gpus=0,1 service-mode=offline; gpus=2 service-mode=streaming",
            ),
            ("OASR_DTYPE", "float16"),
        ],
        || {
            let cli = parse(&["--ckpt-dir", "/m", "--max-batch-size=8"]);
            assert_eq!(
                cli.replica_set,
                [
                    "gpus=0,1 service-mode=offline",
                    "gpus=2 service-mode=streaming"
                ]
            );
            assert!(cli.launches_replicas());
            // `dtype` came from a variable, which a set may override.
            let mut given = cli.command_line_flags.clone();
            given.sort();
            assert_eq!(given, ["ckpt_dir", "max_batch_size"]);
        },
    );

    // A value the flag would refuse is refused from the variable too, and the
    // message names the variable.
    with_env(&[("OASR_MAX_BATCH_SIZE", "many")], || {
        let err = Cli::try_from_argv([ARGV0]).unwrap_err().to_string();
        assert!(
            err.contains("OASR_MAX_BATCH_SIZE") || err.contains("--max-batch-size"),
            "{err}"
        );
        assert!(err.contains("many"), "{err}");
    });

    // The API key never appears in `--help`, whichever way it was given.
    with_env(&[("OASR_API_KEY", "s3cret-value")], || {
        let help = Cli::try_from_argv([ARGV0, "--help"])
            .unwrap_err()
            .to_string();
        assert!(help.contains("OASR_API_KEY"));
        assert!(!help.contains("s3cret-value"));
    });
}
