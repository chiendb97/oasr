// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! Entry point for `oasr-server`.
//!
//! Hosts one in-process Python `ASREngine` (via PyO3) and serves it over
//! HTTP + gRPC.  With `--gpus` it starts one replica of itself per GPU instead
//! and routes to them from its own ports.
//!
//! All serving logic lives in the `oasr-serve` crate, shared with the
//! `oasr._core` extension module; this binary just parses the CLI and embeds
//! Python (`pyo3/auto-initialize`, pulled in via the `oasr-engine-client`
//! dependency below).

use anyhow::Result;
use oasr_serve::{Cli, SelfCommand};

fn main() -> Result<()> {
    let argv: Vec<std::ffi::OsString> = std::env::args_os().collect();
    // `--help`, `--version` and a parse error print and end the process.
    let cli = Cli::try_from_argv(&argv).unwrap_or_else(|e| e.exit());
    oasr_serve::run(cli, argv, SelfCommand::current_exe()?)
}
