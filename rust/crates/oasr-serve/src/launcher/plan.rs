// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! What the launcher starts: the replicas, their devices, and their argv.

use std::collections::HashSet;
use std::ffi::OsString;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// The mode a replica serves in, which decides the requests it is sent: an
/// offline engine answers uploads, a streaming one sessions and streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Offline,
    Streaming,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Offline => "offline",
            Mode::Streaming => "streaming",
        }
    }
}

impl std::str::FromStr for Mode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "offline" => Ok(Mode::Offline),
            "streaming" => Ok(Mode::Streaming),
            other => Err(format!("{other:?} is not `offline` or `streaming`")),
        }
    }
}

/// One replica process the launcher keeps running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaSpec {
    /// Position in the launcher's replica list: the `replica` label.
    pub index: usize,
    /// What the replica's `CUDA_VISIBLE_DEVICES` is set to: the physical
    /// device (an ordinal or a UUID), and its `gpu` label.
    pub device: String,
    /// Its place among the replicas on its device, 0 first: the order they
    /// are first started in ([`rank_by_device`]).
    pub device_rank: usize,
    /// The `--replica-set` it belongs to; 0 when there are none.
    pub set: usize,
    /// Its set's flags, as the variables the replica reads them from.
    pub env: Vec<(String, String)>,
    /// The mode its set names, when it names one.  What the replica reports
    /// once it is up is the authority; this is what the router assumes until
    /// then, so a mixed set of replicas is routed as one from the first request.
    pub declared_mode: Option<Mode>,
}

impl ReplicaSpec {
    /// A replica of no set: started with the launcher's own flags alone.
    pub fn on(index: usize, device: impl Into<String>) -> Self {
        Self {
            index,
            device: device.into(),
            device_rank: 0,
            set: 0,
            env: Vec::new(),
            declared_mode: None,
        }
    }
}

/// The replicas for `--gpus` and `--processes-per-gpu`, GPU-major.
///
/// `gpus` is read the way CUDA would read a device ordinal in this process:
/// through `visible` (this process's `CUDA_VISIBLE_DEVICES`) when that is set,
/// so `--gpus 0` under `CUDA_VISIBLE_DEVICES=2,3` is device `2`.  `count_gpus`
/// says how many devices there are when nothing is visible-restricted; it is
/// asked only for `all`, and for range checking when it can answer.
pub fn plan_replicas(
    gpus: Option<&str>,
    per_gpu: u32,
    visible: Option<&str>,
    count_gpus: impl FnOnce() -> Result<usize>,
) -> Result<Vec<ReplicaSpec>> {
    // CUDA stops reading the list at its first empty entry; so do we.
    let visible: Option<Vec<String>> = visible.map(|v| {
        v.split(',')
            .map(str::trim)
            .take_while(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    });
    if let Some(v) = &visible {
        if v.is_empty() {
            bail!("CUDA_VISIBLE_DEVICES is set but names no device; there is no GPU to launch on");
        }
    }
    let available = || -> Result<usize> {
        match &visible {
            Some(v) => Ok(v.len()),
            None => count_gpus(),
        }
    };

    let spec = gpus.unwrap_or("0").trim();
    let ordinals: Vec<usize> = if spec.eq_ignore_ascii_case("all") {
        let n = available().context("count the GPUs for --gpus all")?;
        if n == 0 {
            bail!("--gpus all: no GPU found");
        }
        (0..n).collect()
    } else {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for tok in spec.split(',').map(str::trim) {
            let i: usize = tok.parse().with_context(|| {
                format!("--gpus: {tok:?} is not a device ordinal (expected e.g. `0,1` or `all`)")
            })?;
            if !seen.insert(i) {
                bail!("--gpus lists device {i} twice; use --processes-per-gpu for several replicas on one GPU");
            }
            out.push(i);
        }
        // Checked when the count is known; otherwise a replica on a missing
        // device fails its start, and says so.
        if let Ok(n) = available() {
            if let Some(&bad) = out.iter().find(|&&i| i >= n) {
                bail!("--gpus: device {bad} does not exist; {n} visible");
            }
        }
        out
    };

    let mut replicas = Vec::with_capacity(ordinals.len() * per_gpu as usize);
    for &ordinal in &ordinals {
        let device = match &visible {
            Some(v) => v[ordinal].clone(),
            None => ordinal.to_string(),
        };
        for _ in 0..per_gpu {
            replicas.push(ReplicaSpec::on(replicas.len(), device.clone()));
        }
    }
    Ok(replicas)
}

/// Number each replica among those sharing its device, in replica order.
///
/// Replicas on one GPU start one after another, each sizing its pools from the
/// memory then free, so the order decides who gets what.  With sets that
/// differ it has to be the order they were written in, not whichever
/// supervisor task ran first.
pub fn rank_by_device(replicas: &mut [ReplicaSpec]) {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for replica in replicas {
        let rank = seen.entry(replica.device.clone()).or_insert(0);
        replica.device_rank = *rank;
        *rank += 1;
    }
}

/// The number of GPUs `nvidia-smi` lists (MIG instances are listed indented
/// under their GPU and are not counted).
pub fn count_gpus_with_nvidia_smi() -> Result<usize> {
    let out = std::process::Command::new("nvidia-smi")
        .arg("--list-gpus")
        .output()
        .context("run `nvidia-smi --list-gpus` (pass --gpus 0,1,... to skip it)")?;
    if !out.status.success() {
        bail!(
            "`nvidia-smi --list-gpus` failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("GPU "))
        .count())
}

/// Flags that belong to the launcher: a replica must not see them, or gets its
/// own value instead.
const LAUNCHER_FLAGS: &[&str] = &[
    "--gpus",
    "--processes-per-gpu",
    "--replica-set",
    "--http-bind",
    "--grpc-bind",
    "--report-bound-addrs",
];

/// The variables of the launcher's flags that a replica would otherwise
/// inherit, since every flag can also be set through the environment.  A
/// replica that read `OASR_GPUS` would be a launcher itself, and start replicas
/// of its own.  The two binds need no entry: a replica is given both on its
/// command line, which wins over the variable.
pub fn launcher_env() -> impl Iterator<Item = String> {
    ["--gpus", "--processes-per-gpu", "--replica-set"]
        .into_iter()
        .map(crate::config::env_name)
}

/// A replica's arguments: the launcher's own (`argv` less the program name)
/// without the launcher's flags, then a loopback bind on port 0 for both
/// listeners and the file to report the ports in.
///
/// Filtering the command line rather than re-rendering [`crate::Cli`] keeps
/// every other flag exactly as the operator wrote it, including the ones a
/// future change adds.
pub fn replica_args(argv: &[OsString], report_to: &std::path::Path) -> Vec<OsString> {
    let mut out = Vec::with_capacity(argv.len() + 6);
    // After `--` nothing is a flag, ours included, and ours must go before it.
    let mut tail: Vec<OsString> = Vec::new();
    let mut it = argv.iter().skip(1);
    while let Some(arg) = it.next() {
        if let Some(s) = arg.to_str() {
            if s == "--" {
                tail.push(arg.clone());
                tail.extend(it.cloned());
                break;
            }
            if LAUNCHER_FLAGS.contains(&s) {
                it.next(); // its value
                continue;
            }
            if LAUNCHER_FLAGS
                .iter()
                .any(|f| s.strip_prefix(f).is_some_and(|rest| rest.starts_with('=')))
            {
                continue;
            }
        }
        out.push(arg.clone());
    }
    for (flag, value) in [
        ("--http-bind", OsString::from("127.0.0.1:0")),
        ("--grpc-bind", OsString::from("127.0.0.1:0")),
        ("--report-bound-addrs", report_to.as_os_str().to_owned()),
    ] {
        out.push(flag.into());
        out.push(value);
    }
    out.extend(tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;
    use clap::Parser;

    fn no_count() -> Result<usize> {
        bail!("nvidia-smi absent")
    }

    fn devices(r: &[ReplicaSpec]) -> Vec<&str> {
        r.iter().map(|s| s.device.as_str()).collect()
    }

    #[test]
    fn ordinals_map_through_the_inherited_visible_list() {
        let r = plan_replicas(Some("1,0"), 1, Some("4,GPU-abc"), no_count).unwrap();
        assert_eq!(devices(&r), ["GPU-abc", "4"]);
        assert_eq!(r.iter().map(|s| s.index).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn all_is_every_visible_device_or_every_counted_one() {
        let r = plan_replicas(Some("all"), 1, Some("2,3"), no_count).unwrap();
        assert_eq!(devices(&r), ["2", "3"]);
        let r = plan_replicas(Some("ALL"), 1, None, || Ok(3)).unwrap();
        assert_eq!(devices(&r), ["0", "1", "2"]);
        assert!(plan_replicas(Some("all"), 1, None, no_count).is_err());
        assert!(plan_replicas(Some("all"), 1, None, || Ok(0)).is_err());
    }

    #[test]
    fn processes_per_gpu_repeats_each_device_gpu_major() {
        let r = plan_replicas(Some("0,1"), 2, None, || Ok(2)).unwrap();
        assert_eq!(devices(&r), ["0", "0", "1", "1"]);
        // Without --gpus: the first visible device, as the plain server uses.
        let r = plan_replicas(None, 3, Some("5"), no_count).unwrap();
        assert_eq!(devices(&r), ["5", "5", "5"]);
    }

    #[test]
    fn a_bad_list_is_refused_before_anything_starts() {
        assert!(plan_replicas(Some("0,0"), 1, None, || Ok(2)).is_err());
        assert!(plan_replicas(Some("0,x"), 1, None, || Ok(2)).is_err());
        assert!(plan_replicas(Some("2"), 1, None, || Ok(2)).is_err());
        assert!(plan_replicas(Some("1"), 1, Some("7"), no_count).is_err());
        assert!(plan_replicas(Some("0"), 1, Some(""), no_count).is_err());
        // An unknown count does not block an explicit list.
        assert_eq!(
            devices(&plan_replicas(Some("3"), 1, None, no_count).unwrap()),
            ["3"]
        );
        // CUDA reads up to the first empty entry.
        assert!(plan_replicas(Some("1"), 1, Some("0,,1"), no_count).is_err());
    }

    fn os(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn replica_args_drop_the_launcher_flags_in_both_spellings() {
        let argv = os(&[
            "oasr-server",
            "--gpus",
            "0,1",
            "--ckpt-dir",
            "/m",
            "--processes-per-gpu=2",
            "--http-bind=0.0.0.0:80",
            "--grpc-bind",
            "0.0.0.0:9",
            "--max-batch-size",
            "64",
        ]);
        let got = replica_args(&argv, std::path::Path::new("/tmp/r0.json"));
        assert_eq!(
            got,
            os(&[
                "--ckpt-dir",
                "/m",
                "--max-batch-size",
                "64",
                "--http-bind",
                "127.0.0.1:0",
                "--grpc-bind",
                "127.0.0.1:0",
                "--report-bound-addrs",
                "/tmp/r0.json",
            ])
        );
        // What a replica receives parses, binds the loopback, and is not a
        // launcher -- the recursion guard in `run` depends on that.
        let mut child = os(&["oasr-server"]);
        child.extend(got);
        let cli = Cli::try_parse_from(&child).expect("replica argv parses");
        assert!(!cli.launches_replicas());
        assert_eq!(cli.http_bind, "127.0.0.1:0".parse().unwrap());
        assert_eq!(cli.max_batch_size, Some(64));
    }

    #[test]
    fn replicas_are_ranked_among_those_on_their_device() {
        let mut replicas: Vec<ReplicaSpec> = ["0", "1", "0", "0", "1"]
            .into_iter()
            .enumerate()
            .map(|(i, device)| ReplicaSpec::on(i, device))
            .collect();
        rank_by_device(&mut replicas);
        let ranks: Vec<usize> = replicas.iter().map(|r| r.device_rank).collect();
        assert_eq!(ranks, [0, 0, 1, 2, 1]);
    }

    #[test]
    fn a_replica_is_not_given_the_sets() {
        let argv = os(&[
            "oasr-server",
            "--replica-set",
            "gpus=0 service-mode=offline",
            "--replica-set=gpus=1 service-mode=streaming",
            "--dtype",
            "float16",
        ]);
        let args = replica_args(&argv, std::path::Path::new("/run/r.json"));
        assert!(!args
            .iter()
            .any(|a| a.to_string_lossy().contains("replica-set")));
        assert!(!args
            .iter()
            .any(|a| a.to_string_lossy().contains("service-mode")));
        assert_eq!(args[..2], os(&["--dtype", "float16"])[..]);
        assert!(launcher_env().any(|name| name == "OASR_REPLICA_SET"));
    }

    #[test]
    fn a_mode_is_one_of_two_words() {
        assert_eq!("offline".parse::<Mode>(), Ok(Mode::Offline));
        assert_eq!("streaming".parse::<Mode>(), Ok(Mode::Streaming));
        assert!("auto".parse::<Mode>().is_err());
        assert_eq!(
            serde_json::to_string(&Mode::Streaming).unwrap(),
            "\"streaming\""
        );
    }

    #[test]
    fn a_flag_that_only_starts_like_ours_is_kept() {
        let argv = os(&[
            "oasr-server",
            "--gpus",
            "0",
            "--grpc-bind-extra=1",
            "--",
            "--gpus",
        ]);
        let got = replica_args(&argv, std::path::Path::new("r"));
        assert_eq!(got[0], "--grpc-bind-extra=1");
        // Ours before the `--`; what followed it, untouched, after.
        assert_eq!(&got[1..3], &os(&["--http-bind", "127.0.0.1:0"])[..]);
        assert_eq!(&got[got.len() - 2..], &os(&["--", "--gpus"])[..]);
    }
}
