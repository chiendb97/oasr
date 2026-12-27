// Copyright 2024 OASR Authors
// SPDX-License-Identifier: Apache-2.0
//! `--replica-set`: replicas that differ, behind the same ports.
//!
//! A set is a group of replicas started with flags of its own.  It is written
//! as space-separated `flag=value` pairs, the flags named as on the command
//! line: `gpus=1 service-mode=streaming max-batch-size=64`.  Two of them place
//! the set (`gpus`, `processes-per-gpu`); the rest reach its replicas as the
//! flags' environment variables.
//!
//! That choice has one consequence, enforced here: a flag on the launcher's
//! command line is passed to every replica and wins over a variable there, so
//! a set may not name a flag the command line also gives.
//!
//! What a set may not change is the model.  Requests are routed by what kind
//! they are -- an upload or a stream -- and not by their `model` field, so two
//! sets serving different checkpoints would answer for each other.

use std::ffi::OsString;

use anyhow::{anyhow, bail, Context, Result};
use clap::CommandFactory;

use super::plan::Mode;
use crate::Cli;

/// One `--replica-set`, as written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplicaSet {
    /// `gpus=`: the set's devices, read as `--gpus` is.
    pub gpus: Option<String>,
    /// `processes-per-gpu=`.
    pub per_gpu: Option<u32>,
    /// Every other pair: `(flag, value)`, the flag without dashes and with
    /// `-` between its words.
    pub flags: Vec<(String, String)>,
}

/// A set checked against the server's flags: what its replicas are started
/// with, and what the router may assume about them before they report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSet {
    pub gpus: Option<String>,
    pub per_gpu: Option<u32>,
    /// The set's flags as the variables its replicas read them from.
    pub env: Vec<(String, String)>,
    /// The mode the set names, if it names one.  `auto` (or no
    /// `service-mode`) leaves it to the engine, and the replica reports it.
    pub mode: Option<Mode>,
}

const ONE_MODEL: &str = "every replica set serves the same model: requests are not routed by \
                         their `model` field yet";

/// Flags a set may not carry, and why.
const NOT_IN_A_SET: &[(&str, &str)] = &[
    ("replica-set", "a set does not contain sets"),
    (
        "http-bind",
        "the launcher owns the server's ports; a replica binds private ones",
    ),
    (
        "grpc-bind",
        "the launcher owns the server's ports; a replica binds private ones",
    ),
    ("report-bound-addrs", "the launcher sets it on each replica"),
    ("api-key", "one key is checked for the whole server"),
    (
        "log-format",
        "the launcher tags every replica's lines, in one format",
    ),
    ("ckpt-dir", ONE_MODEL),
    ("engine-config", ONE_MODEL),
    ("served-model-name", ONE_MODEL),
];

/// Read one `--replica-set` value.
pub fn parse(text: &str) -> Result<ReplicaSet> {
    let mut set = ReplicaSet::default();
    for pair in text.split_whitespace() {
        let (flag, value) = pair.split_once('=').ok_or_else(|| {
            anyhow!("--replica-set: {pair:?} is not `flag=value` (pairs are separated by spaces)")
        })?;
        let flag = flag.trim_start_matches('-').replace('_', "-");
        if flag.is_empty() || value.is_empty() {
            bail!("--replica-set: {pair:?} is not `flag=value`");
        }
        match flag.as_str() {
            "gpus" => set.gpus = Some(value.to_string()),
            "processes-per-gpu" => {
                let n: u32 = value.parse().ok().filter(|n| *n >= 1).ok_or_else(|| {
                    anyhow!("--replica-set: processes-per-gpu={value} is not a count of 1 or more")
                })?;
                set.per_gpu = Some(n);
            }
            _ => {
                if set.flags.iter().any(|(f, _)| *f == flag) {
                    bail!("--replica-set: {flag} is given twice in {text:?}");
                }
                set.flags.push((flag, value.to_string()));
            }
        }
    }
    if set == ReplicaSet::default() {
        bail!("--replica-set: an empty set");
    }
    Ok(set)
}

/// Check every set against the server's flags and the launcher's own command
/// line (`argv`, program name first), before anything is started.
pub fn resolve(cli: &Cli, argv: &[OsString]) -> Result<Vec<ResolvedSet>> {
    let command = Cli::command();
    let shared = super::plan::replica_args(argv, std::path::Path::new("report"));
    let mut resolved = Vec::with_capacity(cli.replica_set.len());
    for text in &cli.replica_set {
        let set = parse(text)?;
        let mut as_args: Vec<OsString> = Vec::new();
        let mut env = Vec::with_capacity(set.flags.len());
        for (flag, value) in &set.flags {
            if let Some((_, why)) = NOT_IN_A_SET.iter().find(|(name, _)| name == flag) {
                bail!("--replica-set {text:?}: {flag} cannot be set per set: {why}");
            }
            let id = flag.replace('-', "_");
            let arg = command
                .get_arguments()
                .find(|a| a.get_id().as_str() == id && !a.is_hide_set())
                .ok_or_else(|| {
                    anyhow!("--replica-set {text:?}: {flag} is not a server flag (see --help)")
                })?;
            if cli.command_line_flags.contains(&id) {
                bail!(
                    "--replica-set {text:?}: --{flag} is also on the command line, which every \
                     replica is started with and which wins there; give it in each set instead"
                );
            }
            // The value is parsed as the replica will parse it, so a bad one is
            // refused here rather than by every replica of the set at its start.
            if matches!(arg.get_action(), clap::ArgAction::SetTrue) {
                match value.to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" | "y" | "t" => {
                        as_args.push(format!("--{flag}").into())
                    }
                    "0" | "false" | "no" | "off" | "n" | "f" => {}
                    _ => bail!("--replica-set {text:?}: {flag}={value} is not true or false"),
                }
            } else {
                as_args.push(format!("--{flag}={value}").into());
            }
            env.push((crate::config::env_name(flag), value.clone()));
        }
        let mut child_argv: Vec<OsString> = vec!["oasr-server".into()];
        child_argv.extend(shared.iter().cloned());
        child_argv.extend(as_args);
        let child = Cli::try_from_argv(child_argv).map_err(|e| {
            anyhow!(
                "--replica-set {text:?}: its replicas would not start: {}",
                e.render().to_string().trim()
            )
        })?;
        let mode = match child.service_mode.as_str() {
            "auto" => None,
            other => Some(
                other
                    .parse::<Mode>()
                    .map_err(|e| anyhow!("--replica-set {text:?}: service-mode={other}: {e}"))?,
            ),
        };
        resolved.push(ResolvedSet {
            gpus: set.gpus,
            per_gpu: set.per_gpu,
            env,
            mode,
        });
    }
    Ok(resolved)
}

/// The sets' replicas, in set order, each planned as `--gpus` plans them.
pub fn plan(
    sets: &[ResolvedSet],
    shared_gpus: Option<&str>,
    shared_per_gpu: u32,
    visible: Option<&str>,
    count_gpus: impl Fn() -> Result<usize>,
) -> Result<Vec<super::plan::ReplicaSpec>> {
    let mut replicas = Vec::new();
    for (n, set) in sets.iter().enumerate() {
        let planned = super::plan::plan_replicas(
            set.gpus.as_deref().or(shared_gpus),
            set.per_gpu.unwrap_or(shared_per_gpu),
            visible,
            &count_gpus,
        )
        .with_context(|| format!("replica set {n}"))?;
        for mut spec in planned {
            spec.index = replicas.len();
            spec.set = n;
            spec.env = set.env.clone();
            spec.declared_mode = set.mode;
            replicas.push(spec);
        }
    }
    Ok(replicas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launcher(args: &[&str]) -> (Cli, Vec<OsString>) {
        let argv: Vec<OsString> = std::iter::once("oasr-server")
            .chain(args.iter().copied())
            .map(Into::into)
            .collect();
        (Cli::try_from_argv(argv.clone()).unwrap(), argv)
    }

    fn refusal(args: &[&str]) -> String {
        let (cli, argv) = launcher(args);
        resolve(&cli, &argv).unwrap_err().to_string()
    }

    #[test]
    fn a_set_is_pairs_and_two_of_them_place_it() {
        let set =
            parse("gpus=0,1 processes-per-gpu=2 service-mode=offline --max_batch_size=48").unwrap();
        assert_eq!(set.gpus.as_deref(), Some("0,1"));
        assert_eq!(set.per_gpu, Some(2));
        assert_eq!(
            set.flags,
            [
                ("service-mode".to_string(), "offline".to_string()),
                ("max-batch-size".to_string(), "48".to_string()),
            ]
        );
        for bad in [
            "",
            "service-mode",
            "=offline",
            "service-mode=",
            "processes-per-gpu=0",
        ] {
            assert!(parse(bad).is_err(), "{bad:?} was read as a set");
        }
        assert!(parse("dtype=float16 dtype=bfloat16")
            .unwrap_err()
            .to_string()
            .contains("given twice"));
    }

    #[test]
    fn a_set_reaches_its_replicas_as_variables_and_names_its_mode() {
        let (cli, argv) = launcher(&[
            "--ckpt-dir",
            "/models/a",
            "--gpus",
            "0,1",
            "--replica-set",
            "gpus=0 service-mode=offline max-batch-size=48",
            "--replica-set",
            "gpus=1 processes-per-gpu=2 service-mode=streaming recycle-streaming-history=true",
            "--replica-set",
            "dtype=float16",
        ]);
        assert!(cli.launches_replicas());
        let sets = resolve(&cli, &argv).unwrap();
        assert_eq!(sets[0].mode, Some(Mode::Offline));
        assert_eq!(
            sets[0].env,
            [
                ("OASR_SERVICE_MODE".to_string(), "offline".to_string()),
                ("OASR_MAX_BATCH_SIZE".to_string(), "48".to_string()),
            ]
        );
        assert_eq!(sets[1].mode, Some(Mode::Streaming));
        assert!(sets[1]
            .env
            .contains(&("OASR_RECYCLE_STREAMING_HISTORY".into(), "true".into())));
        // No `service-mode`: the engine decides, and the replica reports it.
        assert_eq!(sets[2].mode, None);

        let replicas = plan(&sets, cli.gpus.as_deref(), 1, None, || Ok(2)).unwrap();
        let seen: Vec<_> = replicas
            .iter()
            .map(|r| (r.index, r.set, r.device.as_str(), r.declared_mode))
            .collect();
        assert_eq!(
            seen,
            [
                (0, 0, "0", Some(Mode::Offline)),
                (1, 1, "1", Some(Mode::Streaming)),
                (2, 1, "1", Some(Mode::Streaming)),
                // A set that names no GPUs runs on the launcher's.
                (3, 2, "0", None),
                (4, 2, "1", None),
            ]
        );
        assert_eq!(replicas[2].env, sets[1].env);
    }

    #[test]
    fn a_set_that_could_not_start_is_refused_before_anything_does() {
        let unknown = refusal(&["--replica-set", "service-mood=offline"]);
        assert!(unknown.contains("is not a server flag"), "{unknown}");

        let value = refusal(&["--replica-set", "max-batch-size=many"]);
        assert!(value.contains("would not start"), "{value}");
        assert!(value.contains("--max-batch-size"), "{value}");

        let mode = refusal(&["--replica-set", "service-mode=both"]);
        assert!(mode.contains("service-mode"), "{mode}");

        let boolean = refusal(&["--replica-set", "log-transcripts=perhaps"]);
        assert!(boolean.contains("is not true or false"), "{boolean}");

        // The command line is given to every replica and wins there.
        let shadowed = refusal(&[
            "--service-mode",
            "offline",
            "--replica-set",
            "service-mode=streaming",
        ]);
        assert!(shadowed.contains("also on the command line"), "{shadowed}");
    }

    #[test]
    fn a_set_cannot_change_the_model_the_ports_or_the_key() {
        for (pair, why) in [
            ("ckpt-dir=/models/b", "same model"),
            ("served-model-name=b", "same model"),
            ("engine-config=/etc/b.json", "same model"),
            ("http-bind=0.0.0.0:9", "owns the server's ports"),
            ("api-key=secret", "one key"),
            ("replica-set=x", "does not contain sets"),
        ] {
            let said = refusal(&["--replica-set", pair]);
            assert!(said.contains(why), "{pair}: {said}");
        }
    }
}
