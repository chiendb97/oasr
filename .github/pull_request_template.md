## What and why

<!-- What does this change, and what problem does it solve? Link the issue: "Fixes #123". -->

## How it was validated

<!--
Which GPU (and compute capability), which checkpoints, which dtype, offline or
streaming. Paste the `external assets:` table pytest prints at the end of the
run. A `MISSING` asset means the tests covering it were skipped.

For a change to a kernel, a layer, a model or the engine: the link to its GPU
run (test-gpu or test-gpu-modal). If you have no GPU, say what you could not
run; a maintainer will run it.
-->

## AI assistance

<!--
None, or what it was used for. Either way a person has read every changed line
and validated the behaviour (CONTRIBUTING.md § AI assistance).
-->

## Checklist

- [ ] Lint is clean: `black`, `isort`, `ruff check` (and `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` from `rust/` for Rust changes)
- [ ] Tests were added or updated, and run with `set -a; source .env; set +a`
- [ ] A new variant extends a registry rather than the engine core (see `docs/architecture.md`)
- [ ] Docs in `docs/` are updated where behaviour changed, with no benchmark numbers in `README.md`, `AGENTS.md` or `docs/`, and `CHANGELOG.md` has a line if a user would notice
- [ ] Commits are signed off (`git commit -s`)
- [ ] Over about 1,500 non-test lines: a design note is linked, or the reason it could not be split is above
