#!/usr/bin/env bash
# Build step of docker/Dockerfile.dev (stage `system`), run as root: the Rust
# toolchain in /opt/rust.
#
# rustup-init at a pinned version and checksum (as the official rust image
# does), and one pinned toolchain.  rust-src is the standard library's source,
# which rust-analyzer needs and rust-gdb steps into.
#
# Inputs: RUSTUP_VERSION, RUSTUP_SHA256, RUST_VERSION, DEV_UID, and RUSTUP_HOME
# and CARGO_HOME (ENV).
set -euo pipefail
: "${RUSTUP_VERSION:?}" "${RUSTUP_SHA256:?}" "${RUST_VERSION:?}" "${DEV_UID:?}"
: "${RUSTUP_HOME:?}" "${CARGO_HOME:?}"

curl -fsSLo /tmp/rustup-init \
    "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init"
echo "${RUSTUP_SHA256}  /tmp/rustup-init" | sha256sum -c -
chmod +x /tmp/rustup-init
/tmp/rustup-init -y --no-modify-path --profile minimal \
    --default-toolchain "${RUST_VERSION}" --component rustfmt,clippy,rust-src
rm /tmp/rustup-init

rustc --version
cargo --version
cargo fmt --version
cargo clippy --version
test -d "$(rustc --print sysroot)/lib/rustlib/src/rust/library"

# Writable at run time by any UID, for `rustup component add` and `rustup
# toolchain install`.  The crate registry is not kept here: the final stage
# moves CARGO_HOME to /cache, so it survives the container.
chown -R "${DEV_UID}:0" /opt/rust
chmod -R go=u /opt/rust
