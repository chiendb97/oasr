#!/usr/bin/env python3
# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""Write a GitHub Release's notes: the version's CHANGELOG entry, then how to install it.

The CHANGELOG is the one place a release is described; this adds what only the
release knows -- the three ways to install this exact version, the image digest,
and how to check the downloads against SHA256SUMS.

    python scripts/release_notes.py 0.1.0 --image-digest sha256:... > notes.md

A dev version (``0.1.0.dev12``, a dry run's) takes the notes of the release it
leads up to.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def changelog_entry(version: str, text: str) -> str:
    """The body of ``## [version]`` in a Keep-a-Changelog file, without its heading."""
    base = re.sub(r"\.dev\d+$", "", version)
    for v in dict.fromkeys((version, base)):
        m = re.search(
            rf"^## \[{re.escape(v)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)", text, re.M | re.S
        )
        if m:
            return m.group(1).strip()
    raise LookupError(f"CHANGELOG.md has no entry for {version}")


def install_section(version: str, repo: str, image_digest: str | None) -> str:
    owner, _, name = repo.partition("/")
    image = f"ghcr.io/{repo}"
    digest = f" (`{image_digest}`)" if image_digest else ""
    return f"""## Install

**PyPI** — Linux x86_64, Python 3.10 to 3.13; PyTorch 2.12 comes as a dependency. The kernels
compile on first use, so the machine also needs a CUDA 13 toolkit (`nvcc`) and a C++ compiler.

```bash
pip install "oasr-server[all]=={version}"
```

**Container** — an NVIDIA driver that supports CUDA 13 (R580 or newer) and the NVIDIA Container
Toolkit. The image is `{image}:{version}`{digest}.

```bash
docker run --gpus all -p 8080:8080 -p 50051:50051 -v oasr-cache:/cache \\
    {image}:{version} --ckpt-dir openai/whisper-tiny --service-mode offline
```

**Source** — `{name}-{version}-src.tar.gz`, below, is the repository at this release with the
CUTLASS headers it pins; GitHub's *Source code* archives leave that submodule out. Unpack it and
`pip install .` (a CUDA 13 toolkit, CMake, a Rust toolchain and `protoc`).

Which GPUs get which kernels: the
[FAQ](https://{owner}.github.io/{name}/faq/#which-gpus-does-oasr-support). Documentation:
<https://{owner}.github.io/{name}/>.

## Verify the downloads

```bash
sha256sum --check --ignore-missing SHA256SUMS
```
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="the release's version, e.g. 0.1.0")
    parser.add_argument("--repo", default="chiendb97/oasr", help="owner/name on GitHub")
    parser.add_argument("--image-digest", help="the published image's digest (sha256:...)")
    args = parser.parse_args()

    text = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    try:
        entry = changelog_entry(args.version, text)
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(entry + "\n\n" + install_section(args.version, args.repo, args.image_digest), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
