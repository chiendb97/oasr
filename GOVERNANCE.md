# Governance

How decisions are made in OASR, who makes them, and how that changes as the
project grows. It describes the project as it is: small, with one maintainer.

## Roles

**Users** run OASR. They shape it by reporting bugs, requesting models and
describing what they need, in issues and discussions.

**Contributors** are everyone who has had a change merged: code, tests,
documentation, benchmarks, reviews. No agreement is signed; contributions are
licensed under Apache-2.0 and carry a sign-off
([CONTRIBUTING.md](CONTRIBUTING.md#sign-your-work)).

**Maintainers** are listed in [MAINTAINERS.md](MAINTAINERS.md). A maintainer
can merge pull requests, trigger the GPU test runs, cut releases and change
repository settings. Maintainers are responsible for what `main` and each
release contain.

## How decisions are made

- **Ordinary changes** are decided in the pull request: by the review, and by
  the checks. Silence is not approval; a maintainer says so explicitly.
- **Substantial changes** — a new architecture, decode family or kernel family,
  a change to a public API or to the wire protocol, a new dependency — start as
  an issue, so the design is agreed before the code is written. A change of
  more than about 1,500 non-test lines comes with a short design note, in the
  issue or the pull request, and is split where it can be.
- **Disagreement** is settled by discussion on the issue or pull request.
  Where it is not, the maintainers decide; with one maintainer, that person
  decides and says why in writing, on the thread.
- **Planned work** is discussed in issues before it starts, so that anyone
  can say what it would break or what it leaves out.

## Merging

- A pull request merges when its required checks pass and a maintainer has
  approved it. Lint, the type ratchet, the CPU test suite and the Rust checks
  run on every pull request. The GPU suites run on hardware a maintainer
  triggers; a change to a kernel, a layer, a model or the engine merges with
  the link to its GPU run in the pull request.
- **A failing required check is not overridden.** The exception is a fix for a
  release that is broken for users, where a maintainer may merge with a check
  failing for a reason unrelated to the fix, says so in the pull request, and
  opens an issue for the failure the same day.
- While the project has one maintainer, that maintainer's own pull requests are
  self-merged. They go through the same checks, and a non-urgent one stays open
  for a day so that anyone watching can comment. Once there is a second
  maintainer, every pull request needs an approval from a maintainer who did
  not write it.
- Changes written with AI assistance follow the
  [AI assistance policy](CONTRIBUTING.md#ai-assistance): a person has read
  every changed line, has validated the behaviour, and says the assistance was
  used.

## Becoming a maintainer

Maintainers are added by the existing maintainers, by invitation, on the
record of a contributor's work: sustained, reviewed contributions over several
months, sound judgement in review, and care for the parts of the project
nobody asked them to look after. An area of responsibility
([CODEOWNERS](.github/CODEOWNERS)) usually comes first. A maintainer who has
been inactive for a year is moved to emeritus, and may return by asking.

## Releases

A release is cut by a maintainer following [docs/releasing.md](docs/releasing.md).
Publishing to PyPI and to the container registry requires approval in a
protected environment. Versioning follows SemVer; before 1.0, a minor release
may change the Python API, the configuration and the server's flags, and
[docs/upgrading.md](docs/upgrading.md) says what each one requires.

## Security

Vulnerabilities are reported privately ([SECURITY.md](SECURITY.md)) and handled
by the maintainers.

## Conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md), which
the maintainers enforce.

## Changing this document

By pull request, like anything else, approved by the maintainers.
