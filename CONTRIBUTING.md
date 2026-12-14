# Contributing to FLINT

Development defaults to Python 3.14. CI runs on both 3.13 and 3.14. Keep new code compatible with Python 3.13. Install the locked environment from the repository root.

```sh
uv sync --locked
```

Enable the formatting, secret detection and Conventional Commits hooks.

```sh
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
```

Run the same checks as GitHub Actions with [Task](https://taskfile.dev/).

```sh
task ci-frozen
```

The workflow checks formatting, lint, types and trainer coverage, runs a CPU example and builds a wheel and source archive. Coverage uses a directory path to avoid importing PyTorch during coverage discovery.

## Task commands

Run `task --list` to see all commands. On Fedora the executable may be named `go-task`.

| Command | Purpose |
| --- | --- |
| `task init` | Sync dependencies and install Git hooks |
| `task fmt` | Format Python and apply safe fixes |
| `task ci-frozen` | Verify the lockfile, lint, check types, test, run the example and build |
| `task security` | Scan Git history with Gitleaks, check dependencies with Deptry and audit the synced environment with pip-audit |
| `task check` | Run the local checks and security checks together |

## Releases

CI runs on pushes and pull requests targeting main or develop and on version tags.
The workflow also runs every Monday at 05:17 UTC. Releases require both Python jobs and the security checks to pass. Dependabot checks uv and GitHub Actions weekly.
Update the project version and lockfile, then commit the changes. After CI passes
on main, tag the checked commit and push that tag.

```sh
version=$(uv version --short)
git tag -a "v$version" -m "FLINT v$version" && git push origin "v$version"
```

A matching vMAJOR.MINOR.PATCH tag publishes a GitHub release with the wheel,
source archive and SHA256SUMS after CI succeeds. No PyPI credentials are required.

## History

The first 83 commits are path-filtered from pytorch-dl-lab through revision
`02c36235defbc7499fde22162822ff672237a3a2`. Their original messages can refer to lab files excluded from this repository. Historical snapshots predate the standalone package. Follow a file across the extraction with Git.

```sh
git log --follow -- src/flint/engine/trainer/trainer.py
```
