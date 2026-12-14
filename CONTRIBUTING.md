# Contributing to FLINT

Use Python 3.13 and uv. Install the locked environment from the repository root.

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

## Releases

Keep the version in pyproject.toml aligned with the GitHub release tag. Publishing a release such as `0.1.0` runs the checks again and attaches the two distributions to that release. PyPI publishing is disabled.

## History

The first 83 commits are path-filtered from pytorch-dl-lab through revision
`02c36235defbc7499fde22162822ff672237a3a2`. Their original messages can refer to lab files excluded from this repository. Historical snapshots predate the standalone package. Follow a file across the extraction with Git.

```sh
git log --follow -- src/flint/engine/trainer/trainer.py
```
