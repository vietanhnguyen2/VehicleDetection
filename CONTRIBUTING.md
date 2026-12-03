# Contributing to VehicleDetection

This document describes the branching model, commit convention, and pull request flow for this repository.

## Branching Model

| Branch | Purpose | Branched from | Merges into |
| --- | --- | --- | --- |
| `main` | Final release / milestone branch. Always stable and reproducible. | — | — |
| `dev` | Main development branch. Integration of all finished work. | `main` | `main` (on release) |
| `feat/*`, `fix/*`, `refactor/*`, ... | Short-lived work branches. | `dev` | `dev` (via PR) |

```text
main  ──●───────────────────────────●──────────▶   (releases / milestones)
         \                         /
dev       ●──●──────●──────●──────●────────────▶   (integration)
              \    /  \    /
feat/xxx       ●──●    \  /
fix/yyy                 ●
```

### Rules

- **Never commit directly to `main` or `dev`.** All changes go through pull requests.
- Every work branch is created from the latest `dev`.
- Every work branch PR targets `dev`.
- `dev` is merged into `main` only when cutting a milestone or release.
- **Never commit datasets, videos, model weights (`*.pt`, `*.pth`, `*.onnx`, `*.engine`), training outputs (`runs/`, `outputs/`), or executed notebook outputs.**

### Branch Naming

```text
<type>/<short-description>
```

- Use lowercase and hyphens (`kebab-case`).
- `<type>` uses the same values as the commit types below.
- Every new feature **must** use `feat/<feature-name>` branched from `dev`.

Examples:

```text
feat/multi-model-framework
feat/ua-detrac-dataloader
feat/detr-small-object-head
fix/ignore-region-filtering
refactor/trainer-checkpointing
docs/experiment-protocol
```

## Commit Convention

Commit messages follow this format:

```text
<commit_type>(<scope>): <message>
```

- **`commit_type`** — the kind of change (see table below).
- **`scope`** — the part of the codebase affected (e.g. `models`, `training`, `eval`, `benchmark`, `data`, `inference`, `tracking`, `control`, `configs`, `cli`, `docs`, `repo`). Use lowercase.
- **`message`** — a short summary in the imperative mood ("add", not "added" / "adds"), lowercase start, no trailing period, ideally under 72 characters.

### Commit Types

| Type | Use for |
| --- | --- |
| `feat` | A new feature, model adapter, or experimental method |
| `fix` | A bug fix |
| `refactor` | Code change that neither fixes a bug nor adds a feature |
| `perf` | Performance or inference speed improvement |
| `style` | Formatting, whitespace, etc. (no logic change) |
| `test` | Adding or updating tests |
| `docs` | Documentation or research notes only |
| `build` | Build system or dependency changes (`pyproject.toml`, `uv.lock`) |
| `ci` | CI/CD configuration changes |
| `chore` | Maintenance tasks that don't touch source or tests |
| `revert` | Reverting a previous commit |

### Examples

```text
feat(models): add deformable detr adapter with differential backbone lr
fix(eval): apply 50% ignore-region filter before coco matching
refactor(training): extract atomic checkpointing into dedicated module
perf(benchmark): synchronize cuda events before reading latency timers
docs(plan): add four-architecture benchmark protocol and video data guide
test(training): verify resume checkpoint restores sampler cursor and scaler
build(deps): add ruff and pytest to dev dependency group
```

An optional body can follow after a blank line to explain *what* and *why*:

```text
fix(eval): filter detections overlapping ignored regions >= 50%

UA-DETRAC marks unannotated distant/parked vehicle zones as ignored regions.
Filtering detections before COCO matching keeps evaluation aligned with
Decision D6 in docs/dataset.md.
```

## Workflow

### 1. Sync `dev`

```bash
git checkout dev
git pull origin dev
```

### 2. Create a work branch from `dev`

```bash
git checkout -b feat/your-feature dev
```

### 3. Verify locally before committing

Run linting and tests:

```bash
uv run ruff check src tests
uv run pytest
```

If you modified a notebook under `notebooks/`, clear all cell outputs before saving.

### 4. Commit your changes

```bash
git add <files>
git commit -m "feat(scope): describe your change"
```

Keep commits small and focused — one logical change per commit.

### 5. Keep your branch up to date

```bash
git fetch origin
git rebase origin/dev
```

Resolve any conflicts, then continue with `git rebase --continue`.

### 6. Push and open a PR

```bash
git push -u origin feat/your-feature
```

Open a pull request **targeting `dev`** (never `main`).

## Pull Requests

- **Base branch:** `dev` (never `main`, except for release PRs).
- **Title:** follow the commit convention, e.g. `feat(models): add fcos small-object p2 head`.
- **Description:** explain what changed, why, how to test it, and (for experiments) config path + observed metrics. Link related issues (e.g. `Closes #12`).
- Make sure the branch is up to date with `dev`, `ruff check` is clean, and `pytest` passes.
- At least one approving review is required before merging.
- Delete the work branch after it is merged.

## Releases

1. Open a PR from `dev` to `main` titled `chore(release): vX.Y.Z`.
2. After review, merge it into `main`.
3. Tag the release on `main`:

   ```bash
   git checkout main
   git pull origin main
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```
