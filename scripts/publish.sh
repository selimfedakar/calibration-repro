#!/usr/bin/env bash
# Publish this repository to GitHub as a fresh public repo.
# Builds an atomic, logically-ordered commit history, creates the remote
# via gh, pushes, and applies topics. Run this once from a clean checkout.
#
# Usage:
#   bash scripts/publish.sh            # real run (requires gh auth)
#   DRY_RUN=1 bash scripts/publish.sh  # local git only, no gh network calls
#   SKIP_TESTS=1 bash scripts/publish.sh  # skip the pytest pre-publish gate
set -euo pipefail

# Move to repo root (this script lives in <root>/scripts).
cd "$(dirname "$0")/.."

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
REPO_NAME=calibration-repro
GH_USER=selimfedakar
DESCRIPTION="PyTorch reproduction of 'On Calibration of Modern Neural Networks' (Guo et al., ICML 2017): ECE, reliability diagrams, temperature scaling on CIFAR-10/100 ResNets"
VISIBILITY=--public

DRY_RUN=${DRY_RUN:-0}
SKIP_TESTS=${SKIP_TESTS:-0}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
die() { echo "error: $*" >&2; exit 1; }

# Stage only paths that actually exist (silently skip the rest).
add_if_exists() {
  local path
  for path in "$@"; do
    if [ -e "$path" ]; then
      git add "$path"
    else
      echo "  note: skipping missing path '$path'"
    fi
  done
}

# Commit only if something is staged; otherwise report the no-op.
commit_if_staged() {
  local msg="$1"
  if git diff --cached --quiet; then
    echo "  note: nothing staged for '$msg' — skipped"
  else
    git commit -q -m "$msg"
    echo "  committed: $msg"
  fi
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
echo "== preflight =="

command -v git >/dev/null 2>&1 || die "git is not installed"

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN=1 — gh network calls will be printed, not executed"
else
  command -v gh >/dev/null 2>&1 || die "gh (GitHub CLI) is not installed — https://cli.github.com"
  gh auth status >/dev/null 2>&1 || die "gh is not authenticated — run 'gh auth login'"
fi

# Idempotence guard: refuse to run on a repo that already has commits.
if [ -d .git ] && git rev-parse HEAD >/dev/null 2>&1; then
  die "already committed — delete .git or push manually"
fi

# Pre-publish gates (honest guards). Skippable but reported.
if [ ! -f report/main.pdf ]; then
  die "report/main.pdf missing — build the report before publishing (or this gate is wrong)"
fi

if [ "$SKIP_TESTS" = "1" ]; then
  echo "SKIP_TESTS=1 — skipping pytest pre-publish gate"
else
  echo "running test gate: python3 -m pytest tests/ -q"
  python3 -m pytest tests/ -q || die "tests failed — fix them or re-run with SKIP_TESTS=1"
fi

# ---------------------------------------------------------------------------
# Ensure build artifacts are ignored BEFORE any commit.
# main.pdf and LaTeX intermediates must never be tracked.
# ---------------------------------------------------------------------------
touch .gitignore
ensure_ignore() {
  local pat="$1"
  grep -qxF "$pat" .gitignore || echo "$pat" >> .gitignore
}
ensure_ignore "report/main.pdf"
ensure_ignore "*.aux"
ensure_ignore "*.log"
ensure_ignore "*.bbl"
ensure_ignore "*.blg"
ensure_ignore "*.out"
ensure_ignore "*.toc"
ensure_ignore "*.fls"
ensure_ignore "*.fdb_latexmk"
ensure_ignore "*.synctex.gz"

# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------
if [ ! -d .git ]; then
  git init -b main >/dev/null
  echo "initialized empty git repo on branch 'main'"
fi

# ---------------------------------------------------------------------------
# Atomic commit sequence
# ---------------------------------------------------------------------------
echo "== commits =="

# 1. scaffolding
add_if_exists .gitignore requirements.txt LICENSE
commit_if_staged "chore: project scaffolding"

# 2. models
add_if_exists src/models src/__init__.py src/utils.py
commit_if_staged "feat: CIFAR ResNet models (6n+2 variant, depths 20-110)"

# 3. data
add_if_exists src/data.py
commit_if_staged "feat: CIFAR-10/100 loaders with fixed 45k/5k/10k split"

# 4. calibration
add_if_exists src/calibration.py
commit_if_staged "feat: calibration metrics (ECE/MCE/NLL) and temperature scaling"

# 5. training
add_if_exists src/train.py
commit_if_staged "feat: training CLI with multi-seed support and AMP"

# 6. evaluation
add_if_exists src/evaluate.py src/plots.py src/t_sweep.py
commit_if_staged "feat: evaluation, reliability diagrams, and temperature sweep"

# 7. aggregation
add_if_exists src/aggregate.py
commit_if_staged "feat: multi-seed aggregation with markdown and LaTeX output"

# 8. tests
add_if_exists tests
commit_if_staged "test: unit tests for calibration and aggregation"

# 9. notebook
add_if_exists notebooks
commit_if_staged "feat: Colab/Kaggle reproduction notebook"

# 10. README + assets
add_if_exists README.md assets
commit_if_staged "docs: README with pipeline overview and target results"

# 11. report skeleton (main.pdf and LaTeX artifacts excluded via .gitignore)
add_if_exists report
commit_if_staged "docs: LaTeX report skeleton from course template"

# 12. scripts
add_if_exists scripts
commit_if_staged "chore: run and publish scripts"

# ---------------------------------------------------------------------------
# Create remote, push, apply topics
# ---------------------------------------------------------------------------
echo "== publish =="

if [ "$DRY_RUN" = "1" ]; then
  echo "+ gh repo create \"$GH_USER/$REPO_NAME\" $VISIBILITY --description \"$DESCRIPTION\" --source=. --remote=origin --push"
  echo "+ gh repo edit $GH_USER/$REPO_NAME --add-topic deep-learning --add-topic calibration --add-topic temperature-scaling --add-topic pytorch --add-topic cifar10 --add-topic cifar100 --add-topic resnet --add-topic reproduction --add-topic uncertainty"
else
  gh repo create "$GH_USER/$REPO_NAME" $VISIBILITY \
    --description "$DESCRIPTION" \
    --source=. --remote=origin --push

  gh repo edit "$GH_USER/$REPO_NAME" \
    --add-topic deep-learning \
    --add-topic calibration \
    --add-topic temperature-scaling \
    --add-topic pytorch \
    --add-topic cifar10 \
    --add-topic cifar100 \
    --add-topic resnet \
    --add-topic reproduction \
    --add-topic uncertainty
fi

# ---------------------------------------------------------------------------
# Final output
# ---------------------------------------------------------------------------
REPO_URL="https://github.com/$GH_USER/$REPO_NAME"
echo
echo "== done =="
echo "Repository: $REPO_URL"
echo
echo "Reminders:"
echo "  1. Open $REPO_URL and verify the README renders correctly."
echo "  2. Make sure the notebook's clone URL matches $REPO_URL.git"
echo "     (update the git clone cell in notebooks/ if it points elsewhere)."
echo "  3. Add the repo link to the Code / Reproducibility section of report/main.tex."
