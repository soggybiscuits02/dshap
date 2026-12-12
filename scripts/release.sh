#!/usr/bin/env bash
#
# dshap release build script.
# Standardized flow: tag -> run full verification -> GitHub Release.
#
# Usage (from repo root):
#   ./scripts/release.sh v0.3.0
#
# Prerequisites:
#   - git remote `origin` configured
#   - gh CLI authenticated (gh auth login)
#   - cargo, maturin, uv installed

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <tag>" >&2
    echo "  e.g. $0 v0.3.0" >&2
    exit 1
fi

TAG="$1"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Verifying clean working tree"
if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: working tree is not clean. Commit or stash changes first." >&2
    git status --short
    exit 1
fi

echo "==> Verifying tag $TAG does not exist"
if git rev-parse "refs/tags/$TAG" >/dev/null 2>&1; then
    echo "ERROR: tag $TAG already exists" >&2
    exit 1
fi

echo "==> Running full verification protocol before release"
cd contracts && forge test -vvv --fuzz-runs 10000
cd ..
cargo clippy -p dshap-core -- -D warnings
cargo test --all --release
pytest

echo "==> Tagging and pushing $TAG"
git tag -a "$TAG" -m "Release $TAG"
git push origin main
git push origin "$TAG"

echo "==> Creating GitHub Release $TAG"
gh release create "$TAG" --title "dshap $TAG" \
    --notes "See CHANGELOG.md for what changed, and docs/RELEASING.md for what ships." || true

echo "==> Release $TAG complete"
