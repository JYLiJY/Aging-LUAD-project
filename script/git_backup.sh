#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

branch="$(git branch --show-current)"
if [[ -z "$branch" ]]; then
  echo "No current Git branch found." >&2
  exit 1
fi

if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "https://github.com/JYLiJY/Aging-LUAD-project.git"
fi

git add -A

if ! git diff --cached --quiet; then
  message="${1:-Backup $(date '+%Y-%m-%d %H:%M:%S')}"
  git commit -m "$message"
else
  echo "No tracked changes to commit."
fi

git push -u origin "$branch"
