#!/usr/bin/env bash
# ruff を走らせる。規則は pyproject.toml にある。
#
#   scripts/lint.sh          検査だけ
#   scripts/lint.sh --fix    安全な修正を当てて整形する
#
# 版はここで固定する。手元と CI で違う版が走ると、整形の差分だけで PR が汚れる。
set -euo pipefail

RUFF_VERSION="0.14.2"
TARGETS=(src tests scripts)

# 公式イメージの中なら入っている ruff を使い、外なら uvx で版を揃えて取ってくる。
if command -v ruff >/dev/null 2>&1; then
    RUFF=(ruff)
elif command -v uvx >/dev/null 2>&1; then
    RUFF=(uvx "ruff@${RUFF_VERSION}")
else
    echo "ruff も uvx も無い。公式イメージの中で走らせること（scripts/in_docker.sh）" >&2
    exit 4
fi

if [[ "${1:-}" == "--fix" ]]; then
    "${RUFF[@]}" check --fix "${TARGETS[@]}"
    "${RUFF[@]}" format "${TARGETS[@]}"
else
    "${RUFF[@]}" check "${TARGETS[@]}"
    "${RUFF[@]}" format --check "${TARGETS[@]}"
fi
