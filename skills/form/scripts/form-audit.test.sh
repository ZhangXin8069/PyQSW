#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)

output=$(cd "$repo_root" && bash "$script_dir/form-audit.sh")
case "$output" in
    PASS:*) ;;
    *)
        printf 'FAIL: 未预期 form-audit 输出: %s\n' "$output" >&2
        exit 1
        ;;
esac
printf 'PASS: form-audit wrapper regression\n'
