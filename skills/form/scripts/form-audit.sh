#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# PyQSW local form audit wrapper: delegates to the configure form auditor and
# filters only the explicitly registered local exceptions, then checks the
# project skill-library index contract inherited from PyQCU.

repo_root=$(git rev-parse --show-toplevel 2>/dev/null) || {
    printf 'form-audit: 当前目录不属于 Git 仓库。\n' >&2
    exit 2
}

if [[ -n "${FORM_AUDIT_BIN:-}" ]]; then
    global_audit=$FORM_AUDIT_BIN
else
    configure_root=${CONFIGURE_ROOT:-${HOME:-}/configure}
    global_audit=$configure_root/skills/form/scripts/form-audit.sh
fi

if [[ ! -x "$global_audit" ]]; then
    printf 'form-audit: 通用审计器不可执行: %s\n' "$global_audit" >&2
    printf 'form-audit: 请设置 FORM_AUDIT_BIN 或 CONFIGURE_ROOT。\n' >&2
    exit 2
fi

if ! findings=$("$global_audit" --root "$repo_root" --quiet); then
    printf 'form-audit: 通用审计器执行失败。\n' >&2
    exit 2
fi

allowed=0
residual=0
while IFS=$'\t' read -r severity rule path message; do
    [[ -n "${severity:-}" ]] || continue

    case "${severity}:${rule}:${path}" in
        WARNING:DOC_EXTENSION:docs/en/.readthedocs.yaml|\
        WARNING:DOC_EXTENSION:docs/en/conf.py|\
        WARNING:DOC_EXTENSION:docs/en/index.rst|\
        WARNING:DOC_EXTENSION:docs/en/requirements.txt|\
        WARNING:DOC_EXTENSION:docs/zh/.readthedocs.yaml|\
        WARNING:DOC_EXTENSION:docs/zh/conf.py|\
        WARNING:DOC_EXTENSION:docs/zh/index.rst|\
        WARNING:DOC_EXTENSION:docs/zh/requirements.txt)
            # Read the Docs per-language site sources (.rst, conf.py,
            # requirements, .readthedocs.yaml) are required under docs/en|zh
            # by the inherited PyQCU RTD layout; registered path by path.
            allowed=$((allowed + 1))
            ;;
        WARNING:DOC_EXTENSION:docs/PyQSW_final_measurements_20261228.xlsx)
            # Explicit user-requested final measurements workbook under docs/
            # (charts + LIME provenance; mirrors the registered PyQCU stab88
            # workbook exception); registered path by path.
            allowed=$((allowed + 1))
            ;;
        WARNING:TEST_LOCATION:skills/form/scripts/form-audit.test.sh)
            # Regression for the local form audit wrapper lives beside it.
            allowed=$((allowed + 1))
            ;;
        *)
            printf '%s\t%s\t%s\t%s\n' "$severity" "$rule" "$path" "$message"
            residual=$((residual + 1))
            ;;
    esac
done <<<"$findings"

skills_dir="$repo_root/skills"
skills_index="$skills_dir/AGENTS.md"
skill_count=0

while IFS= read -r skill_dir; do
    [[ -f "$skill_dir/SKILL.md" ]] || continue
    skill_name=${skill_dir##*/}
    # Confidential local-only skills are excluded by Git and keep their own
    # local index; they must never enter the tracked public skill index.
    if git -C "$repo_root" check-ignore -q -- "skills/$skill_name/"; then
        continue
    fi
    skill_count=$((skill_count + 1))
    declared_name=$(sed -n 's/^name:[[:space:]]*//p' "$skill_dir/SKILL.md" | head -n 1)
    if [[ "$declared_name" != "$skill_name" ]]; then
        printf 'ERROR\tSKILL_FRONTMATTER\tskills/%s/SKILL.md\tname=%s 与目录名不一致\n' \
            "$skill_name" "${declared_name:-<missing>}"
        residual=$((residual + 1))
    fi
    if [[ ! -f "$skill_dir/AGENTS.md" ]]; then
        printf 'ERROR\tSKILL_STRUCTURE\tskills/%s\t缺少 AGENTS.md\n' "$skill_name"
        residual=$((residual + 1))
    fi
    if [[ ! -f "$skills_index" ]] || ! grep -Fq "| \`${skill_name}\` |" "$skills_index"; then
        printf 'ERROR\tSKILL_INDEX_MISSING\tskills/AGENTS.md\t缺少目录 %s 的索引行\n' "$skill_name"
        residual=$((residual + 1))
    fi
done < <(find "$skills_dir" -mindepth 1 -maxdepth 1 -type d | sort)

if [[ ! -f "$skills_index" ]]; then
    printf 'ERROR\tSKILL_INDEX_MISSING\tskills/AGENTS.md\t缺少技能索引\n'
    residual=$((residual + 1))
else
    if ! grep -Fq "当前 ${skill_count}/${skill_count}" "$skills_index"; then
        printf 'ERROR\tSKILL_INDEX_COUNT\tskills/AGENTS.md\t缺少当前 %d/%d 计数\n' \
            "$skill_count" "$skill_count"
        residual=$((residual + 1))
    fi
    if ! grep -Fq "## 技能表（${skill_count}/${skill_count}）" "$skills_index"; then
        printf 'ERROR\tSKILL_INDEX_COUNT\tskills/AGENTS.md\t缺少技能表 %d/%d 标头\n' \
            "$skill_count" "$skill_count"
        residual=$((residual + 1))
    fi
fi

if ((residual > 0)); then
    printf 'FAIL: form 审计仍有 %d 个未登记 finding。\n' "$residual" >&2
    exit 1
fi

printf 'PASS: form 审计通过；%d 个技能目录与索引一致，豁免 %d 个已登记本地例外。\n' \
    "$skill_count" "$allowed"
