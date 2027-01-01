#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

echo "=========================================="
echo "[CI Step 1/3] 运行单元测试门禁..."
echo "=========================================="
python3 -m unittest discover -s tests -v

echo ""
echo "=========================================="
echo "[CI Step 2/3] 端到端样例数据校验..."
echo "=========================================="
PYTHONPATH=src python3 -m etl_agent.tools.clean_orders

echo ""
echo "=========================================="
echo "[CI Step 3/3] 调用 Antigravity CLI (agy -p) 自动代码审查..."
echo "=========================================="
DIFF_CONTENT="$(git diff)"
if [ -z "$DIFF_CONTENT" ]; then
  echo "当前工作区没有未提交改动，改为审查最近一次提交 (HEAD)..."
  DIFF_CONTENT="$(git show HEAD)"
fi

printf "%s\n" "$DIFF_CONTENT" | agy -p "你是资深数据开发工程师，正在执行 CI 代码审查。请基于标准输入中的 git diff，用简洁的中文输出：1) 本次改动摘要；2) 是否存在潜在边界 Bug 或数据质量风险（最多 3 条）；3) 最终门禁结论（PASS 或 WARN）。不要修改任何文件。"

echo ""
echo "=========================================="
echo "✅ 本地 CI 流水线全部通过！"
echo "=========================================="
