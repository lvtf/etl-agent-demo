# ETL Agent Demo

用于练习 Antigravity Agent **执行闭环 + Rules + GitHub MCP** 联动的最小示例项目。

## 目录结构

- `clean_orders.py`：订单清洗与按日 GMV 汇总脚本（故意保留 2 个常见脏数据 Bug）
- `tests/test_clean_orders.py`：基础单元测试
- `data/sample_orders.csv`：包含异常金额与不统一日期格式的样例数据
- `AGENTS.md`：项目开发规则（Rule）

## 本地运行测试

```bash
python3 -m unittest discover -s tests
```
