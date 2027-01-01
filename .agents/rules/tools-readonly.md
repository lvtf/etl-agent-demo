---
description: "数仓工具层只读安全红线：禁止暴露高危写权限或越权参数"
paths: ["src/etl_agent/tools/**", "src/etl_agent/policies/**"]
---

# 数据工具层只读安全规范

- 所有面向 DE / DA 大模型暴露的数据库或文件工具必须保持**只读（READ-ONLY）**，严禁执行 `INSERT`/`UPDATE`/`DELETE`/`DROP` 或任意 Shell 命令。
- 严禁在 Tool 参数 Schema 中暴露 `user_id`、`tenant_id`、`roles` 等身份字段给大模型自行填写，身份上下文必须通过不可变 `RunContext` 旁路注入。
- 任何新增工具必须同步评估是否需要纳入 `decide_acp_permission` 白名单，并补充对应单测。
