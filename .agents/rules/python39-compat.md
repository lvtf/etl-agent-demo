---
description: "Python 3.9 兼容性约束：保障 macOS 系统 python3 与 .venv 双环境全绿"
paths: ["src/etl_agent/**", "tests/**"]
---

# Python 3.9 兼容性规范

- 不使用 Python 3.10+ 独有的 `X | Y` 类型联合语法，统一使用 `from typing import Optional, Union, Dict, List, Tuple`。
- 不在 f-string `{...}` 表达式内部使用反斜杠 `\`。
- 依赖可选包（如 `fastapi`、`httpx`、`sqlite_vec`）的单测必须使用 `@unittest.skipUnless(...)` 保护，确保裸跑 `python3 -m unittest discover -s tests` 始终全绿。
