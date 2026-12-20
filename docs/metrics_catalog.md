# 迷你数仓指标口径与元数据手册（Semantic Layer）

> 本文档是 Text-to-SQL 取数 Agent 的唯一权威口径来源。生成任何取数 SQL 前，必须先核对本文档中的过滤条件与计算公式。

## 1. 表清单与关联关系

数据库引擎：SQLite（本地文件路径：`data/warehouse.db`）

### 1.1 事实表：`dwd_orders`（订单明细表）
| 字段名 | 类型 | 含义 | 备注 / 枚举说明 |
| :--- | :--- | :--- | :--- |
| `order_id` | TEXT | 订单唯一 ID | 主键 |
| `order_date` | TEXT | 业务下单日期 | 格式 `YYYY-MM-DD`，统计口径按此字段聚合 |
| `user_id` | TEXT | 下单用户 ID | — |
| `store_id` | TEXT | 门店/渠道 ID | 关联 `dim_store.store_id` |
| `amount` | REAL | 订单金额（元） | 单位：人民币元 |
| `status` | TEXT | 订单状态 | `paid`（已支付成交）、`refunded`（已退款）、`cancelled`（已取消）、`unpaid`（未支付） |
| `is_test` | INTEGER | 是否测试订单 | `0` = 真实业务订单；`1` = 内部压测/测试单（**所有业务指标必须过滤 `is_test = 0`**） |

### 1.2 维度表：`dim_store`（门店与渠道维表）
| 字段名 | 类型 | 含义 | 备注 / 枚举说明 |
| :--- | :--- | :--- | :--- |
| `store_id` | TEXT | 门店 ID | 主键，与 `dwd_orders.store_id` 关联 |
| `store_name` | TEXT | 门店名称 | 如 `北京朝阳旗舰店` |
| `city` | TEXT | 所在城市 | 如 `北京`、`上海`、`深圳` |
| `channel` | TEXT | 销售渠道 | `APP`、`MiniProgram`（小程序）、`Offline`（线下） |

---

## 2. 官方指标口径定义（必须严格遵守）

| 指标名称 | 别名 | 权威计算公式 | 必带过滤条件 |
| :--- | :--- | :--- | :--- |
| **成交净 GMV** | GMV / 成交额 | `ROUND(SUM(o.amount), 2)` | `o.is_test = 0 AND o.status = 'paid'` |
| **有效成交订单量** | 成交单量 / 有效单量 | `COUNT(DISTINCT o.order_id)` | `o.is_test = 0 AND o.status = 'paid'` |
| **退款金额** | 退款额 | `ROUND(SUM(o.amount), 2)` | `o.is_test = 0 AND o.status = 'refunded'` |
| **客单价（AOV）** | 笔单价 | `ROUND(SUM(o.amount) * 1.0 / COUNT(DISTINCT o.order_id), 2)` | `o.is_test = 0 AND o.status = 'paid'` |
| **日环比增长率（DoD）** | 环比 | `ROUND((当日值 - 前一日值) * 100.0 / 前一日值, 2)` | 分子分母均使用相同官方口径 |

### 常见口径避坑红线
1. **严禁漏掉 `is_test = 0`**：表中存在大额压测单（如 `8888.00`、`9999.00` 元），漏过滤会导致 GMV 虚高近 10 倍。
2. **严禁把 `refunded` / `cancelled` / `unpaid` 算入成交净 GMV**：默认问“GMV”时统一指**成交净 GMV（`status = 'paid'`）**；若用户未问退款但当日有退款，可在备注中补充说明已按口径剔除退款单。
3. **关于“昨天 / 最新一天”日期处理**：如果用户说“昨天”或“最近一天”，先查 `SELECT MAX(order_date) FROM dwd_orders` 确认库中最新业务日期，并在回答中明确写出具体日期。

---

## 3. 标准 SQL 参考示例

按渠道统计指定日期的成交净 GMV 与有效单量：

```sql
SELECT
    s.channel,
    COUNT(DISTINCT o.order_id) AS valid_orders,
    ROUND(SUM(o.amount), 2) AS net_gmv
FROM dwd_orders AS o
JOIN dim_store AS s
    ON o.store_id = s.store_id
WHERE o.order_date = '2026-12-19'
  AND o.is_test = 0
  AND o.status = 'paid'
GROUP BY s.channel
ORDER BY net_gmv DESC;
```
