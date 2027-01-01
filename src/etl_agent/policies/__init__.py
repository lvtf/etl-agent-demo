"""代码级安全护栏包（只读白名单、风险分级与审批拦截）。"""

from etl_agent.policies.permission import decide_acp_permission

__all__ = ["decide_acp_permission"]
