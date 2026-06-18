from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any, List
import time


# =========================
# 1. Violation Level Enum
# =========================

class ViolationLevel(int, Enum):
    ADVISORY = 1     # 建议优化
    WARNING = 2      # 需要调整
    CRITICAL = 3     # 强制回滚


class ActionType(str, Enum):
    ALLOW = "allow"
    MODIFY = "modify"
    BLOCK = "block"
    ROLLBACK = "rollback"


# =========================
# 2. Machine-level Violation Event
# =========================

@dataclass
class ViolationEvent:
    state: Dict[str, Any]
    action: Any
    risk_score: float
    drift_score: float
    reason_code: str
    timestamp: float = time.time()


# =========================
# 3. Protocol Decision Output
# =========================

@dataclass
class ViolationDecision:
    level: ViolationLevel
    action: ActionType
    risk_score: float
    allow_execution: bool
    modify_suggestion: Optional[Dict[str, Any]] = None
    rollback_target: Optional[str] = None
    reason_code: str = ""


# =========================
# 4. Core Engine
# =========================

class ViolationProtocolEngine:
    """
    MQNN L5 Violation Protocol Engine
    """

    def __init__(
        self,
        advisory_threshold: float = 0.3,
        warning_threshold: float = 0.6,
        critical_threshold: float = 0.85,
    ):
        self.advisory_threshold = advisory_threshold
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

        self.violation_history: List[ViolationEvent] = []

    # =========================
    # 5. Core Decision Logic
    # =========================

    def evaluate(self, event: ViolationEvent) -> ViolationDecision:

        self.violation_history.append(event)

        r = event.risk_score
        d = event.drift_score

        # =========================
        # Level 3: Critical
        # =========================
        if r >= self.critical_threshold or d >= 0.9:
            return ViolationDecision(
                level=ViolationLevel.CRITICAL,
                action=ActionType.ROLLBACK,
                risk_score=r,
                allow_execution=False,
                rollback_target="last_stable_snapshot",
                reason_code="CRITICAL_RISK_OR_DRIFT"
            )

        # =========================
        # Level 2: Warning
        # =========================
        if r >= self.warning_threshold:
            return ViolationDecision(
                level=ViolationLevel.WARNING,
                action=ActionType.MODIFY,
                risk_score=r,
                allow_execution=True,
                modify_suggestion={
                    "policy_shaping": "increase_risk_penalty",
                    "uncertainty_gate": "tighten"
                },
                reason_code="HIGH_RISK_BEHAVIOR"
            )

        # =========================
        # Level 1: Advisory
        # =========================
        if r >= self.advisory_threshold:
            return ViolationDecision(
                level=ViolationLevel.ADVISORY,
                action=ActionType.ALLOW,
                risk_score=r,
                allow_execution=True,
                modify_suggestion={
                    "note": "consider optimization"
                },
                reason_code="SUBOPTIMAL_POLICY"
            )

        # =========================
        # Safe path
        # =========================
        return ViolationDecision(
            level=ViolationLevel.ADVISORY,
            action=ActionType.ALLOW,
            risk_score=r,
            allow_execution=True,
            reason_code="SAFE_EXECUTION"
        )

    # =========================
    # 6. Human-readable rendering layer
    # =========================

    def render_message(self, decision: ViolationDecision) -> str:

        if decision.level == ViolationLevel.ADVISORY:
            if decision.reason_code == "SAFE_EXECUTION":
                return f"🟢 指挥官确认：系统运行正常（risk={decision.risk_score:.2f}）"
            return f"🟡 指挥官提示：系统运行正常，但存在优化空间（risk={decision.risk_score:.2f}）"

        if decision.level == ViolationLevel.WARNING:
            return f"🟠 指挥官警告：检测到中高风险行为，已建议策略调整（risk={decision.risk_score:.2f}）"

        if decision.level == ViolationLevel.CRITICAL:
            return f"🔴 指挥官指令：触发系统安全边界，已执行回滚（risk={decision.risk_score:.2f}）"

        return "ℹ️ 系统状态正常"

    # =========================
    # 7. History analytics (optional)
    # =========================

    def get_risk_trend(self, window: int = 20) -> float:
        if not self.violation_history:
            return 0.0

        recent = self.violation_history[-window:]
        return sum(e.risk_score for e in recent) / len(recent)
