"""FastAPI 控制塔 — MQNN Agent OS v1"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from core.loop import MQNNLoop


class ModeRequest(BaseModel):
    mode: str = Field(description="运行模式：run / train / explore")


class RewardWeightsRequest(BaseModel):
    task: float | None = Field(default=None, description="任务奖励权重")
    consistency: float | None = Field(default=None, description="一致性奖励权重")
    exploration: float | None = Field(default=None, description="探索奖励权重")
    epistemic: float | None = Field(default=None, description="认知/epistemic 奖励权重")


def create_app(loop: "MQNNLoop") -> FastAPI:
    app = FastAPI(
        title="MQNN Agent OS v1",
        description="MQNN 智能体操作系统 — REST 控制塔与实时状态接口",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", summary="健康检查", tags=["系统"])
    def health():
        return {"status": "ok", "status_zh": "正常", "step": loop.step_count}

    @app.get("/state", summary="获取当前遥测状态", tags=["系统"])
    def state():
        return loop.get_telemetry()

    @app.get("/state/canonical", summary="获取规范认知步快照", tags=["Frontend OS"])
    def state_canonical():
        from utils.step_serializer import wrap_snapshot

        return wrap_snapshot(loop.get_telemetry())

    @app.get("/state/history", summary="获取最近步历史（规范格式）", tags=["Frontend OS"])
    def state_history(limit: int = 50):
        from utils.step_serializer import serialize_step

        hist = getattr(loop, "telemetry_history", [])[-limit:]
        return {"steps": [serialize_step(h) for h in hist], "count": len(hist)}

    @app.post("/start", summary="启动运行", tags=["控制塔"])
    def start():
        loop.start()
        return {"ok": True, "paused": loop.paused, "message_zh": "已启动"}

    @app.post("/pause", summary="暂停", tags=["控制塔"])
    def pause():
        loop.pause()
        return {"ok": True, "paused": loop.paused, "message_zh": "已暂停"}

    @app.post("/resume", summary="继续运行", tags=["控制塔"])
    def resume():
        loop.resume()
        return {"ok": True, "paused": loop.paused, "message_zh": "已继续"}

    @app.post("/reset", summary="重置环境", tags=["控制塔"])
    def reset():
        loop.reset()
        return {"ok": True, "step": loop.step_count, "message_zh": "环境已重置"}

    @app.post("/rollback", summary="回滚至最近稳定快照", tags=["控制塔"])
    def rollback():
        ok = loop.rollback()
        return {
            "ok": ok,
            "rollbacks": loop.rollback_count,
            "message_zh": "已回滚" if ok else "无可用快照",
        }

    @app.post("/set_reward_weights", summary="修改奖励权重", tags=["控制塔"])
    def set_reward_weights(body: RewardWeightsRequest):
        weights = {k: v for k, v in body.model_dump().items() if v is not None}
        clamped = loop.set_reward_weights(weights)
        return {"ok": True, "weights": clamped, "message_zh": "奖励权重已更新（已 clamp）"}

    @app.post("/set_mode", summary="切换运行模式", tags=["控制塔"])
    def set_mode(body: ModeRequest):
        loop.set_mode(body.mode)
        mode_zh = {"run": "运行", "train": "训练", "explore": "探索"}.get(body.mode.lower(), body.mode)
        return {"ok": True, "mode": loop.mode.value, "mode_zh": mode_zh}

    @app.get("/observability/dashboard", summary="MQNN v0.7++ 观测 Dashboard JSON", tags=["观测"])
    def observability_dashboard():
        from observability.dashboard import build_dashboard

        return build_dashboard(loop.observability)

    @app.get("/observability/dashboard/html", summary="MQNN v0.7++ Mermaid Dashboard", tags=["观测"])
    def observability_dashboard_html():
        from fastapi.responses import HTMLResponse
        from observability.export import export_dashboard
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = export_dashboard(loop.observability, Path(tmp) / "dash.html", fmt="html")
            return HTMLResponse(path.read_text(encoding="utf-8"))

    return app
