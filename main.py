#!/usr/bin/env python3
"""
MQNN Agent OS v1 — 唯一生产入口 [Runtime A]

架构索引：architecture.py
收敛策略：PROJECT_GUARD.py · LEGACY_LOCK.txt

启动链路：
  main.py → MQNNLoop(core/loop.py) → 后台 step_once()
         → FastAPI(api/server.py) + WebSocket(api/websocket.py)
         → 控制台(frontend/dashboard/index.html)  ← legacy 控制塔
         → Frontend OS (frontend/os/index.html)  ← 认知显影层 v1.0
"""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PROJECT_GUARD import bootstrap

bootstrap()

from core.import_policy import enforce_module

import uvicorn
from fastapi import WebSocket
from fastapi.staticfiles import StaticFiles

from api.server import create_app
from api.websocket import websocket_endpoint
from api.websocket_os import websocket_os_endpoint
from core.loop import MQNNLoop
from training.train_mqnn import run_headless_train
from utils.config_loader import load_config

enforce_module(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="MQNN Agent OS v1 智能体操作系统")
    parser.add_argument("--config", default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--no-ui-hint", action="store_true")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Headless training mode (no FastAPI); runs MQNNTrainer harness",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Training steps when using --train (default: config train.steps)",
    )
    parser.add_argument(
        "--legacy-arbiter",
        action="store_true",
        help="Disable CognitiveCore; use legacy DecisionArbiter path (non-production / tests only)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    # UI 服务默认 numpy 后端，保证 WebSocket/API 不被 torch 单步计算拖死
    if not args.train and cfg.get("backend", "auto") == "auto":
        cfg["backend"] = "numpy"

    if args.legacy_arbiter:
        import warnings

        warnings.warn(
            "cognitive_core disabled: legacy arbiter path active (non-production)",
            UserWarning,
            stacklevel=1,
        )
        cfg.setdefault("convergence", {}).setdefault("cognitive_core", {})["enabled"] = False

    if args.train:
        return run_headless_train(cfg, steps=args.steps)

    host = args.host or cfg.get("api_host", "127.0.0.1")
    port = args.port or int(cfg.get("api_port", 8765))
    interval_ms = int(cfg.get("websocket_interval_ms", 50))

    loop = MQNNLoop(cfg)
    loop.start()

    bg = threading.Thread(target=loop.run_background, kwargs={"sleep_s": 0.05}, daemon=True)
    bg.start()

    app = create_app(loop)

    @app.websocket("/ws")
    async def ws_route(websocket: WebSocket):
        await websocket_endpoint(websocket, loop, interval_ms)

    @app.websocket("/ws/os")
    async def ws_os_route(websocket: WebSocket):
        await websocket_os_endpoint(websocket, loop, interval_ms, emit_events=True)

    dashboard_dir = ROOT / "frontend" / "dashboard"
    if dashboard_dir.exists():
        app.mount("/dashboard", StaticFiles(directory=str(dashboard_dir), html=True), name="dashboard")

    os_dir = ROOT / "frontend" / "os"
    if os_dir.exists():
        app.mount("/os", StaticFiles(directory=str(os_dir), html=True), name="frontend_os")

    print("=" * 60)
    print("MQNN Agent OS v1 已启动 [converged entrypoint]")
    print(f"  计算引擎：   {getattr(loop, 'backend_name', 'auto')}")
    print(f"  后端 API：   http://{host}:{port}")
    print(f"  接口文档：   http://{host}:{port}/docs")
    print(f"  实时通道：   ws://{host}:{port}/ws")
    print(f"  认知显影层： ws://{host}:{port}/ws/os")
    print(f"  控制塔：     http://{host}:{port}/dashboard/")
    print(f"  Frontend OS：http://{host}:{port}/os/")
    print("=" * 60)

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
