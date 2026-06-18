"""WebSocket real-time telemetry stream (~50ms)."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from fastapi import WebSocket, WebSocketDisconnect

if TYPE_CHECKING:
    from core.loop import MQNNLoop


async def websocket_endpoint(websocket: WebSocket, loop: "MQNNLoop", interval_ms: int = 50) -> None:
    await websocket.accept()
    try:
        while True:
            payload = loop.get_telemetry()
            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.close()
