"""Frontend OS WebSocket — canonical step protocol stream."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from fastapi import WebSocket, WebSocketDisconnect

from utils.step_serializer import wrap_snapshot

if TYPE_CHECKING:
    from core.loop import MQNNLoop


async def websocket_os_endpoint(
    websocket: WebSocket,
    loop: "MQNNLoop",
    interval_ms: int = 50,
    *,
    emit_events: bool = True,
) -> None:
    await websocket.accept()
    last_step = -1
    try:
        # 连接后立即推送当前快照，避免首步 torch 计算期间 UI 空白
        raw = loop.get_telemetry()
        await websocket.send_text(json.dumps(wrap_snapshot(raw), ensure_ascii=False))
        last_step = int(raw.get("step", 0))
        while True:
            raw = loop.get_telemetry()
            step = int(raw.get("step", 0))
            snapshot = wrap_snapshot(raw, emit_events=emit_events and step != last_step)
            if step != last_step:
                last_step = step
                if emit_events and snapshot.get("events"):
                    for evt in snapshot["events"]:
                        await websocket.send_text(json.dumps(evt, ensure_ascii=False))
                else:
                    await websocket.send_text(json.dumps(snapshot, ensure_ascii=False))
                await asyncio.sleep(interval_ms / 1000.0)
                continue
            await websocket.send_text(json.dumps(snapshot, ensure_ascii=False))
            await asyncio.sleep(interval_ms / 1000.0)
    except WebSocketDisconnect:
        return
    except Exception:
        await websocket.close()
