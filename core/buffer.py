"""Execution buffer + checkpoint stack — Agent OS 主路径 [Runtime A]

Spec 别名：execution_buffer.py → 本文件 core/buffer.py（ExecutionBuffer）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.state import Action


class ExecutionBuffer:
    def __init__(self, max_len: int = 256) -> None:
        self.max_len = max_len
        self.actions: List[Action] = []
        self.checkpoints: List[Dict[str, Any]] = []

    def commit(self, action: Action) -> Action:
        self.actions.append(action.clone())
        if len(self.actions) > self.max_len:
            self.actions = self.actions[-self.max_len :]
        return action

    def push_checkpoint(self, payload: Dict[str, Any]) -> None:
        self.checkpoints.append(payload)
        if len(self.checkpoints) > 20:
            self.checkpoints = self.checkpoints[-20:]

    def rollback(self) -> Optional[Dict[str, Any]]:
        if not self.checkpoints:
            return None
        return self.checkpoints[-1]

    def clear(self) -> None:
        self.actions.clear()
