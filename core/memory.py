"""Vector + graph memory — Agent OS 唯一主入口 [Runtime A]

Capability truth (Completion audit):
  - O(n) full cosine scan over nodes (no ANN / FAISS)
  - Temporal edges only between consecutive updates
  - Not a semantic knowledge graph — see graph_export() for viz slice
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from core.state import Action, Latent, MemoryEdge, MemoryNode


class MemorySystem:
    def __init__(self, capacity: int = 256) -> None:
        self.capacity = capacity
        self.nodes: List[MemoryNode] = []
        self.edges: List[MemoryEdge] = []
        self._counter = 0

    def retrieve(self, latent: Latent, top_k: int = 8) -> List[MemoryNode]:
        if not self.nodes:
            return []
        scored = []
        for node in self.nodes:
            sim = _cosine(latent.vector, node.latent)
            scored.append((sim, node))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [n for _, n in scored[:top_k]]

    def update(self, latent: Latent, action: Action | None = None, reward: float = 0.0, step: int = 0) -> None:
        self._counter += 1
        node_id = f"m{self._counter}"
        node = MemoryNode(
            node_id=node_id,
            latent=latent.vector.copy(),
            reward=reward,
            step=step,
            action_id=action.action_id if action else "none",
        )
        self.nodes.append(node)
        if len(self.nodes) > 1:
            prev = self.nodes[-2]
            w = float(_cosine(prev.latent, node.latent))
            self.edges.append(MemoryEdge(source=prev.node_id, target=node_id, weight=w))
        if len(self.nodes) > self.capacity:
            self.nodes = self.nodes[-self.capacity :]
            keep = {n.node_id for n in self.nodes}
            self.edges = [e for e in self.edges if e.source in keep and e.target in keep]

    def graph_export(self) -> Tuple[List[dict], List[dict]]:
        nodes = [
            {
                "id": n.node_id,
                "reward": n.reward,
                "step": n.step,
                "action": n.action_id,
                "x": float(n.latent[0]) if len(n.latent) else 0.0,
                "y": float(n.latent[1]) if len(n.latent) > 1 else 0.0,
            }
            for n in self.nodes[-40:]
        ]
        edges = [
            {"source": e.source, "target": e.target, "weight": e.weight}
            for e in self.edges[-60:]
        ]
        return nodes, edges


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
