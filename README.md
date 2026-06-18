# MQNN Frontend OS

## Cognitive Visualization System for Memory-Driven AI

> A full-stack observability + cognition rendering layer for multi-module AI systems.

[![Repository](https://img.shields.io/badge/GitHub-plusunm%2FMQNN-blue)](https://github.com/plusunm/MQNN)

---

## Overview

MQNN Frontend OS is a **real-time cognitive visualization system** designed to expose the internal decision-making process of AI systems in a structured, interpretable, and replayable format.

Instead of treating AI as a black box, MQNN Frontend OS turns it into a:

> **streaming, inspectable, and debuggable cognitive engine**

Every decision is rendered as a traceable timeline of:

- proposals
- synthesis
- safety evaluation
- execution
- learning updates

---

## Why this system exists

Modern AI systems suffer from:

- opaque decision-making
- untraceable reasoning chains
- no execution-level audit
- weak learning observability

MQNN Frontend OS introduces a **Cognitive Transparency Layer (CTL)** — it exposes *how decisions are formed*, not just what is output.

---

## System Architecture

```
MQNN Backend Engine (Python loop)
        ↓
Telemetry Protocol Layer (canonical JSON + WebSocket)
        ↓
Cognitive Render Layer (frontend/os/js)
        ↓
Frontend Visualization OS (13 module pages)
```

**Repository layout**

| Path | Role |
|------|------|
| `main.py` | Production entry — FastAPI + background cognitive loop |
| `core/loop.py` | Agent OS heartbeat (observe → encode → decide → execute → learn) |
| `utils/step_serializer.py` | Flat telemetry → canonical step schema |
| `api/websocket_os.py` | Real-time event stream `ws://host:port/ws/os` |
| `frontend/os/` | **Frontend OS** — cognitive projection UI (Chinese labels) |
| `frontend/dashboard/` | Legacy control tower |
| `config/default.yaml` | Runtime configuration |

---

## What is visualized?

MQNN Frontend OS exposes **7 core cognitive subsystems**:

### 1. Decision System

- Planner proposals
- Semantic bias signals
- CognitiveCore weighted fusion
- Final action selection

### 2. Safety System

- L5 risk evaluation
- Action substitution logic
- Fallback / deny decisions

### 3. Learning System

- TD(λ) credit assignment
- Policy updates (executed-action binding)
- Reward decomposition

### 4. Memory System

- Top-K retrieval results
- Latent similarity matching (O(n) cosine)
- Episodic graph export

### 5. World Model

- Factory entry: `core/world_model.py` → torch / numpy RSSM
- Latent encoding, stochastic predictions, uncertainty

### 6. Execution System

- Environment actions
- Execution outcomes
- Sampled vs executed comparison

### 7. Observability System

- Three ledgers (Decision / Authority / Learning)
- Governance metrics (substitution rate, match rates)
- Full step trace + replay payload

---

## Key Feature: Full Cognitive Trace

Each step is serialized into a structured timeline:

```json
{
  "step_id": 1024,
  "proposals": [...],
  "semantic": {...},
  "core": { "fusion_type": "weighted_argmax", "scores": {...} },
  "l5": { "risk": 0.23, "decision": "pass", "substitution": false },
  "execution": {...},
  "learning": {...},
  "memory": {...},
  "world_model": { "factory": {...} },
  "telemetry": {...}
}
```

Enables: replay debugging · training analysis · cognitive interpretation · safety auditing

---

## Frontend Capabilities

| Module | URL | Description |
|--------|-----|-------------|
| Overview | `/os/` | Hub + governance summary |
| Step stream | `/os/pages/stream.html` | Recent step flow |
| Cognitive timeline | `/os/pages/timeline.html` | Proposal → core → L5 → execute → learn |
| Decision graph | `/os/pages/graph.html` | Source → CognitiveCore → L5 → execute |
| World model factory | `/os/pages/world.html` | `world_model.py` entry + RSSM runtime |
| L5 panel | `/os/pages/l5.html` | Risk + substitution |
| Learning inspector | `/os/pages/learning.html` | Credit / TD error |
| Memory explorer | `/os/pages/memory.html` | Top-K + graph |
| Audit replay | `/os/pages/audit.html` | Three-ledger JSON |

All UI labels are in **Chinese**; protocol schema is English-keyed for tooling.

---

## Streaming Architecture

```
Backend → WebSocket /ws/os → Frontend Store → Render Engine
         REST /state/canonical (poll fallback)
```

**WebSocket event types**

- `step_start`
- `proposal`
- `semantic`
- `core_fusion`
- `l5_gate`
- `execution`
- `learning_update`
- `memory`
- `world_model`
- `telemetry`
- `step_end`
- `step_snapshot` (heartbeat)

---

## Quick Start

### Requirements

- Python 3.10+
- See `requirements.txt` (PyTorch optional — UI server defaults to **numpy** backend for responsiveness)

### Install & run

```bash
git clone https://github.com/plusunm/MQNN.git
cd MQNN
pip install -r requirements.txt
python main.py
```

Open in browser:

- **Frontend OS:** http://127.0.0.1:8765/os/
- **API docs:** http://127.0.0.1:8765/docs
- **WebSocket:** ws://127.0.0.1:8765/ws/os

### Headless training

```bash
python main.py --train --steps 1000
```

### Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Long / torch smoke tests (optional):

```bash
set MQNN_LONG_TEST=1
set MQNN_TORCH_TEST=1
python -m unittest tests.test_stability_1000 -v
```

---

## Design Philosophy

> **If a system cannot explain its decision step-by-step, it is not observable enough to be trusted.**

We treat AI systems as **cognitive processes**, not black-box APIs.

---

## Tech Stack (reference implementation)

| Layer | Stack |
|-------|--------|
| Backend | Python · FastAPI · uvicorn · numpy/torch RSSM |
| Protocol | `utils/step_serializer.py` · canonical JSON v1.0 |
| Frontend OS | Vanilla HTML/CSS/JS · Canvas · WebSocket |
| Experimental | React + Vite under `frontend/` (dev-only) |

---

## Use Cases

- AI agent debugging
- Reinforcement learning research
- Cognitive architecture experiments
- Safety / alignment auditing
- Memory system evaluation
- Multi-module agent observability

---

## Future Direction

- Replay system (decision video playback)
- Multi-agent comparative cognition view
- Temporal reasoning heatmaps
- External env adapters (webhook ingest)
- Distributed cognitive tracing

---

## Status

> **Experimental Cognitive OS Layer**  
> Version: **v1.0** (Telemetry-first architecture)  
> Architecture: **B+ unified synthesis funnel** + L5 substitution gate (frozen control plateau)

Internal engineering ledger: `ACCOUNTING_LEDGER.md` · Architecture index: `architecture.py`

---

## Summary

MQNN Frontend OS transforms AI from an **input → output system** into an **observable cognitive process engine**.

Every decision becomes:

- visible
- traceable
- replayable
- debuggable

---

## License

See repository license file. If none is present, contact the maintainer before commercial use.
