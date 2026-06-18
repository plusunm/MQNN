"""MQNN v0.7++ dashboard export (JSON + HTML with Mermaid planner graph)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from observability.dashboard import build_dashboard
from observability.collector import ObservabilityCollector


def export_dashboard(
    collector: ObservabilityCollector,
    path: str | Path,
    *,
    fmt: Literal["json", "html"] = "json",
    stability_summary: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    dashboard = build_dashboard(collector, stability_summary=stability_summary)

    if fmt == "json":
        out.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        out.write_text(_render_html(dashboard), encoding="utf-8")

    return out


def _sparkline(values: list[float | int | None], width: int = 40) -> str:
    chars = "▁▂▃▄▅▆▇█"
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return "—"
    lo, hi = min(nums), max(nums)
    span = hi - lo or 1.0
    if len(nums) > width:
        stride = len(nums) / width
        nums = [nums[int(i * stride)] for i in range(width)]
    return "".join(chars[min(len(chars) - 1, int((v - lo) / span * (len(chars) - 1)))] for v in nums)


def _mermaid_label(text: str) -> str:
    clean = re.sub(r"[^\w\s\-./]", "", str(text))[:40].strip() or "unknown"
    return clean.replace('"', "")


def _planner_mermaid(planner_graph: list[dict[str, Any]], max_steps: int = 12) -> str:
    lines = ["graph LR"]
    subset = planner_graph[-max_steps:]
    for item in subset:
        step = item["step"]
        goal = _mermaid_label(item["nodes"][0]["label"])
        plan = _mermaid_label(item["nodes"][1]["label"])
        action = _mermaid_label(item["nodes"][2]["label"])
        g, p, a = f"g{step}", f"p{step}", f"a{step}"
        lines.append(f'  {g}["🎯 {goal}"] --> {p}["📋 {plan}"]')
        lines.append(f'  {p} --> {a}["⚡ {action}"]')
    return "\n".join(lines)


def _render_html(dashboard: dict[str, Any]) -> str:
    cf = dashboard["credit_flow"]
    rt = dashboard["risk_track"]
    ls = dashboard["learning_summary"]
    ss = dashboard.get("stability_summary", {})
    alerts = dashboard.get("alert_summary", {})
    planner_json = json.dumps(dashboard["planner_graph"], ensure_ascii=False)
    mermaid_src = _planner_mermaid(dashboard["planner_graph"])

    planner_rows = ""
    for item in dashboard["planner_graph"][-20:]:
        planner_rows += (
            f"<tr><td>{item['step']}</td>"
            f"<td>{item['nodes'][0]['label']}</td>"
            f"<td>{item['nodes'][1]['label']}</td>"
            f"<td>{item['nodes'][2]['label']}</td>"
            f"<td>{item['l5_level']}</td></tr>\n"
        )

    alert_rows = ""
    for code, count in alerts.get("by_code", {}).items():
        alert_rows += f"<tr><td>{code}</td><td>{count}</td></tr>\n"
    if not alert_rows:
        alert_rows = "<tr><td colspan='2'>No alerts</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <title>MQNN Dashboard {dashboard['version']}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f1117; color: #e6edf3; }}
    h1, h2 {{ color: #58a6ff; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin: 12px 0; }}
    .mono {{ font-family: ui-monospace, monospace; letter-spacing: 1px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #30363d; padding: 6px 10px; text-align: left; }}
    th {{ background: #21262d; }}
    .mermaid-wrap {{ overflow-x: auto; background: #0d1117; border-radius: 6px; padding: 12px; }}
  </style>
</head>
<body>
  <h1>MQNN {dashboard['layer']}</h1>
  <div class="card">
    <h2>Learning Summary</h2>
    <p>Steps: {ls['steps']} · Avg reward: {ls['avg_reward']:.3f} · Avg credit: {ls['avg_credit']:.3f} · Evolved: {ls['evolved_count']}</p>
  </div>
  <div class="card">
    <h2>Alerts</h2>
    <p>Total: {alerts.get('total', 0)}</p>
    <table>
      <tr><th>Code</th><th>Count</th></tr>
      {alert_rows}
    </table>
  </div>
  <div class="card">
    <h2>Credit Flow</h2>
    <p>reward <span class="mono">{_sparkline(cf['reward'])}</span></p>
    <p>credit <span class="mono">{_sparkline(cf['credit_stable'])}</span></p>
    <p>baseline <span class="mono">{_sparkline(cf['baseline'])}</span></p>
  </div>
  <div class="card">
    <h2>Risk Dual Track</h2>
    <p>raw <span class="mono">{_sparkline(rt['risk_raw'])}</span></p>
    <p>smoothed <span class="mono">{_sparkline(rt['risk_smoothed'])}</span></p>
  </div>
  <div class="card">
    <h2>Planner Decision Graph (Mermaid SVG)</h2>
    <div id="planner-data" data-graph='{planner_json.replace("'", "&#39;")}'></div>
    <div class="mermaid-wrap">
      <pre class="mermaid">{mermaid_src}</pre>
    </div>
  </div>
  <div class="card">
    <h2>Stability Summary</h2>
    <pre>{json.dumps(ss, indent=2, ensure_ascii=False)}</pre>
  </div>
  <div class="card">
    <h2>Planner Decisions (last 20)</h2>
    <table>
      <tr><th>Step</th><th>Goal</th><th>Plan</th><th>Action</th><th>L5</th></tr>
      {planner_rows}
    </table>
  </div>
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
  <script>
    mermaid.initialize({{ startOnLoad: true, theme: "dark", securityLevel: "loose" }});
  </script>
</body>
</html>"""
