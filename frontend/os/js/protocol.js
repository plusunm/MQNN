/* MQNN Frontend OS v1.0 — Telemetry Protocol Layer (中文标签) */

const MQNN = (() => {
  const LABELS = {
    step_id: "步编号",
    timestamp: "时间戳",
    mode: "运行模式",
    paused: "已暂停",
    proposals: "提案列表",
    semantic: "语义标注",
    core: "认知核融合",
    l5: "L5 安全门",
    execution: "执行结果",
    learning: "学习更新",
    memory: "记忆检索",
    world_model: "世界模型",
    telemetry: "系统遥测",
    audit: "审计账本",
    source: "来源",
    action: "动作",
    confidence: "置信度",
    risk: "风险",
    fusion: "融合方式",
    substitution: "动作替换",
    credit: "信用分配",
    td_error: "时序差分误差",
    retrieved: "检索节点数",
    drift: "策略漂移",
    core_match: "核-执行一致率",
    pass: "通过",
    deny: "拒绝",
    fallback: "回退",
    substitute: "替换",
    connected: "已连接",
    disconnected: "未连接",
    waiting: "等待数据…",
  };

  const SOURCE_ZH = {
    planner: "规划器",
    policy: "策略网络",
    mcts: "MCTS",
    semantic: "语义核",
    goal: "目标信号",
    cognitive_core: "认知核",
  };

  const NAV = [
    { href: "/os/index.html", label: "总览中枢", icon: "◎" },
    { href: "/os/pages/stream.html", label: "步流监视", icon: "≡" },
    { href: "/os/pages/timeline.html", label: "认知时间线", icon: "▤" },
    { href: "/os/pages/graph.html", label: "决策关系图", icon: "◇" },
    { href: "/os/pages/proposals.html", label: "推理与提案", icon: "◈" },
    { href: "/os/pages/authority.html", label: "权限组成条", icon: "▥" },
    { href: "/os/pages/l5.html", label: "L5 风险面板", icon: "⚖" },
    { href: "/os/pages/execution.html", label: "执行追踪", icon: "▶" },
    { href: "/os/pages/learning.html", label: "学习检查器", icon: "↗" },
    { href: "/os/pages/world.html", label: "世界模型工厂", icon: "◉" },
    { href: "/os/pages/memory.html", label: "记忆追溯", icon: "◫" },
    { href: "/os/pages/latent.html", label: "潜空间视图", icon: "○" },
    { href: "/os/pages/telemetry.html", label: "治理遥测", icon: "▦" },
    { href: "/os/pages/audit.html", label: "审计回放", icon: "☰" },
  ];

  const state = {
    connected: false,
    lastEvent: null,
    canonical: null,
    history: [],
    events: [],
  };

  const listeners = new Set();

  function emit() {
    listeners.forEach((fn) => fn(state));
  }

  function subscribe(fn) {
    listeners.add(fn);
    fn(state);
    return () => listeners.delete(fn);
  }

  function ingest(msg) {
    if (!msg || typeof msg !== "object") return;
    state.lastEvent = msg;
    if (msg.event === "step_end" || msg.event === "step_snapshot") {
      const c = msg.data?.step_id != null ? msg.data : msg.canonical;
      if (c) {
        state.canonical = c;
        if (!state.history.length || state.history[state.history.length - 1].step_id !== c.step_id) {
          state.history.push(c);
          if (state.history.length > 200) state.history.shift();
        } else {
          state.history[state.history.length - 1] = c;
        }
      }
    } else if (msg.canonical) {
      state.canonical = msg.canonical;
    }
    if (msg.event && msg.event !== "step_snapshot") {
      state.events.push(msg);
      if (state.events.length > 500) state.events.shift();
    }
    emit();
  }

  async function pollCanonical() {
    try {
      const r = await fetch("/state/canonical");
      if (!r.ok) return;
      ingest(await r.json());
    } catch (_) {}
  }

  function startPollFallback(ms = 500) {
    pollCanonical();
    setInterval(pollCanonical, ms);
  }

  function wsUrl() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${location.host}/ws/os`;
  }

  function connect() {
    startPollFallback(500);
    const ws = new WebSocket(wsUrl());
    ws.onopen = () => {
      state.connected = true;
      emit();
    };
    ws.onclose = ws.onerror = () => {
      state.connected = false;
      emit();
      setTimeout(connect, 2000);
    };
    ws.onmessage = (ev) => {
      try {
        ingest(JSON.parse(ev.data));
      } catch (_) {}
    };
    return ws;
  }

  async function api(path, body) {
    const opt = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
    const r = await fetch(path, opt);
    return r.json();
  }

  function fmt(n, d = 3) {
    if (n == null || Number.isNaN(n)) return "—";
    return Number(n).toFixed(d);
  }

  function pct(n) {
    return `${(Number(n || 0) * 100).toFixed(1)}%`;
  }

  function bar(label, value, max = 1, color = "#3b82f6") {
    const w = Math.max(0, Math.min(100, (Number(value) / max) * 100));
    return `<div class="bar-row"><span class="bar-label">${label}</span><div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${color}"></div></div><span class="bar-val">${fmt(value, 2)}</span></div>`;
  }

  function kv(label, value) {
    return `<div class="kv"><span class="kv-k">${label}</span><span class="kv-v">${value ?? "—"}</span></div>`;
  }

  function badge(text, tone = "ok") {
    return `<span class="badge badge-${tone}">${text}</span>`;
  }

  return { LABELS, SOURCE_ZH, NAV, state, subscribe, connect, ingest, api, fmt, pct, bar, kv, badge };
})();

window.MQNN = MQNN;
