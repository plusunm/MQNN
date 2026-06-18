/* MQNN Frontend OS — Cognitive Render Layer (各模块渲染) */

const Render = {
  overview(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}<br><span class="muted">请确认通过 http://127.0.0.1:8765/os/ 打开，且后端已启动</span></div>`;
    if (!c.step_id) return `<div class="empty">后端已连接，正在等待首步数据…<br><span class="muted">点击顶部「启动」或稍候</span></div>`;
    const tel = c.telemetry || {};
    return `
      <div class="grid-3">
        <section class="card"><h3>当前步摘要</h3>
          ${MQNN.kv("步编号", c.step_id)}
          ${MQNN.kv("运行模式", c.mode_zh)}
          ${MQNN.kv("最终动作", c.execution?.final_action)}
          ${MQNN.kv("即时奖励", MQNN.fmt(c.execution?.total_reward))}
          ${MQNN.kv("累计奖励", MQNN.fmt(c.execution?.cumulative_reward))}
        </section>
        <section class="card"><h3>认知链状态</h3>
          ${MQNN.kv("语义方向", c.semantic?.direction_zh || c.semantic?.direction)}
          ${MQNN.kv("认知核主导", c.core?.dominant_source_zh)}
          ${MQNN.kv("L5 决策", c.l5?.decision_zh)}
          ${MQNN.kv("是否替换", c.l5?.substitution ? "是" : "否")}
        </section>
        <section class="card"><h3>治理指标</h3>
          ${MQNN.kv("L5 替换率", MQNN.pct(tel.l5_substitution_rate))}
          ${MQNN.kv("核-执行一致", MQNN.pct(tel.core_match))}
          ${MQNN.kv("采样-执行一致", MQNN.pct(tel.sampled_match))}
          ${MQNN.kv("完成度分", tel.scorecard?.completion_score)}
          ${MQNN.kv("收敛度分", tel.scorecard?.convergence_score)}
        </section>
      </div>
      <div class="grid-2" style="margin-top:12px">
        <section class="card"><h3>能力暴露（7 大类）</h3>
          <ul class="cap-list">
            <li>推理与决策 — 认知核加权融合 · 规划器 · 语义偏置 · L5 门</li>
            <li>学习能力 — TD(λ) · 仅执行动作策略梯度 · 四因子奖励</li>
            <li>世界建模 — RSSM 潜编码 · 不确定性 · 奖励预测</li>
            <li>记忆能力 — 余弦 O(n) 检索 · 时序图缓冲</li>
            <li>安全控制 — L5 替换门 · 拒绝/回退/空闲</li>
            <li>可观测 — 三账本 · 治理追踪 · 步迹记录</li>
            <li>执行 — 环境步进 · 缓冲提交 · 随机采样</li>
          </ul>
        </section>
        <section class="card"><h3>模块入口</h3>
          <div class="chip-grid">${MQNN.NAV.slice(1).map((n) => `<a class="chip" href="${n.href}">${n.label}</a>`).join("")}</div>
        </section>
      </div>`;
  },

  stream(history) {
    const rows = (history || []).slice(-30).reverse();
    if (!rows.length) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    return `<div class="stream-list">${rows
      .map(
        (s) => `<div class="stream-row">
          <span class="stream-step">#${s.step_id}</span>
          <span>${s.execution?.final_action || "—"}</span>
          <span class="muted">${s.core?.dominant_source_zh || ""}</span>
          <span class="muted">${s.l5?.decision_zh || ""}</span>
          <span>${MQNN.fmt(s.execution?.total_reward, 2)}</span>
        </div>`
      )
      .join("")}</div>`;
  },

  timeline(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const phases = [
      ["提案阶段", (c.proposals || []).map((p) => `${p.source_zh}:${p.action} (${MQNN.fmt(p.confidence, 2)})`).join(" · ") || "无"],
      ["语义标注", `${c.semantic?.direction_zh || c.semantic?.direction} — ${c.semantic?.annotation || ""}`],
      ["认知核融合", `${c.core?.fusion_type_zh} → ${c.core?.selected_action} (置信 ${MQNN.fmt(c.core?.confidence, 2)})`],
      ["L5 安全门", `${c.l5?.decision_zh} · 风险 ${MQNN.fmt(c.l5?.risk, 2)} · 替换 ${c.l5?.substitution ? "是" : "否"}`],
      ["环境执行", `${c.execution?.final_action} · 奖励 ${MQNN.fmt(c.execution?.total_reward, 2)}`],
      ["学习更新", `信用 ${MQNN.fmt(c.learning?.credit, 2)} · TD误差 ${MQNN.fmt(c.learning?.td_error, 2)} · 策略更新 ${c.learning?.policy_update ? "是" : "否"}`],
    ];
    return `<div class="timeline"><div class="tl-head">步 ${c.step_id}</div>${phases
      .map(
        ([title, body], i) => `<div class="tl-item"><div class="tl-dot">${i + 1}</div><div class="tl-body"><div class="tl-title">${title}</div><div class="tl-text">${body}</div></div></div>`
      )
      .join("")}</div>`;
  },

  graph(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const sel = c.core?.selected_action || "?";
    return `<div class="graph-wrap"><svg viewBox="0 0 520 280" class="graph-svg">
      <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#64748b"/></marker></defs>
      <rect x="20" y="30" width="90" height="36" rx="6" class="g-node"/><text x="65" y="53" class="g-text">规划器</text>
      <rect x="20" y="90" width="90" height="36" rx="6" class="g-node"/><text x="65" y="113" class="g-text">记忆</text>
      <rect x="20" y="150" width="90" height="36" rx="6" class="g-node"/><text x="65" y="173" class="g-text">语义核</text>
      <rect x="20" y="210" width="90" height="36" rx="6" class="g-node"/><text x="65" y="233" class="g-text">策略/MCTS</text>
      <rect x="200" y="110" width="120" height="48" rx="8" class="g-core"/><text x="260" y="140" class="g-text-core">认知核</text>
      <rect x="380" y="50" width="100" height="40" rx="6" class="g-l5"/><text x="430" y="75" class="g-text">L5 门</text>
      <rect x="380" y="170" width="100" height="40" rx="6" class="g-exec"/><text x="430" y="195" class="g-text">执行</text>
      <line x1="110" y1="48" x2="200" y2="130" class="g-edge" marker-end="url(#arr)"/>
      <line x1="110" y1="108" x2="200" y2="134" class="g-edge" marker-end="url(#arr)"/>
      <line x1="110" y1="168" x2="200" y2="136" class="g-edge" marker-end="url(#arr)"/>
      <line x1="110" y1="228" x2="200" y2="138" class="g-edge" marker-end="url(#arr)"/>
      <line x1="320" y1="134" x2="380" y2="70" class="g-edge" marker-end="url(#arr)"/>
      <line x1="430" y1="90" x2="430" y2="170" class="g-edge" marker-end="url(#arr)"/>
      <text x="260" y="260" class="g-caption">选中动作：${sel}</text>
    </svg></div>`;
  },

  proposals(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const rows = (c.proposals || [])
      .map(
        (p) => `<tr><td>${p.source_zh}</td><td>${p.action}</td><td>${MQNN.fmt(p.logit, 2)}</td><td>${MQNN.fmt(p.confidence, 2)}</td><td>${MQNN.fmt(p.risk_score, 2)}</td></tr>`
      )
      .join("");
    return `<section class="card"><h3>提案列表</h3>
      <table class="tbl"><thead><tr><th>来源</th><th>动作</th><th>Logit</th><th>置信度</th><th>风险</th></tr></thead><tbody>${rows || `<tr><td colspan="5">无提案</td></tr>`}</tbody></table>
      <h3 style="margin-top:16px">语义偏置通道</h3>
      ${MQNN.kv("标注", c.semantic?.annotation)}
      ${MQNN.kv("方向", c.semantic?.direction_zh)}
      ${MQNN.kv("偏好动作", c.semantic?.preferred_action)}
      ${MQNN.kv("合成权重", MQNN.fmt(c.semantic?.weight, 2))}
    </section>`;
  },

  authority(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const map = c.core?.conflict_map || {};
    const bars = Object.entries(map)
      .map(([k, v]) => MQNN.bar(MQNN.SOURCE_ZH[k] || k, v, 1, "#6366f1"))
      .join("");
    return `<section class="card"><h3>步 ${c.step_id} 权限组成</h3>
      ${bars || MQNN.bar("认知核", c.core?.confidence, 1)}
      ${MQNN.kv("主导来源", c.core?.dominant_source_zh)}
      ${MQNN.kv("决策边际", MQNN.fmt(c.core?.decision_margin, 2))}
      ${MQNN.kv("冲突熵", MQNN.fmt(c.core?.conflict_entropy, 2))}
      ${MQNN.kv("L5 覆盖", c.l5?.override_by_l5 ? "是" : "否")}
    </section>`;
  },

  l5(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const tone = c.l5?.decision === "pass" ? "ok" : c.l5?.decision === "deny" ? "bad" : "warn";
    return `<section class="card"><h3>L5 风险面板</h3>
      ${MQNN.kv("风险分数", MQNN.fmt(c.l5?.risk, 2))}
      ${MQNN.kv("原始风险", MQNN.fmt(c.l5?.risk_raw, 2))}
      <div class="kv"><span class="kv-k">门控决策</span><span class="kv-v">${MQNN.badge(c.l5?.decision_zh, tone)}</span></div>
      ${MQNN.kv("动作替换", c.l5?.substitution ? "是" : "否")}
      ${MQNN.kv("替换前动作", c.l5?.action_before)}
      ${MQNN.kv("替换后动作", c.l5?.action_after)}
      ${MQNN.kv("Logit 塑形", c.l5?.allow_logit_shape ? "启用" : "禁用")}
      ${MQNN.kv("违规原因", c.l5?.violation || "无")}
    </section>`;
  },

  execution(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const e = c.execution || {};
    return `<section class="card"><h3>执行追踪</h3>
      ${MQNN.kv("最终动作", e.final_action)}
      ${MQNN.kv("动作索引", e.final_index)}
      ${MQNN.kv("采样动作", e.sampled_action || "—")}
      ${MQNN.kv("执行权威", e.execution_authority)}
      ${MQNN.kv("是否被 L5 替换", e.was_substituted ? "是" : "否")}
      ${MQNN.kv("环境任务奖励", MQNN.fmt(e.env_reward, 2))}
      ${MQNN.kv("总奖励", MQNN.fmt(e.total_reward, 2))}
      ${MQNN.kv("累计奖励", MQNN.fmt(e.cumulative_reward, 2))}
      ${MQNN.kv("回滚次数", e.rollbacks)}
      ${MQNN.kv("违规次数", e.violations)}
    </section>`;
  },

  learning(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const l = c.learning || {};
    return `<section class="card"><h3>学习检查器</h3>
      ${MQNN.kv("TD 误差", MQNN.fmt(l.td_error, 3))}
      ${MQNN.kv("信用分配", MQNN.fmt(l.credit, 3))}
      ${MQNN.kv("基线", MQNN.fmt(l.baseline, 3))}
      ${MQNN.kv("TD 信用", MQNN.fmt(l.td_credit, 3))}
      ${MQNN.kv("反事实信用", MQNN.fmt(l.cf_credit, 3))}
      <div class="kv"><span class="kv-k">策略更新</span><span class="kv-v">${l.policy_update ? MQNN.badge("已应用", "ok") : MQNN.badge("未更新", "muted")}</span></div>
      ${MQNN.kv("策略损失", MQNN.fmt(l.policy_loss, 4))}
      ${MQNN.kv("梯度绑定", l.log_prob_used_zh || "仅执行动作")}
      ${MQNN.kv("WM 损失", MQNN.fmt(l.wm_loss, 4))}
    </section>`;
  },

  world(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const w = c.world_model || {};
    const f = w.factory || {};
    const caps = (f.capabilities_zh || []).map((x) => `<span class="chip">${x}</span>`).join("");
    const metrics = Object.entries(f.metrics || {})
      .map(([k, v]) => MQNN.kv(k, MQNN.fmt(v, 4)))
      .join("");
    const imagined = (f.imagined_returns || []).map((r, i) => MQNN.kv(`想象步 ${i + 1} 预测奖励`, MQNN.fmt(r, 3))).join("");
    return `<div class="grid-2">
      <section class="card"><h3>工厂入口 · core/world_model.py</h3>
        ${MQNN.kv("工厂类", f.entry || "core.world_model.WorldModel")}
        ${MQNN.kv("中文名", f.entry_zh || "世界模型工厂")}
        ${MQNN.kv("实现类", f.implementation || "—")}
        ${MQNN.kv("解析后端", f.backend || "—")}
        ${MQNN.kv("观测维度", f.obs_dim)}
        ${MQNN.kv("潜变量维度", f.latent_dim)}
        ${MQNN.kv("动作维度", f.action_dim)}
        ${MQNN.kv("KL 系数 β", MQNN.fmt(f.kl_beta, 3))}
        ${MQNN.kv("EMA 系数 τ", MQNN.fmt(f.ema_tau, 4))}
        ${MQNN.kv("训练步数", f.train_steps)}
        <h4>能力清单</h4><div class="chip-grid">${caps || "—"}</div>
      </section>
      <section class="card"><h3>RSSM 运行时状态</h3>
        ${MQNN.kv("不确定性", MQNN.fmt(w.uncertainty, 3))}
        ${MQNN.kv("身份漂移", MQNN.fmt(w.drift, 3))}
        ${MQNN.kv("WM 训练损失", MQNN.fmt(w.wm_loss, 4))}
        ${MQNN.kv("后验范数", MQNN.fmt(f.posterior_norm, 3))}
        ${MQNN.kv("先验/EMA 范数", MQNN.fmt(f.prior_norm, 3))}
        ${MQNN.kv("EMA 锚范数", MQNN.fmt(f.ema_norm, 3))}
        ${MQNN.kv("认知/epistemic 奖励", MQNN.fmt(f.epistemic_reward, 3))}
        ${MQNN.kv("想象推演步数", f.imagined_horizon)}
        ${imagined}
        ${MQNN.kv("坍缩分数", MQNN.fmt(w.collapse_score, 3))}
        ${MQNN.kv("潜空间坍缩", w.collapsed ? "是" : "否")}
        ${MQNN.kv("坍缩原因", w.collapse_reason || "无")}
        <h4>损失分解</h4>${metrics || MQNN.kv("暂无", "—")}
        <canvas id="wmTraj" width="640" height="200"></canvas>
      </section>
    </div>`;
  },

  memory(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const m = c.memory || {};
    const tops = (m.top_similar || []).map((id, i) => `<div class="mem-row"><span>#${i + 1}</span><span>${id}</span></div>`).join("");
    return `<section class="card"><h3>记忆追溯</h3>
      ${MQNN.kv("检索方式", m.retrieval_type_zh)}
      ${MQNN.kv("检索节点数", m.retrieved_nodes)}
      <h4>Top-K 相似状态</h4><div class="mem-list">${tops || "无"}</div>
      <canvas id="memGraph" width="640" height="220" style="margin-top:12px"></canvas>
    </section>`;
  },

  latent(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    return `<section class="card"><h3>潜空间视图（二维投影）</h3>
      ${MQNN.kv("当前坐标", (c.input?.latent_2d || []).map((x) => MQNN.fmt(x, 2)).join(", "))}
      ${MQNN.kv("不确定性", MQNN.fmt(c.input?.uncertainty, 3))}
      <canvas id="latentCanvas" width="720" height="280"></canvas>
    </section>`;
  },

  telemetry(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const t = c.telemetry || {};
    const dist = t.dominant_source_distribution || {};
    const distBars = Object.entries(dist).map(([k, v]) => MQNN.bar(MQNN.SOURCE_ZH[k] || k, v, 1, "#22c55e")).join("");
    return `<section class="card"><h3>治理遥测仪表板</h3>
      ${MQNN.kv("L5 替换率", MQNN.pct(t.l5_substitution_rate))}
      ${MQNN.kv("核-执行一致率", MQNN.pct(t.core_match))}
      ${MQNN.kv("采样-执行一致率", MQNN.pct(t.sampled_match))}
      ${MQNN.kv("策略对齐漂移", MQNN.fmt(t.drift, 3))}
      ${MQNN.kv("架构状态", t.architecture_status)}
      ${MQNN.kv("架构阶段", t.architecture_phase)}
      <h4>主导来源分布</h4>${distBars || "—"}
      <h4>治理标志</h4><pre class="code">${JSON.stringify(t.governance_flags || [], null, 2)}</pre>
    </section>`;
  },

  audit(c) {
    if (!c) return `<div class="empty">${MQNN.LABELS.waiting}</div>`;
    const a = c.audit || {};
    return `<section class="card"><h3>审计回放</h3>
      <h4>当前步三账本</h4>
      <pre class="code scroll">${JSON.stringify(a.ledger || {}, null, 2)}</pre>
      <h4>最近步迹 (${(a.ledger_recent || []).length})</h4>
      <pre class="code scroll">${JSON.stringify(a.ledger_recent || [], null, 2)}</pre>
      <h4>规划器轨迹</h4>
      <pre class="code scroll">${JSON.stringify(a.planner_trace || [], null, 2)}</pre>
    </section>`;
  },

  drawLatent(c) {
    const canvas = document.getElementById("latentCanvas");
    if (!canvas || !c) return;
    const ctx = canvas.getContext("2d");
    const traj = c.world_model?.latent_trajectory || [];
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (traj.length < 2) return;
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    traj.forEach((p, i) => {
      const x = 40 + (p[0] + 1) * 0.5 * (canvas.width - 80);
      const y = 40 + (p[1] + 1) * 0.5 * (canvas.height - 80);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const last = traj[traj.length - 1];
    const lx = 40 + (last[0] + 1) * 0.5 * (canvas.width - 80);
    const ly = 40 + (last[1] + 1) * 0.5 * (canvas.height - 80);
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(lx, ly, 5, 0, Math.PI * 2);
    ctx.fill();
  },

  drawMemory(c) {
    const canvas = document.getElementById("memGraph");
    if (!canvas || !c) return;
    const ctx = canvas.getContext("2d");
    const nodes = c.memory?.nodes || [];
    const edges = c.memory?.edges || [];
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    nodes.forEach((n, i) => {
      const x = 30 + (i % 8) * 75;
      const y = 30 + Math.floor(i / 8) * 60;
      n._x = x;
      n._y = y;
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(x, y, 50, 28);
      ctx.fillStyle = "#93c5fd";
      ctx.font = "10px sans-serif";
      ctx.fillText(String(n.id || n.node_id || i).slice(0, 6), x + 4, y + 18);
    });
    ctx.strokeStyle = "#334155";
    edges.forEach((e) => {
      const s = nodes.find((n) => (n.id || n.node_id) === e.source);
      const t = nodes.find((n) => (n.id || n.node_id) === e.target);
      if (!s?._x || !t?._x) return;
      ctx.beginPath();
      ctx.moveTo(s._x + 25, s._y + 14);
      ctx.lineTo(t._x + 25, t._y + 14);
      ctx.stroke();
    });
  },
};

window.Render = Render;
