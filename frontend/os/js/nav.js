function mountNav(activeFile) {
  const sidebar = document.getElementById("sidebar");
  const topbar = document.getElementById("topbar");
  if (!sidebar || !topbar) return;

  const links = MQNN.NAV.map((n) => {
    const file = n.href.split("/").pop();
    const active = activeFile === file || activeFile.endsWith(file);
    return `<a class="nav-link${active ? " active" : ""}" href="${n.href}"><span class="nav-icon">${n.icon}</span>${n.label}</a>`;
  }).join("");

  sidebar.innerHTML = `
    <div class="brand">
      <div class="brand-title">MQNN Frontend OS</div>
      <div class="brand-sub">认知显影层 v1.0</div>
    </div>
    <nav class="nav-links">${links}</nav>
    <div class="sidebar-foot">
      <div id="connDot" class="conn-dot bad"></div>
      <span id="connText">连接中…</span>
    </div>`;

  topbar.innerHTML = `
    <div class="topbar-title" id="pageTitle">—</div>
    <div class="topbar-actions">
      <button type="button" onclick="ctl('/start')">启动</button>
      <button type="button" class="sec" onclick="ctl('/pause')">暂停</button>
      <button type="button" class="sec" onclick="ctl('/resume')">继续</button>
      <button type="button" class="sec" onclick="ctl('/reset')">重置</button>
      <span id="modeBadge" class="mode-badge">—</span>
      <span id="stepBadge" class="step-badge">步 0</span>
    </div>`;

  MQNN.subscribe((s) => {
    const dot = document.getElementById("connDot");
    const txt = document.getElementById("connText");
    const mode = document.getElementById("modeBadge");
    const step = document.getElementById("stepBadge");
    if (dot) dot.className = `conn-dot ${s.connected ? "ok" : "bad"}`;
    if (txt) txt.textContent = s.connected ? MQNN.LABELS.connected : MQNN.LABELS.disconnected;
    const c = s.canonical;
    if (c && mode) mode.textContent = c.mode_zh || c.mode || "—";
    if (c && step) step.textContent = `${MQNN.LABELS.step_id} ${c.step_id}`;
  });
}

async function ctl(path) {
  await MQNN.api(path);
}

document.addEventListener("DOMContentLoaded", () => {
  MQNN.connect();
});
