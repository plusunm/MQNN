import React, { useEffect, useState } from "react";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

const API = import.meta.env.VITE_API || "http://127.0.0.1:8765";
const MODE_ZH = { run: "运行", train: "训练", explore: "探索" };

async function post(path, body) {
  await fetch(`${API}${path}`, {
    method: "POST",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
}

function Chart({ data, color, label }) {
  const pts = (data || []).map((v, i) => ({ i, v }));
  return (
    <div style={{ height: 140 }}>
      <h3>{label}</h3>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={pts}>
          <XAxis dataKey="i" hide />
          <YAxis tick={{ fontSize: 10 }} />
          <Tooltip />
          <Line type="monotone" dataKey="v" stroke={color} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function App() {
  const [data, setData] = useState({ step: 0 });

  useEffect(() => {
    const ws = new WebSocket(API.replace("http", "ws") + "/ws");
    ws.onmessage = (ev) => setData(JSON.parse(ev.data));
    return () => ws.close();
  }, []);

  const mode = MODE_ZH[data.mode] || data.mode || "运行";

  return (
    <div style={{ padding: 16, fontFamily: '"Microsoft YaHei", "Segoe UI", sans-serif' }}>
      <h1>MQNN Agent OS v1 控制台</h1>
      <p>步数 {data.step} · 模式 {mode} · 即时奖励 {(data.reward || 0).toFixed(3)}</p>
      <div style={{ display: "flex", gap: 8, marginBottom: 12, flexWrap: "wrap" }}>
        <button onClick={() => post("/start")}>启动</button>
        <button onClick={() => post("/pause")}>暂停</button>
        <button onClick={() => post("/resume")}>继续</button>
        <button onClick={() => post("/set_mode", { mode: "run" })}>运行模式</button>
        <button onClick={() => post("/set_mode", { mode: "train" })}>训练模式</button>
        <button onClick={() => post("/set_mode", { mode: "explore" })}>探索模式</button>
      </div>
      <Chart data={data.reward_history} color="#22c55e" label="奖励曲线" />
      <Chart data={data.loss_history} color="#f97316" label="世界模型损失" />
      <Chart data={data.entropy_history} color="#a855f7" label="策略熵" />
    </div>
  );
}
