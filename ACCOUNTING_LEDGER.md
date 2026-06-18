# MQNN_v1 补账总表（Accounting Ledger）

> **版本**：2026-06-18  
> **真源工程**：`D:\完美版\mqnn_v1\`  
> **唯一入口**：`main.py`（`--train` 为 headless 子模式，非第四套系统）  
> **主循环**：`core/loop.py` → `MQNNLoop.step_once()`

---

## Step 0：冻结规则（强制执行）

| 规则 | 说明 |
|------|------|
| ❌ 不允许新增「新架构设计」 | 不引入第四套 runtime、不新建平行 loop |
| ❌ 不允许重写 `core/loop.py` | 仅允许最小 patch（参数透传、done 标志等） |
| ❌ 不允许引入第三套系统 | 认知环 B / 治理环 C 保持隔离，不得并入 main |
| ❌ 不允许凭 Prompt 臆造模块 | 新建前必须 `grep` 确认不存在 |
| ✅ 补账 = 填 Split Point 缺口 | 不重写、只补接口 / wrapper / 统一入口 |

**FREEZE 模块（禁止重写）**

- `core/loop.py`
- `core/l5_kernel.py` / `l5_kernel_torch.py` / `l5_kernel_numpy.py`
- `core/world_model_torch.py`

---

## 补账三层（强制优先级）

| 层级 | 名称 | 目标 |
|------|------|------|
| 🥇 P0 | System Integrity Layer | loop 可执行、env/reward/credit/wm 不崩 |
| 🥈 P1 | Semantic Consistency Layer | credit/wm/train/memory 统一入口、无分裂 |
| 🥉 P2 | Capability Layer | MCTS、React UI、evolver 等能力补全 |

**最小闭环唯一标准**（完整 = 此链不断）：

```
observe → encode → memory → plan → act → reward → update
```

---

## 补账总表

| 模块 | 设计状态 | 实现状态 | 缺口 | 修复方式 | 优先级 |
|------|----------|----------|------|----------|--------|
| **loop** | Agent OS 14 步心跳 | `core/loop.py` 已接入 WM/Credit/L5/Memory/Buffer | 无结构性缺口 | **FREEZE — 禁止重写** | FREEZE |
| **l5_kernel** | 风险场 + 整形 + 违例学习 | 工厂 + torch/numpy，已接 loop | axiom enforcement 最小化 | `_check_hard_axioms` + violation hook | P5 ✅ |
| **env** | MockEnv step/reset | `env/mock_env.py` 可跑；已加 `done` + `max_episode_steps` | 无 Gym 式 `(s,r,done,info)` 四元组（loop 不需要） | 保持 dataclass 接口；episode 边界已够用 | P0 ✅ |
| **reward** | 四层加权 | `utils/reward_system.py` 完整 | 无 | 无需改动 | FREEZE |
| **world_model** | RSSM + factory | 工厂 `core/world_model.py` → torch/numpy；stub 在认知环 | **Split**：stub / numpy / torch 三轨；默认 `backend:auto` 走 torch 慢 | **P1**：文档标明唯一入口；train harness 可显式 `numpy` 做验收 | P1 |
| **world_model_stub** | v0.7 认知环占位 | `core/world_model_stub.py` | 非主路径 | 保留，标注 `[Runtime B only]`，不并入 factory | P1 文档 |
| **credit** | TD(λ) + counterfactual | **统一**：`core/credit.py` 主入口 + 内嵌 StableCreditProcessor | batch 已联动 offline_rl | **P1 ✅** | P1 ✅ |
| **credit_patch** | 稳定化 TD/CF mix | 逻辑已并入 `credit.py`；loop 不再双轨 `_credit_proc` | 无 | 已完成 | FREEZE |
| **planner** | MCTS + imagination | 启发式 + `rollout_mcts()` / `decide_with_mcts()` 扩展 | 主 loop 仍用 `decide()`；MCTS 可选 | loop 配置开关接 `decide_with_mcts` | P2 |
| **mcts_planner** | 潜空间 MCTS | UCB stub + planner 扩展 | 非完整树搜索 | 经 rollout_mcts 引用 | P4 ✅ |
| **memory** | 向量 + 图 | 主路径 `core/memory.py`（MemorySystem + graph_export） | **Split**：认知环 `graph_memory.py` 并行 | 主路径保持 MemorySystem；GraphMemory 标注 B 路径 | P1 文档 |
| **buffer** | execution_buffer | `core/buffer.py` commit/checkpoint/rollback | Spec 命名 `execution_buffer.py` | 文档别名映射，不改文件名 | P2 文档 |
| **training/wm_trainer** | WM 单步训练 | `training/world_model_train.py` 已接 loop TRAIN | 无 batch API | 复用现有；train orchestrator 调用即可 | P1 |
| **training/ppo** | PPO policy | `update_batch()` + `apply_noise()` 已补 | 非完整 PPO clip/value | 保持简化版，不重写 | P2 ✅ |
| **training/policy_evolver** | 策略进化 | `training/policy_evolver.py` | 默认关；`evolver.enable_in_train` | train_mqnn 可选接入 | P4 ✅ |
| **training/offline_rl** | offline harness | buffer + `apply_batch_credits()` | 与 credit batch 已联动 | train_mqnn 已调用 | P1 ✅ |
| **training/train_mqnn** | 训练编排器 | `training/train_mqnn.py` + `utils/train_config.py` | 验收 cfg harness_backend=numpy | `main.py --train` 默认 harness | P0 ✅ |
| **main.py** | 唯一入口 | API + `--train` headless | 无独立 `train_mqnn.py` 第二入口 | 保持单入口 + 子模式 | FREEZE |
| **observability** | 遥测 + collapse | collector + `latent_collapsed` 字段 | train 关 alerts | collapse_detector 已接 loop | P0 ✅ |
| **api/websocket** | 控制塔 | REST + WS + HTML dashboard | React experimental | HTML canonical（`ui.canonical`）+ 权重 UI | P2 ✅ |
| **patches/collapse_detector** | 潜空间坍缩检测 | `LatentCollapseDetector` | 仅遥测 → **Phase 5 已接控制** | collapse_controller | P5 ✅ |
| **decision_arbiter** | planner vs policy 融合 | `core/decision_arbiter.py` | — | loop 最小 hook | P5 ✅ |
| **budget_guard** | MCTS/train/evolver 预算 | `patches/budget_guard.py` | — | config `convergence.budget` | P5 ✅ |
| **collapse_controller** | 坍缩控制闭环 | `patches/collapse_controller.py` | — | block train + exploration scale | P5 ✅ |
| **cognitive_loop** | v0.7 认知闭环 | `core/cognitive_loop.py` 完整但未接 main | dict 级 plan/action；第三套 runtime | **隔离**：不并入主路径；测试独立 | FREEZE-B |
| **governed_loop** | L5 治理环 | `governed_loop.py` 类名冲突 `MQNNLoop` | 未接 main；dict state | **隔离**：仅 governance 测试用 | FREEZE-C |
| **tests Phase4** | 1000 步验收 | `tests/test_stability_1000.py` 已建 | **补账阶段不跑长测** | 验收时：`harness_backend=numpy` | P0 待验收 |
| **PROJECT_GUARD** | 收敛守卫 | 已生效 | 与 Runtime Prompt 路径冲突（文档层） | Ledger 声明真源，不改 Guard | P1 文档 |

---

## Split Points 汇总（必须优先补）

| Split Point | 文件 A | 文件 B（或 C） | 主 loop 用谁 | 补账动作 |
|-------------|--------|----------------|--------------|----------|
| **Credit** | `core/credit.py` | `core/credit_assigner.py` | **credit.py** | P1：主入口唯一；assigner → CognitiveCreditAssigner |
| **World Model** | `world_model.py` 工厂 | `world_model_stub.py` | **工厂 → torch/numpy** | P1：stub 不进入 factory；文档写清 |
| **Memory** | `memory.py` | `graph_memory.py` | **memory.py** | P1：文档标注 B 路径 |
| **Planner** | `planner.py` 启发式 | `mcts_planner.py` stub | **planner.py** | P2：扩展接口，不替换 |
| **Loop 类名** | `core/loop.py` MQNNLoop | `governed_loop.py` MQNNLoop | **core/loop.py** | 文档区分；禁止 merge |
| **L5 类名** | `l5_kernel.py` | `l5_violation_kernel.py` | **l5_kernel.py**（主） | 认知环独立使用 violation 版 |

---

## Grep 全项目结果（2026-06-18）

### 主 loop 实际 import 链（真源）

```
main.py / api/* / training/train_mqnn.py
  └── core.loop.MQNNLoop
        ├── core.credit.CreditAssigner          ← 主 credit
        ├── core.world_model.WorldModel         ← 工厂
        ├── core.l5_kernel.L5Kernel             ← 工厂
        ├── core.planner.Planner
        ├── core.memory.MemorySystem
        ├── core.buffer.ExecutionBuffer
        ├── training.world_model_train.WorldModelTrainer
        └── training.ppo.PPOPolicy
```

### 未接入 main.py 的模块（平行 runtime，非缺口）

| 模块 | 路径 | 用途 |
|------|------|------|
| CognitiveLoop | `core/cognitive_loop.py` | Runtime B |
| Governed MQNNLoop | `governed_loop.py` | Runtime C |
| MCTSPlanner | `core/mcts_planner.py` | 仅 B |
| GraphMemory | `core/graph_memory.py` | 仅 B |
| WM stub | `core/world_model_stub.py` | 仅 B |
| Cognitive credit | `core/credit_assigner.py` | 仅 B |

### 重复 / 同名类（智能体易误判）

| 类名 | 出现位置 | 主路径 |
|------|----------|--------|
| `MQNNLoop` | `core/loop.py`, `governed_loop.py` | `core/loop.py` |
| `CreditAssigner` | `core/credit.py`, `credit_assigner.py`（alias） | `core/credit.py` |
| `WorldModel` | 工厂, stub | 工厂 |
| `L5Kernel` | `l5_kernel.py`, `l5_violation_kernel.py` | `l5_kernel.py` |

### Stub / 轻量实现清单

| 文件 | 类型 |
|------|------|
| `core/world_model_stub.py` | 认知环 WM stub |
| `core/world_model_numpy.py` | numpy 降级 RSSM |
| `core/credit_assigner.py` | 认知环 credit stub |
| `core/mcts_planner.py` | MCTS placeholder |
| `training/offline_rl.py` | offline replay stub |
| `training/ppo.py` | 简化 PPO（非完整） |

---

## 补账执行顺序（严格执行）

### Phase 1 — 建账 + 摸底 ✅ 当前阶段

- [x] 建 `ACCOUNTING_LEDGER.md`
- [x] grep 全项目模块 / split / stub / loop 接入
- [ ] **停止长时测试**（1000 步 torch 不跑 CI）

### Phase 2 — 统一入口（P1，不重写）✅ 2026-06-18

- [x] `core/credit.py` = 唯一主 credit；内嵌 StableCreditProcessor；`MainCreditAssigner` export
- [x] `core/world_model.py` = 唯一 WM 入口；stub 文档隔离；`resolve_backend(harness=)`
- [x] `training/train_mqnn.py` + `utils/train_config.apply_harness_config`（numpy 验收）
- [x] observability：headless train 默认关 alerts
- [x] memory / planner 模块头标注 Runtime A/B 分裂

### Phase 3 — 最小闭环补缺（P2）— 补账进行中 2026-06-18

- [x] `planner.py` 补 `rollout_mcts()` + `decide_with_mcts()`（引用 mcts stub，不重写 planner）
- [x] credit batch ↔ `offline_rl.apply_batch_credits()` 联动
- [x] Runtime B 模块头标注（stub / graph_memory / mcts / buffer 别名）
- [x] loop 配置开关：`planner.use_mcts` → `decide_with_mcts`（默认 false）
- [x] **补账阶段不执行测试**（验收留待用户指令）

### Phase 4 — 能力扩展 ✅ 2026-06-18（补接口，不重写）

- [x] MCTS stub 升级 UCB 评分（`mcts_planner.py`，经 `planner.rollout_mcts` 引用）
- [x] `patches/collapse_detector.py` + loop 遥测字段 `latent_collapsed`
- [x] `training/ppo.update_batch()` + `training/policy_evolver.py`（train 可选，`evolver.enable_in_train`）
- [x] HTML Dashboard 补 `set_reward_weights` 控制（canonical UI 声明见 `config ui.canonical`）
- [x] React 线标记 `experimental`（不阻塞主路径）
- [ ] MCTS 完整树搜索 / React 全量六块 UI（Phase 4+，非当前补账范围）

### Phase 5 — 收敛层 ✅ 2026-06-18（对账落地，最小 patch）

- [x] `core/decision_arbiter.py` — planner/policy **logits 融合**
- [x] loop 最小 hook：arbiter + budget + collapse 控制（**未重写 loop 骨架**）
- [x] `patches/budget_guard.py` — MCTS sim / train / evolver 预算
- [x] `patches/collapse_controller.py` — 坍缩 → **block train** + exploration 衰减
- [x] `reward_weights_bounds` + API clamp（`/set_reward_weights`）
- [x] `l5_kernel_torch._check_hard_axioms` — 最小 enforcement
- [x] `tests/test_decision_arbiter.py`

### Phase 6 — Ledger OS ✅ 2026-06-18（审计补账，不改控制流）

- [x] `utils/ledger_os.py` — Decision / Authority / Learning 三本账
- [x] `loop.py` hook — 每步 `payload.ledger` + `executed_action_id` / `sampled_action_id`
- [x] `training/ppo.update_executed()` — gradient 绑 **executed action**
- [x] `training/offline_rl` batch — 绑 transition.action.index
- [x] `observability/collector` — 读 ledger 填 action_type / dominant_source
- [x] `tests/test_ledger_os.py`

### Phase 7 — Semantic Convergence ✅ 2026-06-18（依次落账）

- [x] `core/semantic_kernel.py` — Intent + synthesize（语义标注层）
- [x] `core/goal_signal_adapter.py` — A 路径 goal 信号（不并 Runtime B）
- [x] `core/decision_arbiter.resolve_from_intent()` — legacy 语义融合
- [x] `loop.py` hook — proposals → SemanticKernel → Arbiter → L5（非重写）
- [x] `utils/ledger_os.py` — decision/authority 扩展 `intent` / `intent_direction`
- [x] `config/convergence.semantic` — enabled / source_mix / goal_signal
- [x] `tests/test_semantic_kernel.py`

### Phase 8 — Cognitive Core 主权收敛 ✅ 2026-06-18

- [x] `core/cognitive_core.py` — 唯一决策主权节点
- [x] `loop.py` hook — proposals → CognitiveCore → L5（Arbiter 降级为 legacy）
- [x] `utils/ledger_os.py` — `authority_core` / `decision_margin` / `conflict_entropy` / `override_by_l5` / `core_action`
- [x] `config/convergence.cognitive_core` — enabled / proposal_weights
- [x] `tests/test_cognitive_core.py`
- [ ] v0.7 并入 / v0.8 — **不做**

---

## 已知性能问题（非架构问题）

| 原因 | 影响 | 处理 |
|------|------|------|
| `backend: auto` → torch RSSM + 每步 backward | ~1–10 s/step（CPU） | 验收 harness 用 numpy；生产再 auto |
| observability `AlertDispatcher.sink=print` | 每步 WARN 刷屏，I/O 瓶颈 | train 模式 `enable_alerts=False` |
| credit 多动作 counterfactual（3× predict） | 单步 WM 调用增多 | P1 可配置 `cf_samples=1` 用于 fast path |

**1000 步预估耗时（修复 alerts 后）**

- numpy：~1–3 分钟（可 CI）
- torch CPU：~15–60+ 分钟（**不用于常规验收**）

---

## 判断标准（补账完成后如何验收）

**不再问**「模块完整了吗？」  
**只问**「最小闭环是否成立且入口唯一？」

| 检查项 | 命令 / 标准 |
|--------|-------------|
| 主入口可跑 | `python main.py` 启动无 crash |
| headless 训练 | `python main.py --train --steps 100` |
| P0 验收 | `python -m unittest tests.test_stability_1000 -k numpy`（待稳定化） |
| 闭环 | 单步 telemetry 含 reward/latent/drift/wm_loss |
| 无第四入口 | 无独立 `mqnn_runtime/` 写入 |

---

## 变更日志

| 日期 | 动作 | 层级 |
|------|------|------|
| 2026-06-18 | 建立 Ledger + grep 摸底 | Phase 1 |
| 2026-06-18 | 补账尝试：credit 增强、train_mqnn、test_stability_1000、loop 最小 patch | P0/P1 进行中 |
| 2026-06-18 | Phase 2 完成：credit/wm 统一入口、train harness、observability 训练静音 | P1 |
| 2026-06-18 | Phase 3 部分：planner MCTS 扩展、offline_rl batch 联动、模块标注 | P2 |
| 2026-06-18 | Phase 5：decision_arbiter、budget_guard、collapse_controller、L5 axiom、reward clamp | P5 |
| 2026-06-18 | Phase 8：cognitive_core 主权收敛、ledger authority 字段、arbiter legacy | P8 |

---

## 审计对账（Audit v1.0 vs Phase 5 磁盘）— 2026-06-18

> 用户审计报告 vs `core/loop.py` / Phase 5+6 磁盘。**Ledger OS 已于 Phase 6 实施。**

### 总账

| 审计主张 | 对账 |
|----------|------|
| 非「Agent OS / L5 自治」，而是 Multi-Controller RL + Partial Arbitration | ✅ **工程语义成立**（文档仍标 Agent OS） |
| 控制权流动、无 single authority | ✅ 成立 |
| policy TRAIN/EXPLORE **覆盖** planner → arbiter 后处理 | ⚠️ **部分过时**：Phase 5 已 **并行 proposal + logits 融合**；残余问题是 **学习归因仍绑 policy.sample** |
| MCTS 为 arbiter 第三输入 | ❌ **结构错误**：MCTS 在 `planner.decide_with_mcts` 内，非 arbiter 独立通道 |
| 无统一 Decision Ledger | ✅ 成立（有 **分散 partial trace**） |
| 三本账（Decision / Authority / Learning Causality）缺失 | ✅ 成立（Runtime A） |
| collapse 仅 telemetry | ❌ **已过时**：Phase 5 `CollapseController` 可 block train + exploration scale |
| 无 global stability score | ✅ 成立 |
| 可运行 STABLE | ✅ 成立 |

### 发现 1 对账（双控制源）

**Phase 5 实际路径**（`loop.py` L190–220）：

```text
planner.decide[_with_mcts]  ─┐
policy.sample (TRAIN/EXPLORE)─┼→ DecisionArbiter.resolve → L5 → env.step
                              └─ 非串行覆盖
```

| 子项 | 审计 | 磁盘 |
|------|------|------|
| policy 覆盖 planner 再进 arbiter | ❌ 主路径已否 | 两路独立输入 |
| arbiter 变后处理器 | ⚠️ 半真 | 融合器角色正确，但 **非最终 authority**（L5 仍可改/拒） |
| policy 隐式 override | ⚠️ 降级为 **MEDIUM** | `policy.update()` 用 **sample 的 log_prob**，env 执行 **融合+L5 后 action** → **梯度-行为不一致** |
| observability 行动标签 | 未提 | `record_telemetry` 用 **planner_trace**，**忽略 arbiter_* 字段** |

### 决策账对账

| 存在 | 缺失（审计所列 unified ledger） |
|------|----------------------------------|
| `arbiter_source/weights/conflict`（payload） | `decision_trace` 统一结构 |
| `Action.params.planner_action/policy_action` | `mcts_score` 独立项 |
| `planner.trace` | `final_action` vs `l5_action` 分步账本 |
| `credit.last_stable_meta` | 逐步 append-only decision ledger |
| `ReasoningTrace` | **仅 Runtime B**，主 loop 未接 |

**风险等级对账**：审计 CRITICAL → **HIGH**（有 partial，不足以复现，但非零）

### 控制权对账

| 审计表格（30–50% 等） | ❌ **不可从代码验证**，属推断，非 telemetry |
| 无 single authority | ✅ |
| L5 = filter only | ⚠️ 偏低：L5 可 **deny + shape logits + fallback** |

### 学习因果对账

| 链段 | 状态 |
|------|------|
| action → reward → credit | ✅ credit 对 **最终 action** |
| credit → policy gradient | ⚠️ **错配**：gradient 绑 **policy sample**，非 fused action |
| parameter change trace | ❌ 无 Δw/Δb 账本 |
| collapse ↔ learning | ❌ 无关联字段（仅有 block_train 布尔效应） |

**风险等级**：审计 MEDIUM-HIGH → ✅ **成立**，且 policy 错配应上调权重

### 稳定性对账

| 项 | 状态 |
|----|------|
| collapse → train/reward | ✅ Phase 5 |
| rollback / budget / L5 / detector | ✅ |
| global stability / health aggregation | ❌ |

### 架构漂移对账

| 项 | 状态 |
|----|------|
| 三 runtime 概念耦合 | ✅ 文档/命名仍影响认知 |
| loop 文件头 11 步未写 arbiter | ✅ 文档 drift |
| 模块职责重叠 | ✅ |

### 审计风险评分校正（对账后）

| 维度 | 审计 | 对账校正 |
|------|------|----------|
| 控制权混乱 | 🔴 HIGH | 🟡 **MEDIUM**（Phase 5 已融合，仍多源+L5） |
| 决策可解释性 | 🔴 HIGH | 🔴 **HIGH**（partial trace，obs 未吃 arbiter） |
| 学习归因 | 🟡 M-H | 🔴 **HIGH**（sample≠execute 错配） |
| 稳定性 | 🟡 MEDIUM | 🟡 MEDIUM |
| 架构一致性 | 🟡 MEDIUM | 🟡 MEDIUM |
| 可运行性 | 🟢 STABLE | 🟢 STABLE |

### 三本账缺口 — 对账确认（下一步方向，非本轮实施）

1. **Decision Ledger** — 逐步记录 planner/policy/mcts/arbiter/l5/final + reason  
2. **Control Authority Ledger** — 每步 effective authority 向量（可配置权重+实际 argmax 贡献）  
3. **Learning Causality Ledger** — credit→update 绑 **executed action** + param delta  

**禁止**：按审计误述回退为「policy 覆盖 planner」；**不应**先加 MCTS/PPO/UI 而不补账。

---

## Phase 8 严格审计对账（Reality Check）— 2026-06-18

> Strict Audit Mode · 以 `loop.py` 执行路径为准 · **仅对账落账，无 Phase 9**

### 审计六项（代码真值）

| # | 项 | 结论 | 证据 |
|---|-----|------|------|
| 1 | Decision Authority | 🟡 | `cognitive_core.enabled`→Core 出 action（L237–249）；L5 可 deny/shape/fallback（L274–281）；Arbiter 默认 bypass；隐式权威：L5、User mode、`l5_risk_hint` 回灌 Core |
| 2 | Cognition Source | **HYBRID** | Core=`Σ weight×proposal_vector`（`cognitive_core.py` L98–121）；非单源生成 |
| 3 | L5 Role | **HYBRID SAFETY AUTHORITY** | deny + shape logits/index + fallback → 改变 final execution |
| 4 | Ledger Role | **OBSERVABILITY ONLY** | `record_step` 在决策后；无读回控制环 |
| 5 | Learning Closure | **PARTIAL LOOP** | `update_executed(latent, action.index)`（L329）绑 post-L5 action；Core 不受 learning 更新 |
| 6 | System Classification | **C** | Multi-Signal Cognitive Synthesis System |

### 与 Phase 8 落账摘要对账

| 落账声称 | 审计 |
|----------|------|
| CognitiveCore 唯一 action source | 🟡 Core 为 **pre-L5 唯一**；L5 可 override |
| Arbiter legacy bypass | ✅ `enabled` 默认 true 时不调用 |
| Ledger 权威字段全补 | ✅ |
| 主权收敛完成 | 🟡 **程序收敛**完成；**执行主权**仍 L5 可截断 |
| Single-Agent OS | ❌ |

**Final Verdict（≤30字）**：单点合成决策，L5 仍可截断，非单一 Agent。

### 隐式多权威清单（须记住）

1. `RunMode` / API mode → SemanticKernel → Intent → Core semantic 通道  
2. `l5_risk_hint`（上步 L5）→ Core L106–110 偏 idle  
3. L5 `validate_and_shape` → final ≠ core_action 时 `override_by_l5=true`  
4. `cognitive_core.enabled: false` → 回退 Arbiter 共决路径  

---

## Phase 8 收敛对账 v2.0（Convergence Prompt）— 2026-06-18

> 角色：审计者 → 收敛规划 · **只落账，本轮不编码**  
> 目标：Hybrid → **Cognitive Synthesis + Single Execution Authority（逻辑边界）**

### 异议记录（有分歧必记）

| # | 来源 | 对账结论 |
|---|------|----------|
| 1 | Prompt 输入「B → 收敛 toward A」 | ❌ 与代码不符。当前类 **C**（Multi-Signal Synthesis）；收敛目标应为 **C + 单执行边界**，非 A（Single-Agent OS）。A 需单一 policy 闭环，现 planner/Core 无 gradient。 |
| 2 | 本文件 L345「sample≠execute HIGH」 | ⚠️ **已过时**。Phase 6 `update_executed(latent, action.index)` 已绑 post-L5 executed action；应降为 🟢 FIXED，保留为历史审计校正。 |
| 3 | 「L5 = filter only」旧表述 | ❌ 仍不成立。L5 可 reshape logits 改 index + fallback；收敛方向是 **veto-only**，非删除 L5。 |
| 4 | SOFT vs HARD 收敛 | 🟡 在「禁止删 L5」硬约束下，**无法达到纯 HARD**（零 override）；可选 **SOFT+**：Core 单点合成 + L5 仅 hard deny/fallback，关闭 shape 改 index。 |

### 1. CURRENT STATE CLASSIFICATION

| 项 | 结论 |
|----|------|
| **System Class** | **C — Cognitive Synthesis System**（带 B 残留：L5 co-shape、Arbiter 回退路径、mode 外源注入） |
| **Why not A** | 无单一可学习 policy 闭环；L5 可改 final index；Core 内部 5 路加权非单意志 |
| **Why not pure C（已收敛态）** | Execution 仍双节点（Core + L5 shape）；`l5_risk_hint` 回灌合成层；SemanticKernel 规则树与 Core 重复决策 |
| **True architecture（1段）** | Runtime A 每步由 planner/policy/goal/mcts 产出 proposal，SemanticKernel 生成 Intent 标注，CognitiveCore 对 proposal 向量加权 argmax 产出 pre-L5 action，L5 校验后可 deny、reshape 或 fallback，最终 action 经 buffer 执行；policy/world_model 在 TRAIN 下按 executed action 更新；Ledger 只记录不反馈。 |

### 2. AUTHORITY MAP

| 层 | 模块 | 权限 |
|----|------|------|
| Proposal Layer | planner, policy, goal, mcts | 建议 only |
| Synthesis Layer | SemanticKernel（Intent）+ CognitiveCore（加权融合） | 融合 → pre-L5 action |
| Execution Authority | **分裂态**：名义 Core，实际 L5 可改 index | 未统一 |
| Override Authority | L5（deny/shape/fallback）；config 回退 Arbiter | 硬截断 |
| Observability Layer | LedgerRecorder, observability | 只记录 |

**Is authority unified? NO**

### 3. CONVERGENCE GAP ANALYSIS

**Control Gap**

- `l5_risk_hint` → SemanticKernel + CognitiveCore（跨步第二合成输入）
- L5 `shape_policy` 可改 argmax index（与 Core 竞争 execution）
- `cognitive_core.enabled=false` → Arbiter 复活（双 synthesis 路径）
- `RunMode` → SemanticKernel 方向规则 + policy 采样（外源共决）

**Learning Gap**

- ✅ policy：`update_executed` 绑 post-L5 index
- ❌ CognitiveCore：`proposal_weights` 静态 yaml
- ❌ planner / SemanticKernel / goal：无 reward gradient
- ❌ L5 risk_field：无与 executed reward 的直接对齐（仅 violation hook）

**Semantic Gap**

- Intent = **annotation + 规则派生 preferred_index**，非 generative
- Intent 与 Core 内 semantic 通道 **双重编码同一决策**，职责重叠

### 4. MINIMAL CONVERGENCE PATCH SET（≤10，待实施）

| # | Patch | Reason | Effect | Risk |
|---|-------|--------|--------|------|
| 1 | **[loop.py] → 决策单入口**：`cognitive_core.enabled=true` 时禁止走 Arbiter 分支；Arbiter 仅 `enabled=false` 显式回退 | 消除双 synthesis 路径 | 单 Synthesis Layer | 配置迁移 |
| 2 | **[loop.py] → 切断 `l5_risk_hint` 入 Core/SemanticKernel**；仅 Ledger/telemetry 保留 | 跨步隐式权威 | Core 输入=当步 proposals | 高风险反应略迟（L5 一步处理） |
| 3 | **[cognitive_core.py] → 移除 `l5_risk_hint` 块与 `mode` 对向量的影响** | 合成层外源注入 | 权重仅来自 proposals | EXPLORE 靠 policy explore |
| 4 | **[l5_kernel_torch.py] → 默认 `allow_logit_shape: false`**；allow 时不改 index，deny 仍 fallback | L5 从 co-synthesizer 降为 veto | Execution Authority ≈ Core | 需验证 hard axiom 仍挡违规 |
| 5 | **[semantic_kernel.py] → 压缩为纯 annotation**：Intent 仅 direction/confidence/reasoning；`preferred_index` 改为 Core 可读 hint 权重，删除与 Core 重复的 mode 方向规则 | Semantic Gap | intent 不共决 | 行为变需单测 |
| 6 | **[planner.py] → MCTS 对外命名改为 `ucb_scorer` / doc 标注非树搜索** | name≠behavior | 消除 MCTS 幻觉 | 低 |
| 7 | **[training/ppo.py] → doc/alias 标明 Linear PG，非 full PPO** | name≠behavior | 学习预期对齐 | 低 |
| 8 | **[loop.py] → Ledger `sampled_action` 与 `executed_action` 字段强制分写** | Learning 可观测 | 归因清晰 | 低 |
| 9 | **[decision_arbiter.py] → 仅 `cognitive_core.enabled=false` 加载；删 semantic.enabled 独立分支** | 双轨压缩 | 回退路径唯一 | 低 |
| 10 | **[config/default.yaml] → 增 `convergence.execution_authority: core_veto_l5`** 文档化边界 | 逻辑单点声明 | 可配置收敛态 | 低 |

**不允许改**：`loop.py` 11 步骨架、删 L5/planner/policy/wm、新 runtime、Runtime B 并入 main。

### 5. FINAL ARCHITECTURE DECISION

**选定：B — SOFT CONVERGENCE（+ Patch 4 向 execution 边界收紧）**

| 选项 | 判定 |
|------|------|
| A KEEP MULTI-AGENT HYBRID | 否 — 与 Phase 8 方向相反 |
| **B SOFT CONVERGENCE** | **是** — Core 主导合成；proposals 保留；L5 保留为 veto |
| C HARD CONVERGENCE | 否（本轮）— 在「禁止删 L5」下 deny/fallback 仍为 override；全 HARD 需 L5 零 index 改动且零回灌，靠 Patch 1–4 逼近非一次到位 |

**为何不选 A**：系统已投入 Core 单入口，回退多控制器无收益。  
**为何不选 C（完全）**：L5 safety 层保留 ⇒ 执行链最少 Core→L5 两节点；「单执行权威」= Core 产出 + L5 仅 veto，属 SOFT+ 而非 Single-Agent OS。

### 6. NON-NEGOTIABLE TRUTH STATEMENT

> Final action index is emitted by CognitiveCore weighted fusion, then may be changed by L5 validate (deny/fallback or logit reshape); upstream modules only supply proposals and Intent annotations, and no module other than policy receives reward gradients today.

### 7. 收敛自由度压缩目标

| 压缩项 | 当前 DoF | 目标 DoF |
|--------|----------|----------|
| Synthesis 入口 | 3（Core / intent-arbiter / arbiter） | 1（Core，显式回退除外） |
| Execution 改动者 | Core + L5 shape | Core + L5 veto-only |
| 跨步控制耦合 | l5_risk_hint → Core/Semantic | 0（仅 L5 当步） |
| Semantic 共决 | Intent 规则 + Core semantic 通道 | annotation only |

**综合收敛分（v2.0 规划后预期）**：56 → **72**（若 Patch 1–5 落地）

---

## Phase 8 收敛补账实施 — 2026-06-18

> Convergence Prompt v2.0 Patch 1–10 · **已编码**

| # | Patch | 状态 | 落点 |
|---|-------|------|------|
| 1 | 决策单入口（Core / else Arbiter） | ✅ | `core/loop.py` |
| 2 | 切断 `l5_risk_hint` → Core/Semantic | ✅ | `loop.py` |
| 3 | Core 移除 risk_hint 块 | ✅ | `cognitive_core.py` |
| 4 | L5 `allow_logit_shape: false` 默认 | ✅ | `l5_kernel_torch/numpy.py`, `config/default.yaml` |
| 5 | SemanticKernel annotation-only | ✅ | `semantic_kernel.py` |
| 6 | MCTS → UCB 命名/doc | ✅ | `planner.py`, `mcts_planner.py` |
| 7 | PPO → Linear PG doc | ✅ | `training/ppo.py` |
| 8 | sampled vs executed 分写 | ✅ | `loop.py` learning_meta + telemetry |
| 9 | Arbiter 仅 Core 关闭时 | ✅ | `loop.py`, `decision_arbiter.py` |
| 10 | `execution_authority: core_veto_l5` | ✅ | `config/default.yaml`, telemetry |

**测试**：`tests/test_convergence_patches.py` + 相关 13 tests OK

**收敛后 authority**：Core 单 synthesis；L5 **substitution-on-deny + index-preserve-on-allow（默认）**；`l5_risk_hint` 仅 observability。

**预期收敛分**：**~76/100**（v2.0 二次审计对账采纳）

---

## 外部审计对账（System Convergence Auditor Report）— 2026-06-18

> 用户提交全量 Step1–8 审计 vs **收敛补账后**磁盘真值 · 仅对账落账

### 总体对账结论

| 审计项 | 用户报告 | 对账 |
|--------|----------|------|
| **System Class** | B → toward A | 🟡 **部分同意**。补账后更接近 **C（Synthesis）+ L5 veto**；非 A；B 适用于「多 proposal + 配置回退 Arbiter」残留 |
| **收敛分** | 62/100 | 🟡 审计基于**补账前路径**；补账后校正 **~72/100** |
| **Learning Loop** | CLOSED | ✅ policy 路径成立；🟡 系统级仍 **PARTIAL**（Core/planner 无 gradient） |
| **Decision Loop** | PARTIAL | ✅ 同意；补账后 synthesis 单入口，L5 默认 veto-only |
| **Representation Loop** | CLOSED | 🟡 torch 成立；numpy WM 非 RSSM → **PARTIAL** |
| **Ledger** | OBSERVABILITY ONLY | ✅ |
| **Runtime A/B 隔离** | ✅ | ✅ |
| **sample≠execute** | ✅ 无错配 | ✅ 与 Phase 6/8 一致 |

### Step 1 文件级 — 对账摘要

| 用户标签 | 对账 |
|----------|------|
| 5× ⚠️ 名大于实（MCTS/Memory/Graph/PPO/OfflineRL/L5） | ✅ **成立**（L5 已 doc 为 MLP；MCTS 已 UCB alias） |
| `credit.py` ✅ 最扎实 | ✅ |
| `credit_assigner.py` 🚫 空壳 | ✅ Runtime B only；**非** Runtime A 主路径 |
| `world_model_stub.py` 🚫 | ✅ Runtime B only |
| `semantic_kernel` ✅ 完全实现 | 🟡 功能成立；补账后职责为 **annotation-only**（非 IAM 融合决策） |
| `cognitive_core` ✅ | ✅；补账后已移除 `l5_risk_hint` 回灌 |
| `tests/* (6个)` | ⚠️ 现为 **8** 个 test 模块（含 `test_convergence_patches`） |
| `l5_kernel_torch` 维度 5/36/64 分歧 | ❌ **异议**：当前固定 `latent_dim+emotion_dim`→128→64→1（默认 32+32=64 输入） |

### Step 2 控制权 — 异议记录（审计路径已过时）

| # | 用户审计描述 | 磁盘真值（补账后） |
|---|--------------|-------------------|
| O1 | `semantic_kernel.synthesize(..., l5_risk_hint)` | ❌ **已删除**；`loop.py` L226–234 无 risk_hint |
| O2 | `cognitive_core.resolve(..., l5_risk_hint, mode)` 共决 | ❌ **已删除** risk_hint；mode 仅 telemetry |
| O3 | 三路 `if core / elif semantic / else arbiter` | 🟡 **已改为两路**：`if core` / `else`（内嵌 intent-arbiter 或 raw-arbiter） |
| O4 | L5 allowed 时 `logits 整形` 改 action | ❌ **默认不成立**：`allow_logit_shape: false`；allowed 时 **preserve index** |
| O5 | Primary = Core **或** Arbiter 三选一 | 🟡 默认 **仅 Core**；Arbiter 仅 `cognitive_core.enabled=false` |
| O6 | MULTI AUTHORITY | 🟡 补账后：**Synthesis 单点 + L5 hard veto**；仍非 unified execution（deny/fallback） |

**校正后控制链（Runtime A 默认 config）：**

```
proposals → SemanticKernel(annotation) → CognitiveCore(fusion) → plan
  → L5(veto: deny/fallback; shape off) → buffer.commit → env.step
```

### Step 3 三闭环 — 对账

```
Decision Loop:   PARTIAL  （用户 PARTIAL ✅；补账后 synthesis 收敛，L5 仍截断）
Learning Loop:   PARTIAL  （用户 CLOSED → 仅 policy 子环 CLOSED）
Representation:  PARTIAL  （用户 CLOSED → numpy 模式下降级）
```

### Step 4 Ledger — 对账

| 用户判断 | 对账 |
|----------|------|
| OBSERVABILITY LAYER | ✅ |
| Authority weight 为估算非测量 | ✅ |
| Learning 绑 executed | ✅ |
| Decision 后验拼接 | ✅ |

### Step 5 五类裂缝 — 对账

| 裂缝 | 对账 |
|------|------|
| 名称幻觉 4–6 处 | ✅ 成立；补账已 doc/alias，未改算法 |
| 双轨 A/B | ✅ 隔离成立 |
| sample≠execute | ✅ 已修复 |
| Semantic illusion | ✅ Intent 不产 action；**异议**：用户「Why not C」— Core 加权融合即 synthesis，应归 **C 子类** 非纯 B |
| L5 override | 🟡 deny/fallback ✅；**allowed 改 index 默认 ❌**（补账后） |

### Step 6 分类 — 异议

| 立场 | 内容 |
|------|------|
| **用户** | B — Hybrid Multi-Controller, toward A |
| **台账** | **C — Cognitive Synthesis System**（SOFT+：Core 融合 + L5 veto） |
| **异议理由** | 非 A：无单 policy 主权、Core 多输入；非纯 B：默认无 Arbiter 竞争、Semantic 非共决；用户否定 C 因「无语义推理」— **C 定义应为 multi-signal synthesis，不要求 KG/概念推理** |

### Step 7 评分 — 校正

| 维度 | 用户 | 补账后校正 |
|------|------|------------|
| Decision Authority Unification | 65 | **78**（单 synthesis + 无 risk 回灌） |
| Execution Consistency | 80 | **85**（L5 veto-only 默认） |
| Learning Alignment | 60 | **62**（PG 名实已标注；Core 仍无 learning） |
| Semantic Coherence | 55 | **68**（annotation-only 职责清晰） |
| Runtime Separation Risk | 50 | **78**（A/B 隔离未变） |
| **综合** | **62** | **~72** |

### Step 8 关键输出（对账版）

```
SYSTEM CLASSIFICATION: C — Cognitive Synthesis System (core_veto_l5)
CONVERGENCE: PARTIAL → SOFT+ (post Patch 1–10)
Decision Loop:   PARTIAL
Learning Loop:   PARTIAL  (policy CLOSED; Core OPEN)
Representation:  PARTIAL  (torch CLOSED / numpy PARTIAL)
```

**NON-NEGOTIABLE TRUTH（补账后）：**

> Final action index is fused by CognitiveCore from weighted proposals; L5 may deny and fallback to idle but does not reshape index by default; policy learning binds to the executed index only.

### Top 5 裂缝（对账后仍成立）

1. MCTS/Memory/Graph/PPO/OfflineRL 名大于实  
2. numpy WM 非 RSSM → 表征闭环 backend 依赖  
3. Core/planner 无 reward gradient → 学习仅 policy/wm  
4. Authority Ledger 权重为后验估算  
5. Arbiter 回退路径仍在（`cognitive_core.enabled=false`）

---

## v2.0 二次审计对账（Control Path vs Authority Learning）— 2026-06-18

> 用户 v2.0 二次审计 vs 补账后 `loop.py` · **仅对账落账**

### 1. 分类对账

| 用户判定 | 台账对账 |
|----------|----------|
| **B+ — Soft Unified Synthesis System** | ✅ **采纳为正式分类**（优于单纯 C 或 B） |
| 非 A | ✅ L5 substitution + Core 静态权重 |
| 非纯 C | 🟡 **部分异议**：Core 内仍 5 路加权 synthesis，C 描述仍成立；B+ 更强调**单入口+外置 override** |
| **FINAL ARCHETYPE** | ✅ **Single Synthesis + External Safety Override System** |

**正式分类（台账）：**

```
SYSTEM CLASS: B+ — Soft Unified Synthesis System
ARCHETYPE:    Single Synthesis Node + External Safety Override
TIER MODEL:   Tier-1 CognitiveCore(argmax) → Tier-2 L5(rule substitution)
```

### 2. 控制链对账（默认 config）

用户链路与磁盘 **一致** ✅：

```
proposals → SemanticKernel(annotation) → CognitiveCore(synthesis) → plan
  → L5(deny/fallback; allow 不改 index) → execute → policy learning
```

### 3. 异议记录（O7–O10）

| # | 用户陈述 | 对账 |
|---|----------|------|
| O7 | 「semantic 不再参与决策融合」 | ❌ **异议**：SemanticKernel **不独立共决**，但 Intent 仍经 `semantic` 通道 **w=0.25** 进入 Core（`cognitive_core.py` L102–103）→ **annotation→synthesis input** |
| O8 | 「MCTS 不再影响 synthesis」 | 🟡 **部分异议**：无主链独立 MCTS 路径；`mcts_action` 仍作 proposal，Core 权重 **0.1**（`use_mcts=false` 时为零向量） |
| O9 | 「L5 = veto only」 | ❌ **用户正确，台账用语需纠正**：deny/fallback = **execution substitution authority**；allowed 路径 index preserve。非 passive veto |
| O10 | v2.1 Authority Gradient Closure | 📌 **下一步方向，非本轮实施**（用户提议，未授权编码） |

### 4. L5 角色精确落账（纠正旧表述）

| 功能 | 改变 final action? | 工程语义 |
|------|-------------------|----------|
| `allowed=false` → fallback | ✅ 是 | **substitution authority** |
| `allow_logit_shape=false` + allowed | ❌ 否 | index preserve |
| `allow_logit_shape=true` + allowed | ✅ 可改 index | legacy co-synthesis（默认关） |

**台账纠正**：凡写「L5 veto-only」处，应理解为 **「L5 substitution-on-deny + index-preserve-on-allow（默认）」**。

### 5. 收敛维度评分对账

| 维度 | 用户 v2 | 台账采纳 |
|------|---------|----------|
| Decision Authority Unification | 82 | **82** ✅ |
| Execution Consistency | 88 | **86** 🟡（88 略乐观；Arbiter 回退/config 开关仍在） |
| Learning Alignment | 63 | **63** ✅ |
| Semantic Coherence | 70 | **70** ✅ |
| Runtime Separation Risk | 78 | **78** ✅ |
| **综合** | **76** | **76** ✅（取代旧 ~72） |

### 6. 双收敛判定

| 收敛类型 | 状态 | 依据 |
|----------|------|------|
| **Control Path Convergence** | ✅ **完成** | 单 synthesis 入口；无 Arbiter 主链；无 risk 回灌；L5 shape 默认 off |
| **Authority Learning Convergence** | ❌ **未完成** | Core yaml 静态；L5 规则替换；Semantic 无 gradient |

### 7. 三结构性未闭环（用户 §6 — 全部确认）

1. CognitiveCore 无 learning 耦合 → ✅  
2. L5 不可学习但可 substitution → ✅  
3. SemanticKernel 断 learning 链 → ✅  

### 8. 一句话结论（台账版）

> v2.0 完成控制路径收敛；未完成权威学习收敛；系统本质是双层确定性控制（合成 argmax + 规则安全替换），不是 Single-Agent OS。

### 9. NON-NEGOTIABLE TRUTH（v2.0 精确版）

> CognitiveCore is the sole synthesis emitter on the default path; L5 retains execution substitution authority on deny/fallback but does not reshape action index when allowed under default config; policy is the only module receiving reward gradients.

---

## 📋 对账总汇（Master Reconciliation Summary）— 2026-06-18

> 整合 Phase 8 审计 → Convergence v2.0 补账 → 外部审计 → v2.0 二次审计 · **当前真值单页**

### 审计时间线

| 轮次 | 内容 | 结果 |
|------|------|------|
| R1 | Phase 8 Strict Audit | 程序收敛 🟡；非 Single-Agent OS |
| R2 | Convergence Prompt v2.0 规划 | Patch 1–10 定义 |
| R3 | Patch 1–10 **补账实施** | 控制路径收敛 ✅ |
| R4 | 外部 Step1–8 审计 | 名实/闭环/Ledger 大面对齐；路径描述部分过时 |
| R5 | v2.0 二次审计 | B+ 分类；Control ✅ / Learning ❌；分 76 |
| **R6** | **Freeze Review 终态裁决** | **CONTROL PLATEAU · Architecture Truth 可冻结** · 分 **78** |
| **R7** | **Final Seal 最终封存** | **STATUS: ARCHITECTURE FROZEN** · END STATE |
| **R8** | 治理观测补账 | GovernanceTracker · architecture doc |
| **R9** | **铁律受控反思审计** | Controlled Reflection Phase · 三问+统计+三分法 |
| **R10** | **第二次完成度审计** | Completion **70/100** · 与 Convergence 78 双轨 |

### 当前系统真值（唯一口径 · **Architecture Truth — FINAL SEAL**）

```
STATUS:    ARCHITECTURE FROZEN
PHASE:     CONTROL PLATEAU（稳定控制相 — 参数治理阶段，非架构阶段）
CLASS:     B+ — Soft Unified Synthesis System with External Safety Substitution Layer
ESSENCE:   Deterministic Synthesis + External Safety Substitution Gate
STRUCTURE: Single Decision Funnel + Dual Execution Authority
SCORE:     78 / 100
CONFIG:    cognitive_core.enabled=true · allow_logit_shape=false · execution_authority=core_veto_l5
FREEZE:    loop topology · Core synthesis · L5 gate · Learning path · Ledger · 名实体系
OPEN VAR:  L5 substitution rate → GovernanceTracker（telemetry/ledger 可读）
```

**Stable Truth Model（不可再变三层）：**

```
Tier 1 SYNTHESIS   CognitiveCore — deterministic weighted argmax → pre-action
Tier 2 SAFETY      L5 — substitution / deny / fallback gate（非 veto）
Tier 3 LEARNING    policy + world_model — executed-action conditioned only
```

**默认控制链：**

```
proposals → Core(synthesis) → L5(substitution gate) → execution
                                    ↓
                          policy learning (executed only)
                          Semantic: annotation → Core w=0.25（非独立决策层）
```

**双收敛状态：**

| 类型 | 状态 |
|------|------|
| Control Path Convergence | ✅ 完成 |
| Authority Learning Convergence | ❌ 未完成 |

**三闭环（系统级）：**

| 闭环 | 状态 |
|------|------|
| Decision | PARTIAL（L5 substitution 仍在） |
| Learning | PARTIAL（policy CLOSED；Core/planner OPEN） |
| Representation | PARTIAL（torch OK；numpy 非 RSSM） |

### 异议索引（O1–O10 合并）

| ID | 要点 | 最终落账 |
|----|------|----------|
| O1–O2 | l5_risk_hint 回灌 | 已删除 ✅ |
| O3 | 三路决策 | 已改为 Core \| else-Arbiter ✅ |
| O4 | L5 allowed reshape | 默认 false ✅ |
| O5–O6 | Multi authority | → B+ 单 synthesis + L5 substitution |
| O7 | semantic 不参与融合 | **annotation 仍作 Core 输入 w=0.25** |
| O8 | MCTS 不影响 synthesis | **仍作 proposal w=0.1（可为零）** |
| O9 | L5 = veto | **纠正为 substitution-on-deny** |
| O10 | v2.1 gradient closure | 未实施；见建议 §P1 |

### 名实清单（持续有效，勿再夸大）

MCTS=UCB · Memory=O(n) cosine · GraphMemory=list · PPO=Linear PG · OfflineRL=replay · L5 Risk Field=MLP

### 仍开放裂缝 Top 5

1. Core/planner 无 reward gradient  
2. L5 规则 substitution 不可学习  
3. Authority Ledger 权重为后验估算  
4. Arbiter 回退路径（`cognitive_core.enabled=false`）  
5. numpy backend 表征非 RSSM  

---

## 🎯 Agent 建议（2026-06-18）

> 基于对账结论 · **非实施承诺** · 按冻结规则排序

### 建议 1 — 冻结控制架构（P0 · 立即）

**做什么：** 将 B+ 控制链视为 **FREEZE**；默认 config 不再开关 Arbiter/shape/risk 回灌。

**为什么：** 控制链已进入 Control Plateau（78 分）；再改决策拓扑破坏可观测基线。

**不做：** 不重写 loop；不并 Runtime B；不启 `allow_logit_shape=true` 除非单独审计。

---

### 建议 2 — 名实一致文档层（P0 · 低成本）

**做什么：** 在 `architecture.py` / API 遥测 / UI 标签中统一：

| 对外名 | 真值 |
|--------|------|
| PPO | Linear Policy Gradient |
| MCTS | UCB Action Scorer |
| L5 | Safety Substitution Layer |
| CognitiveCore | Weighted Synthesis Engine（非 Agent OS） |

**为什么：** 6 处名实幻觉是反复审计噪音源；doc 修正零 runtime 风险。

---

### 建议 3 — 观测先行，再谈 v2.1（P1 · 推荐下一步）

**做什么：** 扩 Ledger/telemetry **只读** 指标（不改控制环）：

- `l5_substitution_rate`（deny/fallback 步占比）
- `core_vs_executed_match_rate`（Core index == final index）
- `sampled_vs_executed_delta`（policy proposal vs executed）
- `core_dominant_source` 分布

**为什么：** Authority Learning 是否值得做，取决于 L5 替换了多少步、Core 权重是否稳定。无数据勿上 gradient closure。

**门槛：** 若 `l5_substitution_rate > 15%`，优先调 L5 阈值/axiom；**v2.1 Core learning 仅当 substitution_rate < 10%**（Freeze Review 门槛）。

---

### 建议 4 — v2.1 最小切片（P1 · 若继续收敛）

**不推荐** 一步把 Core 变神经网络（改动面大、违背「最小 patch」）。

**推荐最小路径（三选一，按侵入性排序）：**

| 方案 | 内容 | 侵入 | 效果 |
|------|------|------|------|
| **4a** | TRAIN 下 `proposal_weights` 离线调参（ledger 统计 → yaml） | 低 | 伪 learning closure |
| **4b** | policy 成为 Core 内 **唯一非零 learnable 通道**；其余权重逐步归零（配置化） | 中 | 向 Single-Will 逼近 |
| **4c** | Core 变 `latent→logits` 小 MLP，与 policy 共享 gradient | 高 | 真 Authority Learning |

**建议选 4a → 观测 4a 效果 → 再决定是否 4b**。4c 仅当 substitution_rate 低且 policy 稳定。

---

### 建议 5 — 收缩回退路径（P2）

**做什么：** 生产 config 锁定 `cognitive_core.enabled=true`；Arbiter 路径仅保留于 `--legacy-arbiter` 测试 flag 或 unittest。

**为什么：** Arbiter 是最大「控制路径回退」自由度；B+ 语义下应为 dead code path。

---

### 建议 6 — Backend 策略（P2）

**做什么：** 文档化：`train` 用 torch WM；`unittest`/harness 用 numpy；不在 numpy 下声称 RSSM 闭环。

**为什么：** Representation Loop 在 numpy 下仅为 PARTIAL——这是 backend 选择问题，不是 bug。

---

### 建议 7 — 明确「不做什么」（P0）

| ❌ 不做 | 原因 |
|---------|------|
| 称系统为 Single-Agent OS | Learning 未收敛 |
| Phase 9 / 新 runtime / 合并 cognitive_loop | 冻结规则 |
| 让 Ledger 参与 control | 已确认为 observability |
| 重复修 sample≠execute | Phase 6 已 CLOSED |
| 1000-step 长测作为日常 gate | 补账阶段已约定验收时跑 |

---

### 建议优先级总表

| 优先级 | 动作 | 预期收益 |
|--------|------|----------|
| **P0** | 冻结 B+ 控制链 + 名实 doc | 停止架构漂移 |
| **P1** | Ledger 观测指标 + 4a 离线权重调参 | 为 v2.1 提供证据 |
| **P2** | Arbiter 测试化 + backend 文档 | 降 DoF |
| **P3** | 4b/4c Authority Learning | 仅在有观测数据后 |

### Agent 一句话建议

> **先冻结控制路径，用 Ledger 量化 L5 substitution 与 Core 贡献，再决定是否把 learning 从 policy-only 扩展到 synthesis weights；不要跳过观测直接做 v2.1 神经网络 Core。**

---

## 🧊 Freeze Review — Architecture Truth（终态裁决）— 2026-06-18

> R6 · 会诊终态评审 vs 台账 · **判定：可冻结为 architecture truth**

### 1. 工程终态一句话

> MQNN 已进入 **稳定控制相（Control Plateau Phase）** — 不再是设计/架构/收敛问题，而是 **参数治理 + 观测工程** 问题。

### 2. Freeze Review 对账

| 会诊主张 | 台账对账 |
|----------|----------|
| Stable Truth Model 正确 | ✅ 与 Patch 1–10 后 `loop.py` 一致 |
| 三层 Tier 1/2/3 | ✅ 采纳为 **不可再变** 结构描述 |
| Single Decision Funnel, Dual Execution Authority | ✅ **采纳**（ synthesis @ Core unified · execution @ L5 substitutable） |
| 76 → **78** 分 | ✅ 采纳（+2：主链 Arbiter 消除、semantic 降级、shape 关、sample≠execute 闭） |
| CONTROL PLATEAU PHASE | ✅ 采纳为正式阶段名 |
| P0/P1 建议正确 | ✅ 与会诊一致 |
| v2.1 顺序 4a→4b→4c | ✅ 采纳 |
| substitution_rate < 10% 才允许 Core learning | ✅ 采纳为 **v2.1 门槛**（原建议 15% 调 L5 → 并存：>15% 调 L5；<10% 才 4b/4c） |

### 3. 异议记录（R6）

| # | 会诊表述 | 精确落账 |
|---|----------|----------|
| R6-O1 | 「Arbiter 已消除」 | 🟡 **主链消除**；代码回退路径仍在（`cognitive_core.enabled=false`）→ 生产 config 冻结，非代码删除 |
| R6-O2 | execution_authority=`core_veto_l5` | 🟡 config 键名保留；**文档语义**应为 `core_substitution_l5`（veto 用词已废弃） |
| R6-O3 | synthesis authority IS unified | 🟡 unified @ **default path**；yaml 权重静态 + semantic w=0.25 仍为 hand-tuned synthesis |

### 4. Architecture Truth — 冻结清单

**✔ 可冻结（structure stable）：**

| 项 | 冻结内容 |
|----|----------|
| 控制拓扑 | proposals → Core → L5 → execute |
| 决策漏斗 | CognitiveCore = 唯一 synthesis emitter（默认） |
| 执行主权 | L5 = substitution authority（deny/fallback） |
| 学习边界 | policy/wm only；executed index |
| Ledger | observability only |
| Runtime | A=main · B/C 隔离 |

**❌ 不可声称冻结（parameter / learning open）：**

| 项 | 状态 |
|----|------|
| proposal_weights | yaml 静态 |
| L5 thresholds / axioms | 规则可调 |
| substitution_rate | **已instrumented** — `GovernanceTracker` / telemetry `governance` |
| Authority Learning | 未收敛 |

### 5. 冻结后唯一工作流

```
FREEZE topology
  → OBSERVE (substitution_rate · core_vs_execute_match · policy_drift)
  → GOVERN parameters (L5 thresholds / yaml weights via 4a)
  → [IF substitution_rate < 10%] CONSIDER v2.1 (4b → 4c)
```

### 6. 必做 / 应做 / 可选（会诊压缩版 — 落账）

| 级别 | 动作 |
|------|------|
| **必做 Freeze** | 不动 loop/Core 拓扑；不新 runtime；不重写 L5 结构 |
| **应做 Observe** | substitution_rate · core_vs_execute_match · policy alignment drift |
| **可选 v2.1** | substitution_rate < 10% 后：4a→4b→4c |

### 7. 终局判断（台账版）

> MQNN v2.0 已不是「构建系统」，而是「治理已存在的控制结构」。Architecture truth **稳定到可冻结**；下一步价值在观测与参数治理，不在架构重写。

### 8. NON-NEGOTIABLE TRUTH（Freeze 最终版）

> Single decision funnel at CognitiveCore; dual execution authority (Core selects, L5 may substitute); learning binds only to executed actions on policy and world model; structure is frozen, parameters are not.

---

## 🧊 Architecture Truth Final Seal（最终封存）— 2026-06-18

> R7 · Final Seal 归档确认 · **STATUS: ARCHITECTURE FROZEN** · 不可再解释歧义

### 最终裁决（不可再变）

```
STATUS:    ARCHITECTURE FROZEN
PHASE:     CONTROL PLATEAU
CLASS:     B+ — Soft Unified Synthesis System
STRUCTURE: Single Funnel + Dual Authority Execution
ESSENCE:   Deterministic Synthesis System with External Safety Substitution Gate
SCORE:     78 / 100
```

### Stable Truth Model（LOCKED 核心定义）

```
Tier 1 — CognitiveCore     weighted synthesis (argmax) → pre-action
Tier 2 — L5 Safety Layer   deny / fallback / substitution · NOT synthesis
Tier 3 — Learning System   policy + world_model · executed action ONLY
```

### 控制链（唯一真值）

```
proposals → CognitiveCore → pre-action → L5 (may substitute) → execution → learning (policy-only)
Ledger: observability only · no feedback into decision layer
```

### 明确排除（已封存 · 禁止再称）

| ❌ 禁止称谓 | 原因 |
|------------|------|
| Single-Agent OS | learning 未收敛至单意志 |
| Multi-Agent System | 主链已单 funnel |
| Full autonomous learning controller | Core/planner 无 gradient |
| Semantic-driven decision engine | Semantic = annotation → Core input |

### HARD FREEZE LIST

| 域 | LOCKED 内容 |
|----|-------------|
| 控制拓扑 | `loop.py` 结构 · Core synthesis 位 · L5 execution gate 位 |
| 名实体系 | PPO=Linear PG · MCTS=UCB scorer · L5=substitution gate · Core=weighted synthesis engine |
| 学习路径 | executed-action only · no Core gradient · no planner loop |
| Ledger | observability only · no control · no decision feedback |
| Evolution | OFF — governance only |

### 系统状态矩阵（Final Seal）

| 维度 | 状态 |
|------|------|
| Control Architecture | 🧊 Frozen |
| Decision Path | Stable Funnel |
| Safety Layer | Active substitution gate |
| Learning System | Execution-bound only |
| Observability | Passive ledger |
| Evolution Mode | OFF (governance only) |

### 唯一开放变量

> **L5 substitution rate distribution**

性质：不影响结构 · 不进入 Core · 不参与 learning · **仅用于治理判断**

### 下一阶段规则（自动约束）

| 级别 | 允许动作 |
|------|----------|
| 🟢 **Observe** | substitution_rate · core_vs_execute_match · policy drift |
| 🟡 **Tune** | L5 thresholds · yaml proposal_weights（4a） |
| 🔴 **Forbidden** | Core redesign · new runtime · synthesis restructure · learning expansion |

**🔴 解锁条件（learning expansion / v2.1）：** substitution_rate **< 10%** 且观测基线稳定。

### Final Seal 对账（R7）

| 封存项 | 台账 |
|--------|------|
| ARCHITECTURE FROZEN | ✅ 与 R6 Freeze Review 一致 |
| END STATE 四勾 | ✅ 已冻结 · 已封装 · 运行治理 · 仅观测调参 |
| config 键 `core_veto_l5` | 🟡 键名保留；语义=substitution（R6-O2） |
| Arbiter 代码存在 | 🟡 主链 dead；unittest 回退 only（R6-O1） |

### 最终一句话封存（EN）

> MQNN v2.0 is no longer an architecture under design, but a stabilized deterministic synthesis system governed by an external safety substitution layer, operating in a control plateau where only parameter-level governance remains valid.

### 最终一句话封存（ZH）

> MQNN v2.0 已不是设计中的架构，而是处于控制 plateau 的确定性合成系统；外置安全替换门控执行，结构已封箱，仅参数级治理有效。

---

## END STATE

✔ Architecture Truth 已封存  
✔ 不接受结构性变更（仅观测与调参）  
✔ 台账版本：**FINAL SEAL v2.0**

---

## R8 最终对账 + 治理补账实施 — 2026-06-18

> 结合 Final Seal 台账 · **最后一轮对账落账** · 仅 P0 doc + P1 observe（无拓扑变更）

### 对账：台账 vs 磁盘（补账前）

| 台账承诺 | 补账前 | 补账后 |
|----------|--------|--------|
| P0 名实 doc | 部分（module docstring） | ✅ `architecture.py` §XI + `NAME_TRUTH` + telemetry |
| P1 substitution_rate 等 | ❌ 未实现 | ✅ `GovernanceTracker` |
| P1 governance_flags | ❌ | ✅ v21_unlock / l5_tune_recommended |
| config governance 阈值 | ❌ | ✅ `convergence.governance.*` |
| substitution_rate 未知 | ❌ | ✅ 已 instrumented |
| backend 文档 | ❌ | ✅ `default.yaml` + architecture 注释 |

### 补账清单（R8 · 已编码）

| # | 项 | 落点 |
|---|-----|------|
| 1 | `GovernanceTracker` | `utils/ledger_os.py` |
| 2 | `export_governance()` | `LedgerRecorder` |
| 3 | telemetry `governance` + `architecture_*` + `name_truth` | `core/loop.py` |
| 4 | `convergence.governance` 阈值 | `config/default.yaml` |
| 5 | Final Seal §XI + VERSION 2.0 | `architecture.py` |
| 6 | 非生产 warning（core disabled） | `loop.py` telemetry |
| 7 | tests | `tests/test_ledger_os.py` |

**未做（刻意 · 冻结约束）：**

| 项 | 原因 |
|----|------|
| Arbiter `--legacy-arbiter` CLI | P2；仅 telemetry warning |
| 4a yaml 离线调参工具 | 需运行数据积累后 |
| v2.1 Core learning | substitution_rate 门槛未评估 |

### 治理指标（telemetry.governance）

| 字段 | 含义 |
|------|------|
| `l5_substitution_rate` | L5 override 步 / 总步 |
| `core_vs_executed_match_rate` | Core index == final |
| `sampled_vs_executed_match_rate` | policy sample == final |
| `policy_alignment_drift` | mean \|sampled - executed\| |
| `dominant_source_distribution` | Core 主导源计数 |
| `governance_flags.v21_learning_unlock_hint` | sub_rate < 10% |
| `governance_flags.l5_tune_recommended` | sub_rate > 15% |

### 测试

`tests/test_ledger_os.py` — 11 tests related batch OK（含 governance 2 项）

### R8 最终状态句

> Architecture FROZEN · Control Plateau · 治理变量已可观测 · 下一步仅为参数调优（L5/yaml）或数据满足门槛后 v2.1 评估。

---

## R9 铁律受控反思审计（Controlled Reflection Phase）— 2026-06-18

> Step1 来源复盘 + Step2 稳定性验证 + Step3 铁律分类 · **不改拓扑**

### 阶段定义

**CONTROLLED REFLECTION PHASE**：控制铁律 ❌ 不可解除；认知/解释铁律 ✔ 必须复盘。

---

### Step 1 — 铁律来源复盘（三问）

#### ① Core：唯一 synthesis node 还是权重聚合器？

| 层面 | 结论 |
|------|------|
| **Runtime（拓扑）** | ✅ **唯一 synthesis node** — 默认路径仅 `CognitiveCore.resolve()` 产出 pre-action（`loop.py` L242–251） |
| **Mechanism（机制）** | ✅ **确定性权重聚合器** — `Σ w_i·v_i → argmax`（`cognitive_core.py` L105–114），非 generative policy head |
| **精确表述** | **Single synthesis funnel + weighted aggregator**（两描述不矛盾） |

**解释层纠正**：称 Core 为「单意志 Agent」是 **错觉**；称 Core 为「唯一合成节点」在运行层 **成立**。

#### ② L5：veto 还是 latent substitution？

| 层面 | 结论 |
|------|------|
| **默认路径** | **Action substitution** — deny/fallback → `idle`（`loop.py` L276–279） |
| **非 latent substitution** | L5 `evaluate_risk(latent,…)` 读 latent，但 **不改变 latent**；`allow_logit_shape=false` 时不改 action index |
| **非纯 veto** | veto=拒绝但不替换；此处 **替换 execution** → substitution authority |
| **语义空间** | ❌ 不改变「语义空间」；仅改变 **discrete action index**（及 confidence/risk_score 元数据） |

#### ③ SemanticKernel：annotation 还是隐式 policy shaping？

| 层面 | 结论 |
|------|------|
| **不执行 action** | ✅ 仅产 `Intent`（`semantic_kernel.py` L94–104） |
| **非独立 policy** | ✅ 无 env.step / 无 gradient |
| **隐式 shaping** | 🟡 **成立** — `preferred_index` → Core `semantic` 通道 **w=0.25**（`cognitive_core.py` L101–102） |
| **精确表述** | **Annotation + synthesis bias channel**（非 annotation-only 的严格数学意义） |

---

### Step 2 — 铁律稳定性验证（N=80 TRAIN / N=60 RUN·EXPLORE · numpy · MockEnv）

| 指标 | TRAIN n=80 | RUN n=60 | EXPLORE n=60 |
|------|------------|----------|--------------|
| `l5_substitution_rate` | **0.0** | 0.0 | 0.0 |
| `core_vs_executed_match_rate` | **1.0** | 1.0 | 1.0 |
| `sampled_vs_executed_match_rate` | 0.21 | n/a | ~低 |
| `policy_alignment_drift` | 1.46 | n/a | — |

**executed 分布（TRAIN）：** reflect 70% · explore 24% · exploit 2.5% · idle 3.8%

**dominant_source：** planner 87.5% · semantic 12.5%

| 验证问题 | 结果 |
|----------|------|
| substitution 改变决策分布？ | **本样本未触发**（sub_rate=0）；条件分布不可测 → 需高风险场景补测 |
| Core vs executed mismatch 稳定？ | **稳定 100% match**（本样本 L5 未替换） |
| L5 结构性偏置某类 action？ | **本样本 L5 无偏置**；**reflect 偏置来自 planner/goal/Core 聚合**，非 L5 |
| policy sample ≠ execute？ | **是**（21% match）— 设计如此：Core 融合 ≠ policy sample；learning 绑 executed |

**统计局限：** MockEnv + 短窗 + numpy；substitution=0 不代表生产恒为 0。

---

### Step 3 — 铁律三分法

| 类别 | 定义 | 本系统铁律示例 | 复盘 |
|------|------|----------------|------|
| **Runtime Invariant** | 控制拓扑 / 调用序 | proposals→Core→L5→execute；Ledger 只读；无 Core gradient | ❌ **不可动** |
| **Statistical Invariant** | 行为统计 / 可测 | sub_rate、core_match、action 分布、dominant_source | ✔ **可测**（GovernanceTracker） |
| **Semantic Interpretation** | 解释 / 命名 / 认知模型 | 「单主权」「veto」「annotation-only」「Single-Agent OS」 | ✔ **可重写** |

**已纠正的解释铁律：**

| 旧解释 | 运行层真值 |
|--------|------------|
| Core = 单意志 | Core = 加权聚合节点 |
| L5 = veto-only | L5 = action substitution gate |
| Semantic = 纯 annotation | Semantic = annotation + 0.25 synthesis bias |
| 已完全收敛为 Single-Agent OS | **否** — 仅 synthesis funnel 收敛 |

---

### 隐藏问题对账

> 「是否过度当成已收敛的单主权结构？」

**🟡 是（解释层）/ 否（运行层）**

- **运行层成立**：单 synthesis funnel + L5 substitution gate（B+ 封存有效）
- **解释层错觉**：Core 非 learned will；Semantic 仍 shaping；policy 与 executed 常 diverge

---

### 受控反思规则（R9 起）

| 允许 | 禁止 |
|------|------|
| 重解释铁律、测统计 invariant、调 L5/yaml 参数 | 改 loop 拓扑、Core/L5 结构、Ledger 反馈控制 |
| 多模型叙事并存（aggregator vs node） | 解除 Runtime Invariant |

### R9 一句话

> 控制铁律已封箱；认知铁律进入受控复盘期 — Core 是「唯一漏斗上的聚合器」，L5 是「action 替换门」，Semantic 是「带权标注通道」。

---

## R10 第二次完整代码审计对账（Completion Scorecard）— 2026-06-18

> 用户十维完成度打分 vs 磁盘复验 · **与 Convergence 78 分双轨并存**

### 双轨评分（不可混用）

| 评分 | 分 | 度量对象 |
|------|-----|----------|
| **Completion Score（完成度）** | **70 / 100** | 全栈能力、名实、测试、记忆、训练真实水平 |
| **Convergence Score（收敛度）** | **78 / 100** | 控制拓扑是否封箱（R6–R7） |

> 完成度 70 ≠ 收敛度低；收敛度高 ≠ 算法完成度高。

### 十维对账总表

| 维度 | 用户分 | 台账 | 复验 |
|------|--------|------|------|
| ① 核心算法 | 75 | ✅ 采纳 | 名实下调合理 |
| ② 架构设计 | 90 | 🟡 采纳±2 | 见异议 A1–A3 |
| ③ 代码质量 | 88 | ✅ 采纳 | — |
| ④ 工程健壮性 | 80 | ✅ 采纳 | — |
| ⑤ 记忆系统 | 20 | ✅ 采纳 | — |
| ⑥ 情绪/创伤 | 5 | ✅ 采纳 | — |
| ⑦ 训练与学习 | 70 | ✅ 采纳 | — |
| ⑧ 可观测性 | 72 | 🟡 **73** | +GovernanceTracker（R8） |
| ⑨ 测试覆盖率 | 60 | ✅ 采纳 | 8.6% 实测成立 |
| ⑩ 文档与启动 | 85 | 🟡 **86** | architecture Final Seal §XI |
| **加权总分** | **70** | **70.1** | 6724 prod / 580 test 行 |

### 子项复验（代码证据）

| 子项 | 用户分 | 复验 |
|------|--------|------|
| RSSM WM | 85 | ✅ GRU 跨步 hidden 不持久 — 成立 |
| L5 Risk Field | 35 | ✅ 名大于实；**异议 B1**：实为 `64→128→64→1` 非 `64→32→1` |
| Credit | 90 | ✅ 最扎实模块 |
| Planner | 50 | ✅ 启发式 argmax；**异议 B2**：非 `0.5+success*0.3` 公式，为 `1.5+best.reward` |
| MCTS | 10 | ✅ UCB 单步 |
| PPO | 45 | ✅ Linear PG |
| OfflineRL | 30 | ✅ replay buffer |
| 三条账 | 90 | ✅ + governance 指标 |
| violation_classifier | — | ✅ 仅 `.eval()` hook，无推理路径 |

### 测试复验

| 项 | 用户 | 磁盘 |
|----|------|------|
| test 文件 | 8 | ✅ 8 |
| test methods（快测集） | ~14 | **21**（不含 `test_stability_1000` 长跑） |
| prod/test 行比 | 8.6% | **6724 / 580 = 8.6%** ✅ |
| 缺失模块 | Memory/Planner/Reward… | ✅ **R11 已补** `test_completion_modules.py` |

### 架构异议（相对用户审计时点）

| ID | 用户表述 | 补账后真值 |
|----|----------|------------|
| A1 | triple-decision-path 三路 | 🟡 **已改为两路**：`if core` / `else→arbiter`（R3） |
| A2 | patch 未 merge | 🟡 Convergence Patch 1–10 **已 merge**；StableCredit **已并入** credit.py |
| A3 | 名称幻觉未修复 | 🟡 **doc/alias 已部分修复**（R3/R8）；算法未 rename 类名 |
| A4 | MULTI-AUTHORITY 架构 70 | 🟡 默认路径 **B+ 单 funnel**；execution 仍 dual（L5） |
| A5 | CognitiveCore 未计入 | ❌ **已集成** loop + 测试 + ledger |

**若按当前磁盘重打「收敛性子项」：** 架构 convergence 可由 70 → **~82**（拓扑已封）；**不改变**用户_completion_总分 70（算法/记忆/测试短板仍在）。

### 与用户变动总结对账

| 变动 | 对账 |
|------|------|
| 核心算法 -10 | ✅ PPO/MCTS/L5 名实 |
| 架构 -2 | ✅；补账后收敛子项可上调但完成度架构仍 90 合理 |
| 测试 -15 | ✅ 8.6% 成立 |
| 记忆 -10 | ✅ |
| 训练 -10 | ✅ |
| 可观测 +2 | ✅；R8 governance +1 |

### 完成度 vs 收敛度 — 一句话

> **系统「能跑且拓扑已封箱」(78)，但「能力名实与测试债务未偿」(70)。**

### 冻结后优先级（Completion 视角 · 不改拓扑）

| P | 动作 |
|---|------|
| P0 | 接受双分制：对外报 Completion 70 / Convergence 78 |
| P1 | 补测：Memory/Planner/Reward 单测；长跑与快测分离 |
| P2 | 名实：类名保留 alias，对外 NAME_TRUTH 已够 |
| P3 | 记忆 O(n) 索引 — **属能力层**，非收敛层；Frozen 期可文档化不实现 |

---

## R11 依次补账实施（R10 优先级闭环）— 2026-06-18

> R10 Completion 视角冻结项 **依次落账** · **无控制拓扑变更**

### 补账清单

| P | 项 | 状态 | 证据 |
|---|-----|------|------|
| **P0** | 双分制对外暴露 | ✅ | `architecture.py` `SCORECARD` · `config/default.yaml` `scorecard:` · `loop.get_telemetry()` `scorecard` |
| **P1** | Memory/Planner/Reward/Goal/OfflineRL/UCB 单测 | ✅ | `tests/test_completion_modules.py`（9 methods） |
| **P1** | 长跑 / 快测分离 | ✅ | `MQNN_LONG_TEST=1` → 1000-step；`MQNN_TORCH_TEST=1` → torch smoke |
| **P2** | Memory O(n) 名实 doc | ✅ | `core/memory.py` module docstring |
| **P2** | L5 MLP 非 risk field doc | ✅ | `core/l5_kernel_torch.py` module docstring |
| **P2** | `--legacy-arbiter` CLI | ✅ | `main.py` → `cognitive_core.enabled=false` + warning |
| **P3** | 4a 离线权重调参工具 | ⏸ 延后 | Frozen 期仅文档；待 substitution_rate 样本 |

### YAML 修复

- `config/default.yaml`：`scorecard` 误嵌 `convergence.arbiter` 树 → **已拆为顶层 sibling**

### 测试复验（R11 后）

| 项 | R10 | R11 |
|----|-----|-----|
| test 文件 | 8 | **9**（+`test_completion_modules.py`） |
| test methods（默认快测） | ~21 | **33 total**（31 ok + 2 skipped：`MQNN_LONG_TEST` / `MQNN_TORCH_TEST`） |
| 默认 gate | 未分离 | `python -m unittest discover -s tests -p "test_*.py"` |
| 长跑验收 | 待指令 | `MQNN_LONG_TEST=1 python -m unittest tests.test_stability_1000 -k 1000` |
| torch 验收 | — | `MQNN_TORCH_TEST=1 python -m unittest tests.test_stability_1000 -k torch` |

### 双轨评分（不变）

| 评分 | 分 |
|------|-----|
| Completion | **70** |
| Convergence | **78** |

> R11 补测偿还 **测试债务**（⑨ 维度）；**不**上调 Completion 总分（记忆 O(n)、PPO 简化等待能力层）。

### R11 一句话

> R10 冻结清单已依次落账：双分 telemetry + 模块单测 + 快/长测分离 + 名实 doc + legacy CLI；拓扑仍 B+ funnel + L5 substitution gate。

---

## R12 Frontend OS v1.0 — 认知显影层 — 2026-06-18

> 用户 UI 架构协议 · **不改控制拓扑** · 观测 + 渲染层

### 三层架构

| 层 | 实现 |
|----|------|
| Telemetry Protocol | `utils/step_serializer.py` · `GET /state/canonical` · `WS /ws/os` |
| Cognitive Render | `frontend/os/js/render.js` |
| Visualization | `frontend/os/pages/*.html`（13 子模块页） |

### WebSocket 事件

`step_start` → `proposal` → `semantic` → `core_fusion` → `l5_gate` → `execution` → `learning_update` → `memory` → `world_model` → `telemetry` → `step_end`

### 入口

- **Frontend OS**：`http://host:port/os/`
- **Legacy 控制塔**：`http://host:port/dashboard/`

---

*本文件为 MQNN 补账唯一台账。任何模块职责不确定时，先更新此表，再动手。*
