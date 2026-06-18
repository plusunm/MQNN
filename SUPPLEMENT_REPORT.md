# MQNN 补账汇总报告

> **日期**：2026-06-18  
> **范围**：Phase 2–4 历史补账 + 最近三轮对账（v0.7 / L5 / Phase 5）落地  
> **真源**：`D:\完美版\mqnn_v1\`  
> **台账**：`ACCOUNTING_LEDGER.md`

---

## 1. 执行摘要

本轮补账基于最近对账结论，**未重写** `core/loop.py` 骨架，**未合并** Runtime B（v0.7 认知环），**未按 Prompt 单文件覆盖** L5 工厂。

**已完成跃迁**：

| 阶段 | 状态 | 核心产出 |
|------|------|----------|
| Phase 2 统一入口 | ✅ | `credit.py` 主 credit、`train_mqnn` harness、`world_model` 工厂文档 |
| Phase 3 最小补缺 | ✅ | MCTS 扩展、offline_rl batch、Runtime A/B 标注 |
| Phase 4 能力扩展 | ✅ | collapse 检测、policy evolver、dashboard 权重 UI |
| **Phase 5 收敛层** | ✅ **本轮** | decision_arbiter、budget_guard、collapse 控制、L5 axiom、reward clamp |

**系统定位（对账后不变）**：

- **Runtime A**（`main.py` → `MQNNLoop`）= 生产 Agent OS  
- **Runtime B**（`cognitive_loop.py`）= v0.7 实验栈，**已存在、未接 main**  
- **Runtime C**（`governed_loop.py`）= 治理环，隔离  

---

## 2. 最近三轮对账 → 补账映射

### 2.1 v0.7 自主 Agent OS 对账

| 对账结论 | 补账动作 |
|----------|----------|
| goal_generator / strategy_evolver / cognitive_loop **已存在** | ❌ 未重写 |
| Prompt 指向错误文件 `core/loop.py` | ❌ 未合并 B→A |
| 主路径缺自主目标 | ⏸ 留作产品决策（optional goal 模式），非本轮 |
| Phase 5 优先于 v0.8 | ✅ 本轮实施 Phase 5 |

### 2.2 L5 Risk-aware Shaping 对账

| 对账结论 | 补账动作 |
|----------|----------|
| 实现已在 `l5_kernel_torch.py`，非 monolith | ❌ 未覆盖 `l5_kernel.py` 工厂 |
| `no_self_harm` / `truth_priority` 未 enforcement | ✅ `_check_hard_axioms()` |
| `update_from_violations` 为 stub | ✅ 轻量 online hook |
| loop 已集成 L5 | ✅ 保持，仅增强子模块 |

### 2.3 Phase 5 收敛层对账

| 对账结论 | 补账动作 |
|----------|----------|
| TRAIN/EXPLORE 中 policy **覆盖** planner | ✅ `DecisionArbiter` logits 融合 |
| collapse 仅遥测 | ✅ `CollapseController` → block train + exploration scale |
| 无 budget guard | ✅ `BudgetGuard` |
| API reward 无 clamp | ✅ `reward_weights_bounds` + server |

---

## 3. Phase 5 新增 / 修改文件

### 新增

| 文件 | 职责 |
|------|------|
| `core/decision_arbiter.py` | planner/policy 加权融合，替代串行 override |
| `patches/budget_guard.py` | MCTS sim、train step、evolver mutation 预算 |
| `patches/collapse_controller.py` | 坍缩 → 训练阻断 + 探索奖励衰减 |
| `tests/test_decision_arbiter.py` | 仲裁器单测（2 case） |

### 最小 patch

| 文件 | 变更 |
|------|------|
| `core/loop.py` | 接 arbiter/budget/collapse；train 条件化；遥测字段 |
| `core/l5_kernel_torch.py` | hard axioms + violation hook |
| `utils/reward_system.py` | `clamp_update()` + `exploration_scale` |
| `api/server.py` | set_reward_weights 返回 clamp 后权重 |
| `config/default.yaml` | `convergence.*` + `reward_weights_bounds` |
| `training/train_mqnn.py` | evolver 受 budget 约束 |
| `ACCOUNTING_LEDGER.md` | Phase 5 台账 |

---

## 4. 行为变化说明

### 4.1 决策路径（Before → After）

**Before**（Phase 4）：

```text
planner.decide → [TRAIN/EXPLORE: policy.sample 完全覆盖] → L5
```

**After**（Phase 5）：

```text
planner.decide → policy.sample（可选）→ DecisionArbiter 融合 → L5
```

模式默认权重（`config/convergence/arbiter/weights`）：

| 模式 | planner | policy |
|------|---------|--------|
| run | 1.0 | 0.0 |
| train | 0.55 | 0.45 |
| explore | 0.25 | 0.75 |

坍缩活跃时 planner 权重 +0.15（自动归一化）。

### 4.2 坍缩控制

检测到 `latent_collapsed` 后（下一步生效）：

- `block_train_on_collapse: true` → 跳过 WM/policy 训练  
- `exploration_scale_on_collapse: 0.3` → 探索奖励衰减  
- `recovery_steps: 8` → 渐进恢复 exploration scale  

### 4.3 L5 硬公理（最小）

- **no_self_harm**：`exploit` + risk > 0.88 或 `params.self_harm` → deny  
- **truth_priority**：高 uncertainty + 低 confidence 的 `exploit` → deny  

---

## 5. 仍 intentionally 未做

| 项 | 原因 |
|----|------|
| v0.7 并入 `main.py` | 违反 FREEZE-B；B 已完整可测 |
| v0.8 自科研 agent | 对账判定过早 |
| 重写 loop 为 cognitive_loop | 对账路径错误 |
| L5 monolith 覆盖工厂 | 破坏 torch/numpy 双后端 |
| MCTS 完整树搜索 | Phase 4+ 范围 |
| 1000 步稳定性长测 | 用户此前要求补账期不跑 |

---

## 6. 验收建议（用户指令后执行）

```bash
# 仲裁器单测（已通过）
python -m unittest tests.test_decision_arbiter -v

# headless 短训（numpy harness）
python main.py --train --steps 100

# P0 长验（可选）
python -m unittest tests.test_stability_1000 -k numpy
```

---

## 7. 台账进度

```text
Phase 1 建账           100%
Phase 2 统一入口       100%
Phase 3 最小补缺       100%
Phase 4 能力扩展       ~95%
Phase 5 收敛层         100%（本轮）
v0.7 并入 / v0.8       0%（明确不做）
```

---

## 8. 一句话总结

> MQNN Agent OS（Runtime A）已完成 **Phase 5 收敛补账**：决策从「policy 覆盖 planner」升级为 **仲裁融合**，坍缩从 **纯遥测** 升级为 **训练/探索控制**，L5 补上 **最小宪法 enforcement**，API 奖励权重 **有界 clamp**；v0.7 认知栈保持 **Runtime B 隔离**，未误写进主 loop。

---

*本报告与 `ACCOUNTING_LEDGER.md` 同步；后续变更请先更新台账。*
