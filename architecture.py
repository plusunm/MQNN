"""
MQNN 架构总览（mqnn_v1 子工程索引）

完整项目架构见上级目录：D:\\完美版\\ARCHITECTURE.py
本文件仅描述 mqnn_v1/ 内部结构。

----------------------------------------------------------------------
一、概念分层（5 层意识架构 → 工程映射）
----------------------------------------------------------------------

  L1 物理执行层 (Substrate)
  ├── env/mock_env.py              环境观测 / step，输出 State.vector
  ├── core/buffer.py               ExecutionBuffer：动作提交、checkpoint、rollback
  └── core/state.py                State / Action / Latent / Transition 统一类型

  L2 认知处理层 (Cognition)          [部分实现 / 字段预留]
  ├── core/state.py                emotion_vector, identity_snapshot 字段
  ├── core/memory.py               MemorySystem：向量检索 + 图导出（Agent OS）
  └── core/graph_memory.py         GraphMemory：事件链记忆（v0.7 认知环）

  L3 预测与决策层 (Simulation)
  ├── core/world_model.py          WorldModel 工厂（auto → torch / numpy）
  ├── core/world_model_torch.py    RSSM：Encoder + GRU Dynamics + KL + EMA
  ├── core/world_model_numpy.py    NumPy 降级版（无 PyTorch 时）
  ├── core/world_model_stub.py     v0.7 轻量 stub（认知环专用）
  ├── core/planner.py              启发式 + imagination 规划（Agent OS）
  ├── core/mcts_planner.py         MCTS 占位（v0.7 认知环）
  └── core/goal_generator.py       自主目标生成（memory + uncertainty + explore）

  L3.5 世界模型潜空间 (Latent MBRL)
  ├── encode(state) → Latent + uncertainty
  ├── rollout / predict / epistemic_reward
  └── training/world_model_train.py  在线训练步

  L4 元学习演化层 (Meta-Learning)     [stub / 轻量实现]
  ├── training/ppo.py              PPOPolicy 策略采样与更新
  ├── training/offline_rl.py       离线回放占位
  ├── core/strategy_evolver.py     策略变异 / 选择（v0.7）
  ├── patches/evolver_patch.py     StableStrategyEvolver：渐进进化
  └── training/evaluator.py          奖励 / loss 曲线记录

  L5 系统约束内核 (Constraint Kernel)
  ├── core/l5_kernel.py            L5 工厂（torch / numpy）
  ├── core/l5_kernel_torch.py      风险评分 + validate_and_shape + 违例计数
  ├── core/l5_kernel_numpy.py      NumPy 降级版
  ├── core/l5_violation_protocol.py  违规等级 ADVISORY / WARNING / CRITICAL
  ├── core/l5_risk_engine.py       多维风险合成（entropy + drift + uncertainty）
  ├── core/l5_violation_kernel.py  风险引擎 + 违规协议 + 漂移检测 组合门
  ├── core/drift_detector.py       状态漂移信号（v0.7 治理环）
  └── patches/l5_patch.py          StableL5Kernel：风险惯性平滑

----------------------------------------------------------------------
二、三条运行时心跳（Runtime Loops）
----------------------------------------------------------------------

  [A] Agent OS 主循环 — 生产默认入口
      文件：core/loop.py  (class MQNNLoop)
      启动：main.py → FastAPI + WebSocket + 后台 step_once()
      模式：RUN / TRAIN / EXPLORE
      流程：
        observe → encode → memory.retrieve → rollout+decide
        → l5.validate_and_shape → buffer.commit → env.step
        → multi-layer reward → credit → train(optional) → drift/rollback
        → telemetry → observability

  [B] v0.7 认知闭环 — 自主目标 + MCTS + 策略进化
      文件：core/cognitive_loop.py  (class CognitiveLoop)
      流程：
        perceive → graph_memory → goal_generator → mcts_planner
        → l5_violation_kernel.risk_shape → env.step
        → credit_assigner → world_model.train → strategy_evolver
        → graph_memory.add_event → observability

  [C] L5 治理环 — 纯安全治理（无环境依赖时可单测）
      文件：governed_loop.py  (class MQNNLoop)
      流程：
        state + action → l5_risk.evaluate → drift.detect
        → violation_protocol.evaluate → allow / modify / rollback

----------------------------------------------------------------------
三、稳定性补丁层 (v0.7+ Stability Patches)
----------------------------------------------------------------------

  patches/
  ├── stability_config.py    全局阈值：EMA_TAU, CREDIT_CLIP, DRIFT_THRESHOLD ...
  ├── stabilizers.py         EMA / RiskSmoother / IdentityDriftGate
  ├── credit_patch.py        StableCreditProcessor：信用 baseline + clip
  ├── trace_patch.py         StableTrace：规划轨迹平滑记录
  ├── evolver_patch.py       StableStrategyEvolver：渐进变异
  ├── l5_patch.py            StableL5Kernel：风险惯性 + 软门控
  └── __init__.py              StabilityBundle：一键绑定上述组件

----------------------------------------------------------------------
四、可观测性层 (Observability)
----------------------------------------------------------------------

  observability/
  ├── collector.py     遥测采集：credit / risk / reward 窗口
  ├── alerts.py        阈值告警
  ├── dashboard.py     build_dashboard() 聚合视图
  └── export.py        JSON / HTML 导出

  前端：
  ├── frontend/dashboard/index.html   纯 HTML 控制台（默认挂载，无需 npm）
  └── frontend/                       React + Vite（需 npm install + build）

----------------------------------------------------------------------
五、API 控制塔
----------------------------------------------------------------------

  api/
  ├── server.py        REST：/health /state /start /pause /mode /rollback ...
  └── websocket.py     实时遥测推送 ws://host:port/ws

  config/default.yaml  obs_dim / latent_dim / backend / reward_weights / L5 阈值

----------------------------------------------------------------------
六、训练子系统
----------------------------------------------------------------------

  training/
  ├── world_model_train.py   RSSM 单步训练
  ├── ppo.py                 策略梯度占位
  ├── offline_rl.py          离线 buffer 回放
  └── evaluator.py           指标滑动窗口

  utils/
  ├── reward_system.py       task + consistency + exploration + epistemic
  ├── config_loader.py       YAML 配置加载
  └── latent_viz.py          潜空间 2D 投影

----------------------------------------------------------------------
七、目录树（带职责注释）
----------------------------------------------------------------------

  mqnn_v1/
  ├── main.py                      # [入口 A] Agent OS 启动
  ├── governed_loop.py             # [入口 C] L5 治理环
  ├── architecture.py              # ← 本文件，架构注释索引
  │
  ├── core/
  │   ├── loop.py                  # [A] Agent OS 主心跳 MQNNLoop
  │   ├── cognitive_loop.py        # [B] v0.7 认知闭环 CognitiveLoop
  │   ├── state.py                 # 全局 dataclass 协议层
  │   ├── buffer.py                # 执行缓冲 + checkpoint
  │   ├── memory.py                # Agent OS 记忆系统
  │   ├── graph_memory.py          # v0.7 图记忆
  │   ├── planner.py               # Agent OS 规划器
  │   ├── mcts_planner.py          # v0.7 MCTS 占位
  │   ├── goal_generator.py        # v0.7 自主目标
  │   ├── credit.py                # Agent OS 信用分配
  │   ├── credit_assigner.py       # v0.7 反事实信用
  │   ├── world_model.py           # WorldModel 工厂
  │   ├── world_model_torch.py     # PyTorch RSSM
  │   ├── world_model_numpy.py     # NumPy RSSM
  │   ├── world_model_stub.py      # v0.7 stub
  │   ├── l5_kernel.py             # L5 工厂
  │   ├── l5_kernel_torch.py       # Agent OS L5（Action 级）
  │   ├── l5_kernel_numpy.py       # NumPy L5
  │   ├── l5_violation_protocol.py # 违规协议引擎
  │   ├── l5_risk_engine.py        # 风险评分
  │   ├── l5_violation_kernel.py   # v0.7 L5 组合门（dict 级 plan）
  │   ├── drift_detector.py        # 漂移检测
  │   ├── strategy_evolver.py        # 策略进化
  │   └── reasoning_trace.py       # 推理轨迹自解释
  │
  ├── patches/                     # 稳定性补丁包
  ├── observability/               # 遥测 / 告警 / 仪表盘
  ├── api/                         # FastAPI + WebSocket
  ├── env/                         # MockEnv 仿真环境
  ├── training/                    # 训练器
  ├── utils/                       # 奖励 / 配置 / 可视化
  ├── config/                      # default.yaml
  ├── frontend/                    # 控制台 UI
  └── tests/                       # 单元测试

  mqnn_runtime/                      # MVP 参考实现（独立 numpy 闭环）
  ├── main.py
  ├── core/loop.py                 # MQNNLoop（numpy 版，无 UI）
  ├── core/types.py
  ├── models/world_model.py
  ├── models/planner.py
  ├── l5_kernel/risk_shaper.py
  ├── memory/vector_memory.py
  └── training/                    # credit / drift / rollback / ema

----------------------------------------------------------------------
八、数据流（Agent OS 主路径 — FINAL SEAL v2.0 FROZEN）
----------------------------------------------------------------------

  MockEnv.observe()
       ↓ State.vector
  WorldModel.encode()  → Latent + uncertainty
       ↓
  MemorySystem.retrieve()  → mem_nodes
  Planner.decide() + optional policy.sample()  → proposals
  GoalSignalAdapter + SemanticKernel  → Intent (annotation only)
       ↓
  CognitiveCore.resolve()  → pre-action (weighted synthesis, sole funnel)
       ↓
  L5Kernel.validate_and_shape()  → substitution on deny/fallback; index preserve if allowed
       ↓
  ExecutionBuffer.commit()  → executed action
       ↓
  MockEnv.step()  → reward
  CreditAssigner.assign()  → credit on executed action
       ↓
  [TRAIN] WorldModelTrainer + PPOPolicy.update_executed()  (Linear PG, not full PPO)
  LedgerRecorder + GovernanceTracker  → observability only (no control feedback)
       ↓
  Telemetry → ObservabilityCollector → WebSocket → Dashboard

----------------------------------------------------------------------
十一、Architecture Truth Final Seal（CONTROL PLATEAU — 不可改拓扑）
----------------------------------------------------------------------

  STATUS:    ARCHITECTURE FROZEN
  PHASE:     CONTROL PLATEAU
  CLASS:     B+ Soft Unified Synthesis System
  ESSENCE:   Deterministic Synthesis + External Safety Substitution Gate
  SCORE:     78 / 100

  Tier 1 — CognitiveCore   weighted argmax synthesis → pre-action
  Tier 2 — L5              deny / fallback / substitution (NOT synthesis)
  Tier 3 — Learning        policy + world_model on executed action ONLY

  名实对照（NAME_TRUTH）:
    PPOPolicy      → Linear Policy Gradient
    MCTSPlanner    → UCB Action Scorer (UCBActionScorer alias)
    L5Kernel       → Safety Substitution Gate
    CognitiveCore  → Weighted Synthesis Engine

  唯一开放治理变量: L5 substitution rate (via utils/ledger_os.GovernanceTracker)

  禁止称谓: Single-Agent OS · Multi-Agent System · semantic-driven decision engine

----------------------------------------------------------------------
九、后端选型
----------------------------------------------------------------------

  config.backend = auto | torch | numpy
  auto：有 PyTorch → torch，否则 numpy

----------------------------------------------------------------------
十、启动命令
----------------------------------------------------------------------

  # Agent OS（推荐）
  cd D:\\完美版\\mqnn_v1
  python main.py

  # MVP 稳定性测试
  cd D:\\完美版\\mqnn_runtime
  python main.py --steps 1000

  # 架构索引
  python -c "import architecture; print(architecture.__doc__)"
"""

# 架构索引常量 — 供代码内引用，避免硬编码路径散落
VERSION = "2.0.0-control-plateau-frozen"
ARCHITECTURE_STATUS = "ARCHITECTURE_FROZEN"
ARCHITECTURE_PHASE = "CONTROL_PLATEAU"
NAME_TRUTH = {
    "ppo": "Linear Policy Gradient",
    "mcts": "UCB Action Scorer",
    "l5": "Safety Substitution Gate",
    "cognitive_core": "Weighted Synthesis Engine",
}
# Dual scorecard — do not conflate completion vs convergence (R10)
SCORECARD = {
    "completion_score": 70,
    "convergence_score": 78,
    "completion_note": "algorithm/name/test/memory debt",
    "convergence_note": "control topology frozen (B+ funnel)",
}
LAYERS = ("L1_substrate", "L2_cognition", "L3_simulation", "L3.5_latent", "L4_meta", "L5_constraint")
RUNTIME_LOOPS = {
    "agent_os": "core.loop.MQNNLoop",
    "cognitive_v07": "core.cognitive_loop.CognitiveLoop",
    "governed_l5": "governed_loop.MQNNLoop",
}
ENTRYPOINTS = {
    "agent_os": "main.py",
    "mvp": "../mqnn_runtime/main.py",
    "cognitive_v07": "core.cognitive_loop.CognitiveLoop",
    "governed_l5": "governed_loop.py",
}
