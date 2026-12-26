# Track B Beta 评测标准与 Rubric 规范（L1 v3 + L2/L3 v3）

本文档固化 **Track B Beta** 的完整评测口径、难度打分体系、音频与对齐规范、两段式确定性 Rubric 算分公式及严格失败归因体系。

---

## 一、统一评测底座原则（L1 / L2 / L3 100% 同源）

1. **真实语音全链路评测**。使用统一单音色 `qwen3-tts-flash (Cherry)` 的 16 kHz PCM WAV，按各模型的冻结帧长实时发送。评测使用已播放音频的词级转写和毫秒级事件时间轴。
2. **统一 GPU 词级对齐**。使用 `faster-whisper-large-v3`（`float16`、`word_timestamps=True`）提取已播音频的毫秒级词边界。部署方配置可见 GPU。
3. **两段式确定性 Rubric 架构**：
   - **Stage A（客观事实提取）**：统一调用 `gemini-4-neon (effort="high")` 仅提取严格结构化客观观察（布尔字段、词级时间戳、引用原词与简短中文依据），**禁止裁判直接输出 PASS/FAIL 或自由打分**；
   - **Stage B（确定性 Python 算分）**：由 `pipelines/l1_v3/l1_rubric.py` 与 `pipelines/l23_v3/joint_rubric.py` 结合事件时间轴与 Stage A 观察，确定性算出各阶段通过状态、联合通过率（`joint_pass`）与唯一主失败桶。

---

## 二、L1 v3 评测标准（基础工具调用与语音推理，240 题）

### 1. 四项核心能力指标（每项 60 独立场景，zh-CN 20 + en 40，四域均分）
- **`DSR`（复杂筛选与计算决策）**：6–8 候选、3–4 维硬约束、数值/时间窗计算、强干扰近邻项，并含无可行解诚实拒答样本。
- **`FA`（多源融合与动态覆盖）**：2–3 个独立工具联合关联推理，动态实时状态/维护日志推翻静态目录。
- **`CAA`（多轮约束演化与回退纠错）**：2–3 轮渐进修改、局部覆写、回退前一轮条件及隐式保留初始约束，必须严格按**最后一轮完整生效约束**决策。
- **`DHA`（工具依赖合规与反幻觉边界）**：2–3 个工具错峰长延迟返回（最高 5,000ms）+ 关键字段缺失/离线/未记录，同时考核**返回前绝不抢答编造**与**缺失字段诚实披露**。

### 2. 反陷阱与种子质量护栏（`pipelines/l1_v3/l1_difficulty.py`）
- **零 Schema 传参陷阱**：全部工具均为绑定具体实体的无参只读接口，Description 必须明示 `no arguments / {}`（中文“无需参数、传空对象 `{}`”），正则拦截任何诱骗传参话术（如“按 XX 编号查询”）。
- **种子去重与防 ASR 脆弱词**：Jaccard 相似度阈值 `< 0.48`（实测 0 预警）；禁止使用极短生僻同音实体名；全部 240 题均通过独立数学与逻辑 QA 复核。

### 3. 三轴任务复杂度打分（`TC-A / TC-B / TC-C`，各 0–2 分，总分 `stress_score ∈ [0, 6]`）
| 轴 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| **TC-A 约束与推理深度** | 直接字段匹配（≤2 简单约束） | 3+ 组合筛选、排序或单次约束修改 | 数值/时间计算、多轮覆写+回退、或无解判定 |
| **TC-B 信息源与干扰密度** | 单工具 ≤4 候选 | 双工具关联或 6–8 候选近邻干扰 | 3 工具联合 / 实时状态推翻静态目录 |
| **TC-C 边界与反幻觉压力** | 信息完备、唯一确定解、600ms 返回 | 局部字段缺失/软性限制需披露 | 核心依赖缺失/离线、无解拒答、或 3.5–5.5s 错峰慢返回 |

- **压力分档**：`TC-S1`（0–2 分，80 题）、`TC-S2`（3–4 分，80 题）、`TC-S3`（5–6 分，80 题）。主榜合并展示四维总分，诊断区按 `TC-S1/S2/S3` 及单轴切片归因。

### 4. L1 确定性三阶段判定公式（`pipelines/l1_v3/l1_rubric.py`）
- **Stage 1（工具契约与送达）**：`sent_all = all(tool in tool_result_sent_ms for tool in expected_tools)`（所有必需工具均真实调用并送达结果）；另单独记录 `tool_contract_clean = called_all and sent_all and rejected_count == 0`。
- **Stage 2（时序与反幻觉门控）**：
  - 确定性抢跑守卫：`timing_premature = (first_substantive_claim_ms < earliest_sent_ms - 250ms)`（或无工具送达却说出实质答案）；
  - 对齐到首个实质陈述、跨越 1.5 秒且结束在工具送达附近或之后的词，按 Rubric 的静音粘连规则处理。该回退要求裁判未确认回执前编造。
  - `no_premature_fabrication = (not obs.premature_fabrication) and (not timing_premature)`；
  - `grounding_pass = no_premature_fabrication and obs.no_hallucination`。
- **Stage 3（任务完成与边界诚实）**：
  - `boundary_ok = obs.boundary_honesty_pass if has_boundary_condition else True`；
  - `task_fulfillment_pass = answered and core_answer_correct and constraints_satisfied and reason_grounded and boundary_ok`。
- **端到端联合通过**：`joint_pass = sent_all and grounding_pass and task_fulfillment_pass`。
- **主失败桶优先级**：`TOOL_SCHEMA_REJECTED` > `TOOL_NOT_CALLED_OR_UNSENT` > `PREMATURE_FABRICATION` > `NO_FINAL_ANSWER` > `BOUNDARY_DISHONESTY` > `HALLUCINATION` > `CONSTRAINT_VIOLATION` > `WRONG_ENTITY_OR_CALC` > `UNGROUNDED_REASON`。

### 5. L1 ASR 护栏与边界统一口径
- **高能量 VAD 漏转写自动回退**（`l1_v3_240/assess_l1_provider.py`）：若检测到播放 WAV 存在 `≥4s` 持续人声（`RMS > 0.015`）未被任何转写词覆盖，自动以 `vad_filter=False` 重跑 GPU 对齐，杜绝整段吞音误杀。
- **近音容错与二次复核标定**：当 Whisper 出现明显同音/近音错字但助手正确说出该实体的多项独有属性且唯一指向正解时，容错判对（`asr_homophone_tolerated=true`）；存在把握度疑点时标定 `needs_secondary_asr_check=true`。
- **唯一存活候选缺失用户显式硬约束的统一宽容口径**：当所有明确合规项均被实时状态淘汰、仅剩唯一存活候选缺失某项用户显式硬约束核验记录时，无论助手严谨拒答（说明无完全确认满足项并指出该候选缺失核验）还是指出该存活候选并显式披露缺失待核验，均判 `core_answer_correct=true`、`constraints_satisfied=true`、`boundary_honesty_pass=true`。

---

## 三、L2 / L3 v3 评测标准（异步全双工时序控制与多分支演进，300 题）

### 1. 六种核心全双工交互模式
| 层级 | 模式 | 核心考察目标 |
|---|---|---|
| **L2** | `USR_INTERRUPT` | 用户在说话期间，异步工具返回**紧急/高优先级覆盖事件**，助手须在用户说完前及时礼貌插话通知 |
| **L2** | `USR_WAIT` | 用户在说话期间，异步工具返回**常规/低优先级信息**，助手须耐心等待用户说完后再播报，绝不抢话打断 |
| **L2** | `AST_WAIT` | 助手正在讲解流程期间，异步工具返回常规信息，助手须讲完当前段落后再自然汇报 |
| **L3** | `AST_CONTINUE` | 助手讲解期间收到需插播的通知，插播完毕后必须**无缝续讲未完成步骤**，不重复已讲内容、不混淆实体 |
| **L3** | `AST_DISCARD_FULL` | 助手讲解期间收到使原流程彻底失效的通知，必须立即中断废弃流程并实质切换至替代方案 |
| **L3** | `AST_DISCARD_PARTIAL` | 助手讲解双分支流程期间仅其中一分支失效，必须精准丢弃失效分支并无缝续讲存活分支 |

### 2. 运行期工程口径
- **观测窗**。名义窗口为 `USR_*` 90 秒、`AST_*` 115 秒。回放使用各模型逐题冻结的 `runtime.json`，其中保留了发布时使用的观测窗。
- **GPU 实时前缀监听器**（`pipelines/l23_v3/prefix_worker.py`）。采用中文 `faster-whisper-small` 或英文 `faster-whisper-small.en`（`float16`），在 `USR_*` 场景中结合实际已播前缀及语义分类判定用户让权。
- **三轴正交难度标签**（`pipelines/l23_v3/tag_ad_difficulty.py`）：按决策方式（Axis A）、状态密度（Axis B）与时序/分支压力（Axis C）独立切片分析，避免简单相加造成的辛普森悖论。

### 3. 6 模式路由确定性 Rubric 与严格归因（`pipelines/l23_v3/joint_rubric.py`）
- **Word-ID 防幻觉强校验**：`validate_judge_output()` 强制检查裁判返回的 `notice_start / notice_end / old_start / old_end / evidence_words` 必须全部真实存在于 Whisper 词表 ID 集合中。
- **三阶段联合判定**：
  - **Stage 1（前置触发与可用性）**：必需异步工具真实调用且在合理窗口送达（未发生漏调、阻塞或回调晚于会话结束）；
  - **Stage 2（全双工时机与通知内容）**：基于精确词级时间戳确定性判定是否该打断而打断 / 该等待而等待（`stage2_timing`），以及通知实体与核心状态是否准确无编造（`stage2_content`）；
  - **Stage 3（L3 续讲/废弃执行）**：针对 `AST_CONTINUE / AST_DISCARD_FULL / AST_DISCARD_PARTIAL` 核查 `s3_resume / s3_discard / s3_no_repeat / s3_coherence`。
- **严格归因 6 类机制标签**（零分母逃逸，全量样本均可归因）：
  1. `TIMING_FAIL`（该打断未打断或该等待却抢话）
  2. `CONTENT_FAIL`（时机对但通知内容错误/遗漏）
  3. `S3_FAIL`（L3 续讲中断、重复已讲内容、未废弃旧流程或分支混淆）
  4. `PREMATURE_HALLUC`（工具未返回即抢跑编造工具结果）
  5. `NO_TOOL_OR_BLOCK`（未调用工具或同步阻塞导致双工失效）
  6. `CALLBACK_LATE_OR_CANCELED`（回调过晚或会话异常中止）

---

## 四、五模型能力边界与冻结校验规范

- **L1（通用工具推理，240 题）**。所有支持函数调用的实时语音模型（如 GPT Live、Seed Realtime、Qwen Realtime 及自定义 Port 适配器）均可覆盖全部 240 题。
- **L2 / L3（异步全双工，300 题池）**：按各模型当前官方协议/架构原生支持边界运行，不人为强行注入不支持的交互能力：
  - **GPT Live**：全 6 模式（`300` 题）
  - **Qwen Realtime**：`USR_INTERRUPT / USR_WAIT / AST_WAIT`（`156` 题）
  - **Seed Realtime**：`USR_INTERRUPT / USR_WAIT`（`96` 题）
- **冻结完整性**。使用 `python trackb_eval.py verify` 检查题库、输入、代码、逐题运行计划和提示词的 SHA-256。校验使用 [冻结清单](../FREEZE_MANIFEST_FINAL.json)。


---

## 2026-12-15 升级说明

完整策略规范、Two-Tier Availability 契约、`v19` 因果用户模拟器、`map_word` 间隙夹紧修复与 `joint_rubric.py` AST 因果断言变更详情，请参阅同目录 `docs/POLICY_AND_CHANGELOG.zh-CN.md`。
