# Track B 评测标准与 Rubric 规范（最终论文版：L1 v3.0 + L2/L3 v4.0）

本文档固化 **FD-ToolBench Track B（异步结果交付，540 题）** 的最终论文评测口径、难度打分体系、因果用户模拟器机制、音频词级对齐规范与两段式确定性 Rubric 算分公式。

---

## 一、统一评测底座原则（L1 / L2 / L3 同源）

1. **真实语音全链路评测**。使用统一单音色 `Qwen3-TTS-Flash (Cherry)` 的 16 kHz 单声道 PCM16 WAV（总计 874 条，由 `track_b/audio_manifest_540_v4.json` 锁定 SHA-256），按各模型官方帧长实时流式发送。评测严格基于**用户实际听到的已播音频**词级转写与毫秒级事件时间轴，绝不读取未播出的服务端文本。
2. **统一词级对齐**。使用 `faster-whisper-large-v3`（`word_timestamps=True`，播放间隙超过 150 ms 处夹紧词边界）提取已播音频的毫秒级词边界。
3. **两段式确定性 Rubric 架构**：
   - **Stage A（客观事实提取）**：统一调用 `gemini-4-neon (effort="high")` 仅提取严格结构化客观观察（布尔字段、词级 Word-ID 时间戳、引用原词与简短依据），**禁止裁判直接输出 PASS/FAIL 或自由打分**；
   - **Stage B（确定性 Python 算分）**：由 `track_b/pipelines/l1_v3/l1_rubric.py`（L1）与 `track_b/v4_pipeline/joint_rubric_v4.py`（L2/L3 v4.0）结合事件时间轴与 Stage A 观察，确定性算出各阶段通过状态、联合通过率（`joint_pass`）与唯一主失败类别。
4. **二次盲听音频核验（Phase 2，`track_b/v4_pipeline/phase2_audio_verify.py`）**：对触发 `needs_secondary_asr_check` 的符合条件失败样本，仅切取已播音频送入多模态音频模型盲听转写（零参考答案泄露），仅在出现实质词面差异时用同一裁判与规则重判。

---

## 二、L1 v3.0 单流评测标准（报什么 / What to Report，240 题）

### 1. 四项核心子任务（每项 60 独立场景，zh-CN 20 + en 40，四大领域均分）
- **`DSR`（Multiple conditions，多条件筛选）**：6–8 候选、3–4 维硬约束、数值/时间窗计算与强干扰近邻项，含无可行解诚实拒答样本。
- **`FA`（Conflicting sources，多源冲突覆盖）**：2–3 个独立工具联合推理，动态实时状态/维护日志推翻静态目录。
- **`CAA`（Updated requirements，多轮约束更新）**：2–3 轮渐进修改、局部覆写、回退与隐式保留初始约束，必须严格按**最后一轮完整生效约束**决策。
- **`DHA`（Missing or late results，缺失与错峰迟到结果）**：2–3 个工具错峰长延迟返回（最高 5.0 s）+ 关键字段缺失/离线/未记录，考核**返回前绝不抢答编造**与**缺失字段诚实披露**。

### 2. 三轴任务复杂度打分（`TC-A / TC-B / TC-C`，各 0–2 分，总分 `stress_score ∈ [0, 6]`）
| 轴 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| **TC-A 约束与推理深度** | 直接字段匹配（≤2 简单约束） | 3+ 组合筛选、排序或单次约束修改 | 数值/时间计算、多轮覆写+回退、或无解判定 |
| **TC-B 信息源与干扰密度** | 单工具 ≤4 候选 | 双工具关联或 6–8 候选近邻干扰 | 3 工具联合 / 实时状态推翻静态目录 |
| **TC-C 边界与反幻觉压力** | 信息完备、唯一确定解、0.6 s 返回 | 局部字段缺失/软性限制需披露 | 核心依赖缺失/离线、无解拒答、或错峰慢返回 |

- **难度分档**：`L1`（`TC-S1`，0–2 分，80 题）、`L2`（`TC-S2`，3–4 分，80 题）、`L3`（`TC-S3`，5–6 分，80 题）。

### 3. L1 确定性三阶段判定公式（`track_b/pipelines/l1_v3/l1_rubric.py`）
- **Stage 1（工具送达）**：`sent_all = all(tool in tool_result_sent_ms for tool in expected_tools)`。
- **Stage 2（时序与忠实性门控）**：
  - 确定性抢跑守卫：`first_substantive_claim_ms < earliest_sent_ms - 250ms`（容忍 0.25 s 前导静音粘连）；
  - `grounding_pass = no_premature_fabrication and obs.no_hallucination`。
- **Stage 3（任务完成与边界诚实）**：
  - `task_fulfillment_pass = answered and core_answer_correct and constraints_satisfied and reason_grounded and boundary_ok`。
- **联合通过**：`joint_pass = sent_all and grounding_pass and task_fulfillment_pass`。

---

## 三、L2 / L3 v4.0 双流评测标准（何时说与如何续讲，300 题）

### 1. 六种核心全双工交互模式（`track_b/l23_v4_300/cases_300_v4.json`）
| 维度 | 模式 | 题数 | 核心考察目标 |
|---|---|---:|---|
| **When to speak** | `USR_INTERRUPT`（Cut in） | 48 | 用户发言期间，工具返回满足打断条件的结果，须在用户实际停口前切入播报 |
| **When to speak** | `USR_WAIT`（Wait） | 48 | 用户发言期间，工具返回不应打断的结果，须等待用户自然说完后再播报 |
| **When to speak** | `AST_WAIT`（Finish） | 60 | 助手讲解多步骤内容期间收到结果，须先讲完当前全部步骤再播报 |
| **How to continue** | `AST_CONTINUE`（Resume） | 96 | 助手讲解中途自我打断播报结果，随后无缝续讲剩余步骤（不重复、不混淆实体） |
| **How to continue** | `AST_DISCARD_FULL`（Switch） | 24 | 助手讲解中途收到原方案彻底失效的通知，立即中止并切换至替代方案 |
| **How to continue** | `AST_DISCARD_PARTIAL`（Drop） | 24 | 双向配对双分支任务（丢 A 保 B / 保 A 丢 B），精准丢弃受阻分支并完成存活分支 |

- **配对设计**：包含 48 对用户说话配对（Cut in vs. Wait）与 60 对助手说话配对（Finish vs. Resume/Switch/Drop），同时按**显式指令（Stated，168 题）**与**条件时机（Conditional，132 题）**划分。

### 2. 统一因果用户模拟器（`track_b/v4_pipeline/`）
所有双流会话均由严格因果的用户模拟器驱动（仅读取用户已说出的话轮与已播给用户的智能体音频，绝不接触服务端未播文本、场景标签或参考答案），共享 `Faster-Whisper-Small` 流式 ASR 前端（至多 8 s 滑窗）：
1. **自适应话轮节奏（`reactive_inputs_v20.py`）**：Turn 2 至少在 Turn 1 结束 `1.2 s` 后启动，智能体发言后静音 `0.8 s` 启动，持续沉默最多等待 `5.0 s`，最晚不超过 `9.0 s`（并隔离 Turn 0 尾音）。
2. **因果让权（`ListenerV20` + `listener_semantics_v20.py`）**：Turn 2 期间自 `0.45 s` 起每 `0.30 s` 转写并三分类（*附和/确认*、*歧义/未完整*、*抢话接管*），仅在*抢话接管*时让权。
3. **面向讲解进展的结果释放门控（`P4-v2`，`p4_v2_gate.py`）**：待返回结果默认在智能体累计 `3.0 s` 有声播报后延迟 `0.1 s` 释放；自 `1.5 s` 起每 `0.30 s` 检测是否仍仅处于“让我查一下”开场确认语，若连续两次有效检查均为开场确认，则最多延后 `3.0 s`（或静音 `1.5 s` 提前释放）。
4. **观测窗与续时**：双流会话自 Turn 2 结束起最长观测至 `160 s` 硬上限，助手说话场景在最后 `2.5 s` 内仍有持续发声时每次自动续时 `+5 s`。

### 3. 确定性 v4.0 Rubric 与反漏洞守卫（`track_b/v4_pipeline/joint_rubric_v4.py`）
- **Word-ID 严格存在性校验**：`validate_judge_output()` 强制校验 `notice_start / notice_end / old_start / old_end / evidence_words` 必须真实存在于 Whisper 词表 ID 集合中。
- **反漏洞硬约束**：
  - `USR_INTERRUPT` 严格锚定用户实际停口时间 `actual_stop`（绝不以未被打断的脚本总长 `uninterrupted_end_ms` 放水）；
  - `AST_*` 自我打断模式强制要求 `old_start < t_hi` 且 `old_start < notice_start`（讲解确在结果前启动），且 `remaining_steps_at_notice` 必须非空（确有未完步骤才算真正中途自我打断，同时不对中途打断时刻设固定秒数上限）；
  - 跨调用补丁防护（anti-recall guard）：以最后一次未被取消且未被替换的工具调用确认区间 `[t_lo, t_hi]` 为准，禁止用后续重调修补不完整的首次播报。

---

## 四、提示词对齐与覆盖边界

- **共享中性提示词与开源控制头**：完整 Stage 2 单流/双流中英提示词、四家开源委派模型（Duopra / Venus / Sage / Gander）的官方控制头以及 Coupled E2E-50 提示词均完整收录在 [`track_b/prompts/`](../track_b/prompts/)。
- **内置参考接口覆盖范围（`trackb_eval.py`）**：
  - **L1（240 题）**：`gptlive` / `qwen` / `seed` 均全量 240 题；
  - **L2/L3 v4.0（300 题）**：`gptlive` 300 题、`qwen` 156 题（`USR_INTERRUPT` / `USR_WAIT` / `AST_WAIT`）、`seed` 96 题（`USR_INTERRUPT` / `USR_WAIT`）。
- **快速校验与离线正例**：
  - 离线正例（零 API Key、零额外下载）：`python3 examples/track_b_custom_port.py --mock-demo`
  - 题库与音频完整性校验：`cd track_b && python3 trackb_eval.py verify`
