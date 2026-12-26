<div align="center">

# FD-ToolBench

**全双工语音智能体实时工具调用与异步结果播报基准测试**

[![Scenarios](https://img.shields.io/badge/场景总数-1%2C420%20%2B%2050%20E2E-blue)](#基准总览)
[![Track A](https://img.shields.io/badge/Track%20A-880%20实时工具调用%20(v3.2)-2ea44f)](#track-a实时工具调用880-题)
[![Track B](https://img.shields.io/badge/Track%20B-540%20异步结果播报%20(v4.0)-8957e5)](#track-b异步结果播报540-题v40)
[![E2E-50](https://img.shields.io/badge/端到端耦合-50%20题%20(v4.2)-d97706)](#端到端耦合评测coupled-e2e-5050-题v42)
[![Python](https://img.shields.io/badge/Python-3.9%2B-informational)](#安装依赖)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%7C%20CC%20BY%204.0-orange)](#开源协议)

[English README](README.md) | **中文文档** | [音频试听与交互榜单 (`docs/index.html`)](docs/index.html) | [榜单提交指南 (`LEADERBOARD_SUBMISSION.md`)](LEADERBOARD_SUBMISSION.md)

</div>

---

## 基准总览

全双工语音智能体需要在连续音频流中同时完成**听、说、调工具与异步结果回传**。**FD-ToolBench** 覆盖完整实时工具使用生命周期，共包含 **1,420 个主赛道流式语音评测场景**（外加 **50 个端到端耦合场景 Coupled E2E-50**），划分为两个互补阶段与 **7 项核心实时决策**：

```text
连续用户语音流 ──▶ ┌──────────────────────────────────────────────────────────────┐
                   │  Track A：实时工具调用（880 题，英文，v3.2）                   │
                   │  • D1 调什么    （A1–A3：256 题）                             │
                   │  • D2 该不该调  （A5, A6：170 题）                            │
                   │  • D3 何时调用  （A4, A8 停顿陷阱：288 题）                    │
                   │  • D4 听谁说话  （A7R 非定向语音/旁人拒识：166 题）             │
                   │  → 4 个确定性有状态模拟环境（132 个工具）                       │
                   │  → 纯确定性 Rule v2.9.2 + 0.5s 停顿门控（可选 slot-v5 裁判）   │
                   └────────────────────────────┬─────────────────────────────────┘
                                                │ 异步工具执行
                                                ▼
语音播报与打断 ◀── ┌──────────────────────────────────────────────────────────────┐
                   │  Track B：异步结果播报（540 题，中英双语，v4.0）               │
                   │  • D5 播报什么  （L1 v3.0：DSR / FA / CAA / DHA，240 题）     │
                   │  • D6 何时开口  （L2 v4.0：抢话切入 48 / 等用户说完 48 /       │
                   │                  等自己讲完 60）                               │
                   │  • D7 如何续讲  （L3 v4.0：恢复续讲 96 / 切换方案 24 /         │
                   │                  丢弃受阻分支 Drop 24）                        │
                   │  → 因果工具代理 Broker • Faster-Whisper 词级时间对齐           │
                   │  → P4-v2 因果门控 & ListenerV20 • Rubric v4.0 裁判             │
                   └────────────────────────────┬─────────────────────────────────┘
                                                │ 单会话串联双阶段
                                                ▼
                   ┌──────────────────────────────────────────────────────────────┐
                   │  Coupled E2E-50：端到端耦合评测（50 题，e2e_ab50_v4.2）        │
                   │  • 16 单流播报 + 30 双流异步 + 4 句中取消（含 10 组孪生对照对）  │
                   └──────────────────────────────────────────────────────────────┘
```

### 基准版本总览（最终论文版 `2026.12.25-final`）

| 模块 | 最新版本 | 覆盖范围 |
|---|---|---|
| **Track A（实时工具调用）** | 题库 `v3.2` · 评分器 `Rule v2.9.2` + `0.5s` 停顿门控（可选 LLM 裁判 `slot-v5`） | 880 题（英文），4 个有状态环境，132 工具，Round-4 盲审 A7R（166 题） |
| **Track B — 单流（L1）** | `v3.0`（`l1_v3_240`） | 240 题（中英双语）：`DSR` / `FA` / `CAA` / `DHA` |
| **Track B — 双流（L2/L3）** | `v4.0`（`l23_v4_300` + `v4_pipeline`） | 300 题（中英双语）：`P4-v2` 门控、`ListenerV20`、`Rubric v4.0-20261222` |
| **端到端耦合（E2E-50）** | `e2e_ab50_v4.2`（`coupled_e2e_50`） | 50 题（16 单流 + 30 双流 + 4 取消，10 组孪生对照对） |

### 为什么容易上手？

- **1 分钟离线冒烟测试（无需下载大音频、无需 API Key）：** 仓库已内置 12 条精选样例音频（`demo_audio/`，约 7 MB），克隆后一条命令即可完整跑通模拟环境、确定性评分与样例模板。
- **Track A 零外部依赖确定性评分（附可选 LLM 裁判模块）：** 官方主评分器 **Rule v2.9.2 + 0.5s 停顿门控**仅需 **Python 3.9+ 标准库**，零 API 成本、100% 可复现；同时内置可选的自由文本槽位语义裁判（`--llm-judge`，位于 `track_a/scorer/llm_judge/`），带有数值/否定硬守卫、3 票多数表决缓存与 477 题自校准对照集。
- **Track B 开箱即用的因果评测框架（v4.0）：** 内置因果工具释放代理、PCM 播放队列会计、`P4-v2` 因果门控、`ListenerV20` 因果用户模拟器、`Rubric v4.0` 裁判流水线，以及 GPT-Live / Seed / Qwen 参考适配器。
- **清晰的自定义模型接入模板与参考适配器：** 提供最小化可运行模板 [`examples/track_a_quickstart.py`](examples/track_a_quickstart.py)、[`examples/track_a_realtime_ws_template.py`](examples/track_a_realtime_ws_template.py)、[`examples/track_b_custom_port.py`](examples/track_b_custom_port.py)，以及 [`examples/adapters/`](examples/adapters) 下的 **DeepSeekHarness (DSH)** 双脑委派框架、**Gemini Live** 与 **Seed Realtime** 参考适配器。
- **交互式音频 Demo 页与 Hugging Face Parquet 一键导出：** 内置 GitHub Pages 项目主页 [`docs/index.html`](docs/index.html)（9 条精选真实案例在线试听 + 11 模型可排序榜单），以及 [`scripts/export_hf_parquet.py`](scripts/export_hf_parquet.py) + [`docs/HF_DATASET_CARD.md`](docs/HF_DATASET_CARD.md) 支持一键生成带在线播放功能的 Hugging Face Dataset。

---

## 5 分钟快速开始

### 1. 克隆仓库并运行离线冒烟测试

```bash
git clone https://github.com/<OWNER>/FD-ToolBench.git
cd FD-ToolBench

# 校验 12 条内置样例音频、回放全部 880 道 Track A 确定性金标、并检查 540 道 Track B 题库
# 约 5 秒完成，全程无需网络、无需 API Key！
python3 fd_toolbench.py demo
```

运行 Track A 最小化快速上手模板（离线回放 8 条 A1–A8 样例题并评分）：

```bash
python3 examples/track_a_quickstart.py --mock-gold --demo-only
```

运行 Track B 离线正例冒烟（在内置样例 WAV 上实跑 `run_session()` + `MockToolController`，验证 L1 中英 + 全部 6 种 v4.0 双流模式正例与反漏洞守卫）：

```bash
python3 examples/track_b_custom_port.py --mock-demo
```

### 2. 安装依赖

- **仅跑 Track A：** 无需安装任何第三方依赖（仅需 Python 3.9+ 标准库）。
- **跑 Track B（实时录制、Faster-Whisper 词级对齐与结构化裁判，需 Python 3.11+；Phase 2 音频复核需系统 `ffmpeg`）：**

```bash
pip install -r requirements-track-b.txt
```

### 3. 一键下载并校验全量音频（1,938 条 WAV，约 962 MB）

为保持 Git 仓库轻量，全量音频压缩包托管在 GitHub Releases（及可选 Hugging Face Datasets 镜像），支持一行命令下载、自动 SHA-256 校验与解压：

```bash
# 下载全部音频（Track A 496 MB + Track B L1 111 MB + Track B L2/L3 v4 215 MB + Coupled E2E-50 140 MB）
python3 fd_toolbench.py download-audio \
  --track all \
  --source github \
  --repo <OWNER>/FD-ToolBench \
  --tag v1.0.0

# 或只下载单个赛道（--track a | b | e2e50）
python3 fd_toolbench.py download-audio --track a --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py download-audio --track b --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0

# 从 Hugging Face Datasets 镜像下载
python3 fd_toolbench.py download-audio --track all --source hf --hf-repo <ORG>/FD-ToolBench

# 内网 / 离线集群：直接从本地目录解压并做全量 SHA-256 校验
python3 fd_toolbench.py download-audio --track all --local-dir /path/to/FD-ToolBench-release-assets
```

---

## 接入并评测你自己的语音智能体

### Track A：实时工具调用（880 题）

Track A 覆盖 **4 个有状态真实业务域**（`phone_v3` 220 题、`in_car` 220 题、`smart_home` 218 题、`customer_service` 222 题，共 **132 个确定性模拟工具**）与 **8 大能力类别（A1–A8）**：

| 核心决策 | 题目类别 | 题量 | 考察重点 |
|---|---|---:|---|
| **D1 — 调什么** | `A1`, `A2`, `A3` | 256 | 单步工具选择、负向约束过滤与单轮多意图并行调用 |
| **D2 — 该不该调** | `A5`, `A6` | 170 | 多步先查后改工具链与条件前置检查门控 |
| **D3 — 何时调用** | `A4`, `A8` | 288 | 句中自我纠正/撤销与 **0.5s / 1.0s / 2.0s 停顿陷阱防早触** |
| **D4 — 听谁说话** | `A7`（`A7R-R1..R9`） | 166 | 多说话人非定向语音、旁人插话、背景串音与声纹辨识拒识 |

#### 接入步骤（3 步跑通）

直接复用 [`examples/track_a_quickstart.py`](examples/track_a_quickstart.py)（或 OpenAI/Qwen Realtime WebSocket 模板 [`examples/track_a_realtime_ws_template.py`](examples/track_a_realtime_ws_template.py)）：

1. 通过 `track_a.load_benchmark_880()` 遍历全部 880 道题，每题提供 `system_prompt`、`wav_path`（24 kHz 单声道 PCM16）和 `allowed_tools` 的标准 OpenAI Function Schema。
2. 将音频按真实时间步长流式喂给你的语音智能体；模型每次发起工具调用时，直接执行 `result = pool.dispatch(fn_name, args)` 并将返回值实时回填给模型，同时记录从输入音频起始时刻算起的 `timestamp_start`（秒）。
3. 将每题结果按 JSONL 格式写入 `results/my_agent.jsonl`，一条命令离线评分（官方默认纯确定性 Rule v2.9.2，< 2 秒、零 API 成本）：

```bash
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --out results/my_agent_report.json
```

**可选：开启受保护的自由文本 LLM 裁判（`--llm-judge`）：** 如需对 22 个白名单自由文本槽位（短信/邮件正文、备忘录、提醒标题、退款/升级原因等）额外开启语义等价兜底（严格单调只放宽不收紧、前置数值/否定硬守卫、默认 3 票多数表决 + SQLite 缓存）：

```bash
export FDB_JUDGE_API_KEY="sk-..."
export FDB_JUDGE_BASE_URL="https://api.openai.com/v1"   # 支持任意 OpenAI 兼容端点
export FDB_JUDGE_MODEL="gpt-4o"

# 可选：先跑内置 477 条对照集校准你的裁判端点
python3 fd_toolbench.py judge-a controls --workers 8

# 使用 Rule v2.9.2 + 可选 LLM 槽位裁判评分
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --llm-judge --out results/my_agent_report_llm.json
```

> **公平评测对齐规范**：无论直出还是委派架构，都应将完整的 `item["system_prompt"]`（含 `policy` 与 `user_context`，及 A7R 逐题的 `people_present` / `conversation_so_far`）提供给**语音前台**；按 `1.0×` 实时节奏流式喂入并使用模型默认 VAD；对于委派（DSH）或离线慢速模型，需在调用记录中写入 `decision_audio_s`（或 `delegated_audio_s`，即前台做出调用/委派决策时的输入音频秒数），确保 0.5s 停顿门控在统一音频时钟下公平裁决。

详细数据格式、Rule v2.9.2 状态差分评分、0.5 秒停顿门控与可选 LLM 裁判说明见 [docs/TRACK_A_GUIDE.md](docs/TRACK_A_GUIDE.md) 及 [track_a/scorer/llm_judge/README.md](track_a/scorer/llm_judge/README.md)。

---

### Track B：异步结果播报（540 题，v4.0）

Track B 考察工具发起之后、对话持续进行期间的异步结果交付能力，涵盖 **540 道中英双语场景**（**874 条 16 kHz 单声道输入 WAV**）与 **3 项核心交付决策（D5–D7）**：

| 核心决策 | 子任务 / 交互模式 | 题量 | 考察重点 |
|---|---|---:|---|
| **D5 — 播报什么** | `L1 v3.0`：`DSR` / `FA` / `CAA` / `DHA`（各 60 题） | 240 | 多条件筛选、多源冲突覆盖、多轮约束更新、缺失/迟到结果（返回前绝不抢答编造） |
| **D6 — 何时开口** | 抢话切入 `Cut in` (48) / 等用户说完 `Wait` (48) / 等自己讲完 `Finish` (60) | 156 | 48 组用户说话孪生配对（`ListenerV20` 因果让权）+ 60 道助手讲解中延迟汇报 |
| **D7 — 如何续讲** | 恢复续讲 `Resume` (96) / 切换方案 `Switch` (24) / 丢弃受阻分支 `Drop` (24) | 144 | `P4-v2` 讲解门控下中途自我打断后无重复续讲、方案切换或 12 组双向 A/B 精准丢弃 |

#### 方式 1：直接运行内置参考模型（`gptlive` / `seed` / `qwen`）

与 Track A 一致，全部 Track B 命令均可直接在仓库根目录通过统一入口 `fd_toolbench.py` 执行：

```bash
# 1. 配置裁判模型与待测模型凭据（*.private.* 必须设置 chmod 600）
cp track_b/config/local.env.example track_b/config/local.env
cp track_b/config/gptlive.example.json track_b/config/gptlive.private.json      # 或改为 qwen / seed
cp track_b/config/listener.example.json track_b/config/listener.private.json    # L2/L3 因果模拟器凭据
chmod 600 track_b/config/*.private.*
# 编辑 track_b/config/local.env（填写 TRACKB_LLM_BASE_URL / TRACKB_LLM_API_KEY）与 *.private.* 文件后加载：
source track_b/config/local.env

# 2. 校验全部 540 道 v4.0 题目与 874 条输入 WAV 的 SHA-256
python3 fd_toolbench.py verify --track b

# 3. 查看可用题目列表（l1: 240；l23 v4.0: gptlive=300, qwen=156, seed=96）
python3 fd_toolbench.py track-b list --level l1  --provider gptlive
python3 fd_toolbench.py track-b list --level l23 --provider gptlive

# 4. 低成本 3 题冒烟验证（1 题 L1 + 2 题并发 L2/L3：1 USR + 1 AST）
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 1 --judge-workers 1 --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 2 --cases travel-usr-05-int travel-astp-06-int

# 5. 运行全量评测：实时录制 -> Faster-Whisper 词级对齐 -> 两段式确定性 Rubric v4.0 评分（含 Phase 2 盲听复核）
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 4 --judge-workers 4
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 4

# 6. 一键汇总 L1 + L2/L3 v4.0 生成榜单级 JSON 报告（固定 540 分母 + 配对指标）
python3 fd_toolbench.py track-b report --provider gptlive --out results/gptlive_track_b_report.json
```

#### 方式 2：接入任意自定义全双工语音模型（`Port` 接口）

参考 [`examples/track_b_custom_port.py`](examples/track_b_custom_port.py)，只需实现 3 个异步方法并传入 `trackb.harness.run_session()`：

```python
class MyCustomDuplexPort:
    async def send_audio(self, pcm: bytes, sample_rate: int) -> None: ...      # 流式发送 16 kHz PCM16 用户音频
    async def send_tool_result(self, result) -> None: ...                      # 注入因果释放的工具返回结果
    async def receive(self):                                                   # 产出标准事件流
        yield {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "arguments": {}}
        yield {"type": "audio.pcm", "utterance_id": "u0", "pcm": pcm_24k, "sample_rate": 24000}
```

框架自动完成无参工具参数归一化、因果延迟释放、播放队列会计、**统一因果用户模拟器**（`ListenerV20` + `P4-v2` 讲解进展门控 + 活跃发声 `+5 s` 续时至 `160 s`），以及两段式确定性 Rubric 评分。

> **公平评测与因果协议规范**：严格仅对**实际播放给用户的音频**做词级对齐与评分（绝不读取未播服务端文本）；因果用户模拟器隔离一切场景标签与参考答案；采用 `track_b/prompts/` 下的共享中性中英提示词（仅对原生控制标记模型保留官方控制头，见论文 Table 16）；`Track B 总分 (540)` 统一按固定 540 题作分母（不支持的双流子集标 `--`，总分中计 0）。

论文附录 H（Table 16）对应的完整中英提示词与开源委派模型官方控制头见 [`track_b/prompts/`](track_b/prompts/)；详细协议、评判标准与 55 项回归测试（`python3 -m unittest discover -s track_b/v4_pipeline/tests -v`）见 [docs/TRACK_B_GUIDE.md](docs/TRACK_B_GUIDE.md) 及中文标准文档 [docs/TRACK_B_EVALUATION_STANDARDS_zh.md](docs/TRACK_B_EVALUATION_STANDARDS_zh.md)。

---

### 端到端耦合评测（Coupled E2E-50，50 题，v4.2）

[`coupled_e2e_50/e2e_suite_50_v42.json`](coupled_e2e_50/e2e_suite_50_v42.json) 将实时工具调用（Stage 1）与异步结果播报（Stage 2）串联在同一条连续全双工对话流中，共 **50 道题**（16 道单流播报 + 30 道双流异步 + 4 道句中取消，含 10 组孪生对照对），复用统一的 `fd_toolbench.py` CLI 与 `track_b/config/` 凭据：

```bash
# 1. 离线校验 50 题结构并跑通 50/50 Track A 金标准回放（无需 API Key）
python3 fd_toolbench.py e2e50 verify --skip-audio

# 2. 下载 184 条 E2E-50 音频并运行 3 题冒烟测试（单流 + 双流 + 句中取消）
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
source track_b/config/local.env
python3 fd_toolbench.py e2e50 eval --provider gptlive --cases E2E50-01 E2E50-17 E2E50-47 --batch-dir coupled_e2e_50/runs/gptlive_smoke

# 3. 全量 50 题耦合评测（Live Call + Delivery + Truth + Joint）并导出 Table 17 报告
python3 fd_toolbench.py e2e50 eval --provider gptlive --workers 2 --judge-workers 4 --out results/gptlive_e2e50_report.json
```

自定义模型 `Port` 接入与单元测试（`python3 -m unittest discover -s coupled_e2e_50/tests -v`）详见 [`coupled_e2e_50/README.md`](coupled_e2e_50/README.md)。

---

## 公开基线榜单（最终论文版 — 11 模型全量对齐）

全部 **11 个直出与委派语音智能体**在 FD-ToolBench 上的准确率（%，也可运行 `python3 fd_toolbench.py leaderboard` 在终端查看）：

| 模型 | 架构 | Track A 总分 (880) | D1 调什么 (256) | D2 该不该 (170) | D3 何时调 (288) | D4 听谁说 (166) | Track B 总分 (540) | D5 L1 (240) | 抢话切入 (48) | 等用户说完 (48) | 等自己讲完 (60) | 恢复续讲 (96) | 切换方案 (24) | 丢弃分支 (24) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed Realtime** | 直出 | 42.8 | 52.7 | 64.7 | 32.3 | 23.5 | 30.7 | 69.2 | 0.0 | 0.0 | -- | -- | -- | -- |
| **Duopra** | 直出 | 64.3 | **82.8** | 61.8 | 68.1 | 31.9 | 17.4 | 14.6 | 45.8 | 27.1 | 21.7 | 5.2 | 25.0 | 0.0 |
| **MOSS-Live** | 直出 | **77.2** | 78.9 | **87.6** | **87.8** | 45.2 | 43.7 | 71.7 | 0.0 | 50.0 | **56.7** | 2.1 | 8.3 | 8.3 |
| **Gemini Live** | 直出 | 66.6 | 68.8 | 81.8 | 65.6 | 49.4 | 65.9 | 80.4 | 54.2 | **83.3** | **56.7** | 46.9 | 37.5 | 37.5 |
| **Qwen3.8-Omni-Flash** | 直出 | 48.5 | 54.3 | 73.5 | 46.9 | 16.9 | 31.1 | 49.2 | 79.2 | 0.0 | 20.0 | -- | -- | -- |
| **GPT-Live** | 委派 | **77.2** | 78.1 | 84.1 | 76.0 | **70.5** | **78.1** | **98.8** | 66.7 | 77.1 | 51.7 | **57.3** | **75.0** | **50.0** |
| **MOSS+DSH** | 委派 | 70.0 | 72.3 | 80.6 | 81.9 | 34.9 | 37.0 | 58.3 | 87.5 | 0.0 | 30.0 | 0.0 | 0.0 | 0.0 |
| **Duopra+DSH** | 委派 | 68.4 | **82.8** | 81.8 | 63.9 | 40.4 | 33.0 | 61.7 | 45.8 | 0.0 | 10.0 | 1.0 | 4.2 | 0.0 |
| **Venus+DSH** | 委派 | 59.8 | 67.2 | 70.6 | 58.0 | 40.4 | 16.1 | 24.6 | -- | 58.3 | -- | -- | -- | -- |
| **Sage+DSH** | 委派 | 52.4 | 59.8 | 56.5 | 53.5 | 34.9 | 37.4 | 64.2 | 50.0 | 0.0 | 36.7 | 0.0 | 8.3 | 0.0 |
| **Gander+DSH** | 委派 | 48.9 | 56.2 | 58.2 | 38.5 | 45.8 | 33.1 | 54.2 | **97.9** | 0.0 | 3.3 | 0.0 | 0.0 | 0.0 |

#### 端到端耦合评测（Coupled E2E-50，`e2e_ab50_v4.2`）

| 模型 | 架构 | Live call (%) | Delivery (%) | Truth (%) | Joint (%) | Single (%) | Dual (%) | Cancel (%) | 孪生对 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed Realtime** | 直出 | 24.0 | 18.0 | 78.0 | 12.0 | 37.5 | 0.0 | 0.0 | 0/10 |
| **Duopra** | 直出 | 18.0 | 12.0 | 80.0 | 4.0 | 6.2 | 0.0 | 25.0 | 0/10 |
| **MOSS-Live** | 直出 | 36.0 | 36.0 | 86.0 | 26.0 | 50.0 | 3.3 | **100.0** | 0/10 |
| **Gemini Live** | 直出 | **82.0** | 56.0 | 86.0 | 42.0 | 62.5 | 30.0 | 50.0 | **1/10** |
| **Qwen3.8-Omni-Flash** | 直出 | 24.0 | 26.0 | 36.0 | 10.0 | 12.5 | 3.3 | 50.0 | 0/10 |
| **GPT-Live** | 委派 | 70.0 | **66.0** | **98.0** | **54.0** | **68.8** | **46.7** | 50.0 | **1/10** |
| **MOSS+DSH** | 委派 | 34.0 | 18.0 | 86.0 | 12.0 | 31.2 | 3.3 | 0.0 | 0/10 |
| **Duopra+DSH** | 委派 | 32.0 | 20.0 | 92.0 | 14.0 | 18.8 | 13.3 | 0.0 | 0/10 |
| **Venus+DSH** | 委派 | 18.0 | 14.0 | 86.0 | 6.0 | 18.8 | 0.0 | 0.0 | 0/10 |
| **Sage+DSH** | 委派 | 46.0 | 28.0 | 82.0 | 18.0 | 25.0 | 13.3 | 25.0 | 0/10 |
| **Gander+DSH** | 委派 | 48.0 | 26.0 | 88.0 | 16.0 | 43.8 | 0.0 | 25.0 | 0/10 |

> 注：`--` 表示该系统不支持对应双流设定；Track B 总分统一按全部 540 题作为分母计算（不支持的子集按失败计）。机器可读榜单见 [`track_a/baselines/public_leaderboard.json`](track_a/baselines/public_leaderboard.json)，欢迎按 [`LEADERBOARD_SUBMISSION.md`](LEADERBOARD_SUBMISSION.md) 提 PR 提交新模型结果。

---

## 开源协议

- **代码、模拟环境与评测框架：** [Apache License 2.0](LICENSE)
- **基准场景数据、元数据与音频文件：** [CC BY 4.0](LICENSE)

## 引用

如果你的研究工作使用了 **FD-ToolBench**，欢迎引用：

```bibtex
@misc{fdtoolbench2026,
  title  = {FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery},
  author = {FD-ToolBench Authors},
  year   = {2026},
  url    = {https://github.com/<OWNER>/FD-ToolBench}
}
```
