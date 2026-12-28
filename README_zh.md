<div align="center">

# FD-ToolBench（中文简介）

面向全双工语音智能体的实时工具调用与异步结果播报基准。

Yewei Zhou<sup>1*</sup>, Xinru Wang<sup>1*</sup>, Yihua Teng<sup>2†</sup>, Xudong Xie<sup>2†</sup>, Linpeng Chen<sup>3</sup>, Hao Chen<sup>3</sup>, Shaojun Zhang<sup>1</sup>, Guoliang Fan<sup>3</sup>, Bin Zhang<sup>3†</sup>, Zhiwei Xu<sup>1†‡</sup>, Pengjie Ren<sup>1</sup><br>
<sup>1</sup>山东大学 · <sup>2</sup>华为 · <sup>3</sup>中国科学院自动化研究所

[English README](README.md) · [项目主页](https://royzywei.github.io/FD-ToolBench/) · [Release `v1.0.0`](https://github.com/RoyZYWei/FD-ToolBench/releases/tag/v1.0.0) · [提交打榜](LEADERBOARD_SUBMISSION.md)

</div>

<p align="center">
  <img src="docs/assets/fig_teaser.png" alt="FD-ToolBench 概览：两阶段与七个实时决策" width="100%">
</p>

## 简介

**FD-ToolBench** 包含 **1,420 条核心语音场景**（以及 **50 条端到端耦合长会话场景**），覆盖全双工语音工具调用的两个阶段与 7 类实时决策：

- **Stage 1（实时工具调用，代码目录 `track_a/`）**：880 条英文场景，4 个有状态确定性模拟环境（手机、车载、智能家居、客服），共 132 个工具；使用纯标准库确定性评分与 **0.5 s 停顿门控**（停顿结束后不足 0.5 秒就开始的写操作判为失败）。
- **Stage 2（异步结果播报，代码目录 `track_b/`）**：540 条中英双语场景（240 条单流 + 300 条双流），评估工具结果在对话中途返回时的内容筛选、插话/等待时机与中断后接续。
- **Coupled E2E-50（代码目录 `coupled_e2e_50/`）**：50 条单会话串联两阶段的耦合场景，联合评测 Live call、Delivery、Truth（口述事实与实际工具结果一致）与 Joint（三项同时通过）。

| 序号 | 阶段 | 决策维度 | 场景数 | 评测重点 |
|---:|---|---|---:|---|
| 1 | Stage 1 | **What to call?** | 256 | 工具选择、否定约束、多意图并行调用 |
| 2 | Stage 1 | **Whether to act?** | 170 | 先查后写与前置条件判断 |
| 3 | Stage 1 | **When to act?** | 288 | 句中改口/取消，以及 0.5 s / 1.0 s / 2.0 s 停顿陷阱 |
| 4 | Stage 1 | **Whose request?** | 166 | 拒识非定向旁人对话与背景音干扰 |
| 5 | Stage 2 | **What to report?** | 240 | 单流播报：多条件筛选、信源冲突、需求更新、结果缺失或延迟 |
| 6 | Stage 2 | **When to speak?** | 156 | 双流时机：插话报告 (48)、等用户说完 (48)、讲完当前回复再报 (60) |
| 7 | Stage 2 | **How to continue?** | 144 | 双流接续：报告后恢复原话题 (96)、切换计划 (24)、丢弃阻塞分支 (24) |

<p align="center">
  <img src="docs/assets/fig_benchmark.png" alt="FD-ToolBench 场景全景：两阶段、七个实时决策与 21 类细分场景" width="100%">
</p>

## 官方排行榜（Release `v1.0.0`，11 个 Agent）

完整分项指标见 [英文 README](README.md#leaderboard) 或交互式 [项目主页](https://royzywei.github.io/FD-ToolBench/#leaderboard)；11 个模型的脱敏日志与一键核验脚本（`FD-ToolBench_Paper_Logs_Release_20261225.tar.gz`，5.6 MB）随 Release `v1.0.0` 一同提供。

| Agent | 类型 | Stage 1 (880) | Stage 2 (540) | E2E Joint (50) |
|---|---|---:|---:|---:|
| GPT-Live | Delegated | **77.2** | **78.1** | **54.0** |
| Gemini Live | Direct | 66.6 | 65.9 | 42.0 |
| MOSS-Live | Direct | **77.2** | 43.7 | 26.0 |
| Sage+DSH | Delegated | 52.4 | 37.4 | 18.0 |
| Gander+DSH | Delegated | 48.9 | 33.1 | 16.0 |
| Duopra+DSH | Delegated | 68.4 | 33.0 | 14.0 |
| MOSS+DSH | Delegated | 70.0 | 37.0 | 12.0 |
| Seed Realtime | Direct | 42.8 | 30.7 | 12.0 |
| Qwen3.8-Omni-Flash | Direct | 48.5 | 31.1 | 10.0 |
| Venus+DSH | Delegated | 59.8 | 16.1 | 6.0 |
| Duopra | Direct | 64.3 | 17.4 | 4.0 |

> *Direct* 表示语音模型直接输出工具调用；*Delegated* 表示语音前端将任务委派给后端文本 LLM 执行域工具。Stage 2 总分统一按固定 540 题计算（不支持的双流子集计 0）。

## 快速开始

```bash
git clone https://github.com/RoyZYWei/FD-ToolBench.git
cd FD-ToolBench

# 1. 离线冒烟测试（使用内置 12 段样例音频，无需 API Key，Python 3.9+）
python3 fd_toolbench.py demo

# 2. 下载并校验全量音频（1,938 条 WAV，约 962 MB）
python3 fd_toolbench.py download-audio --track all --source github --repo RoyZYWei/FD-ToolBench --tag v1.0.0

# 3. 评测入口（Stage 1 需 Python 3.9+；Stage 2 与 E2E-50 需 Python 3.11+ 与 requirements-track-b.txt）
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --out results/my_agent_report.json
python3 fd_toolbench.py track-b eval --level l1 --provider gptlive --workers 4 --judge-workers 4
python3 fd_toolbench.py e2e50   eval --provider gptlive --workers 2 --judge-workers 4 --out results/gptlive_e2e50_report.json
```

## 数据来源、文档与许可

- **数据来源**：全部语音均为合成语音（Stage 1 与 E2E-50 使用 `qwen-audio-3.1-tts-flash`，Stage 2 使用 `Qwen3-TTS-Flash`），不含真实人类录音或个人隐私；全部背景噪声、音乐与多轨背景人声均为程序化合成，不含第三方版权音频素材。
- **详细文档**：完整英文说明、适配表、版本清单与引用见 [README.md](README.md)；开发细节见 [docs/TRACK_A_GUIDE.md](docs/TRACK_A_GUIDE.md)、[docs/TRACK_B_GUIDE.md](docs/TRACK_B_GUIDE.md)、[docs/TRACK_B_EVALUATION_STANDARDS_zh.md](docs/TRACK_B_EVALUATION_STANDARDS_zh.md) 与 [coupled_e2e_50/README.md](coupled_e2e_50/README.md)。
- **开源许可**：代码与环境为 [Apache 2.0](LICENSE)，数据与合成音频为 [CC BY 4.0](LICENSE)（受上游 TTS 服务条款约束）。
