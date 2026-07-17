# 本地 Tool-Calling Agent（B1-B5）

第 10 组 B 方向课程项目。系统使用本地 Qwen 模型完成任务理解、工具选择、工具执行、结果整合和记忆管理；模型、数据集和运行结果不随源码仓库分发。

## 1. 项目概述

### 1.1 项目目标

项目目标是实现一个离线可运行、接口可解释、模块可独立演示的 Tool-Calling Agent。系统不把一次模型生成视为完整任务，而是由 B1 维护运行状态，循环调用 B4 决策、B3 校验和分发工具、B2 执行 Skill，并由 B5 提供记忆上下文和结果归档。

### 1.2 当前完成情况

| 类型 | 完成情况 |
|---|---|
| 基础要求 | B1-B5 已接入统一消息循环；正式 CLI 和固定 full demo 均保存了真实模型运行证据 |
| B1 进阶 | 多轮用户输入、多次 tool calls、checkpoint/resume、批量任务、历史压缩、system prompt 切换/追加 |
| B2/B3 进阶 | keyword/semantic/hybrid 检索、扩展文件工具、安全执行、自动 Schema、参数校验、多调用、LRU+TTL 缓存、有限重试和指标 |
| B4/B5 进阶 | 模型路由、规划与反思、工具错误后的重规划；记忆检索、摘要、会话/全局记忆和 Episode 归档 |
| 主要任务 | 本地文件问答、算术、表格分析、格式转换、多跳检索、多轮对话、批量任务和中英翻译 |
| 当前限制 | 开放任务的规划、证据覆盖和格式遵循仍受 4B 模型能力影响；外网工具不作为离线验收项 |

## 2. 整体流程与模块结构

### 2.1 模块边界

| 模块 | 核心入口 | 主要职责 | 输入 | 输出 |
|---|---|---|---|---|
| B1 Agent Runtime | `code/b1_agent_runtime.py::run_agent()` | AgentState、消息循环、多轮、checkpoint、replan/degrade 和全局编排 | 运行输入、B3/B4/B5 接口 | 最终答案、AgentState、trace、checkpoint |
| B2 Skills | `code/b2_run_skill.py::run_skill()`、`skills/*.py` | 执行确定性工具、文件处理、检索和受控高风险工具 | 工具名、结构化参数、注入配置 | `SkillResult` |
| B3 Tool Layer | `get_tools_schema()`、`execute_tool_calls()` | Schema、参数校验、ToolMessage、多调用、缓存、重试和指标 | `tools.yaml`、tool calls | OpenAI function schema、`ToolMessage` |
| B4 Local LLM | `code/b4_local_agent_llm.py`、`B4LLMService` | 本地模型路由、任务分析、工具选择、规划、反思和重规划 | messages、tools schema、模型配置 | 标准 `AIMessage` |
| B5 Memory | `load_memory()`、`save_memory()`、`EpisodeStore` | 选择、检索、压缩、保存会话/全局记忆和任务 Episode | conversation id、query、运行产物 | memory context、记忆文档和 Episode |

### 2.2 总体架构

```mermaid
flowchart LR
    U[用户或批量任务] --> CLI[交互 CLI / Benchmark Runner]
    CLI --> B1[B1 Agent Runtime\nAgentState + 消息循环]

    B1 -->|检索上下文| B5[B5 Memory\n会话 / 全局 / Episode]
    B5 -->|selected memory| B1

    B1 -->|messages + tools schema| B4[B4 Local LLM\n路由 / 规划 / 反思]
    B4 -->|AIMessage: tool_calls| B3[B3 Tool Layer\nSchema / 校验 / 缓存 / 重试]
    B3 -->|结构化参数| B2[B2 Skills\n计算 / 文件 / 检索 / 转换]
    B2 -->|SkillResult| B3
    B3 -->|ToolMessage| B1
    B1 -->|继续推理| B4

    B4 -->|AIMessage: final answer| B1
    B1 -->|保存结果与任务轨迹| B5
    B1 --> O[final_answer / trace / metrics / logs]

    C[model.yaml / tools.yaml / memory.yaml] -.配置.-> B1
    M[Qwen3.5-4B\nQwen3-Embedding-0.6B] -.本地模型.-> B4
    M -.向量模型.-> B2
    M -.向量模型.-> B5
```

### 2.3 一次完整任务的流程

1. CLI 将用户文本转为 B1 integrated-mode 输入，并建立独立的会话和任务输出目录。
2. B1 初始化 AgentState，调用 B5 加载可用记忆，再调用 B3 生成当前 toolset 的 Schema。
3. B4 根据 system prompt、历史消息、记忆和 Schema 生成直接答案或 `tool_calls`。
4. B3 校验工具名和参数；B2 执行对应 Skill；B3 为每次调用返回绑定当前 `tool_call_id` 的 `ToolMessage`。
5. B1 把工具结果送回 B4。若出现可恢复错误，则按照配置重新规划；否则进入最终回答阶段。
6. B1 保存答案、状态迁移、工具指标和模型调用记录；B5 按配置保存会话记忆和 Episode。

## 3. 模型、数据集与外部资源

### 3.1 模型

| 模型 | 来源 | 放置路径 | 用途 |
|---|---|---|---|
| Qwen3.5-4B | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `models/Qwen3.5-4B/` | B4 推理、工具选择和最终回答；B5 可选 LLM 压缩 |
| Qwen3-Embedding-0.6B | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `models/Qwen3-Embedding-0.6B/` | B2 semantic/hybrid 检索和 B5 向量记忆 |
| Qwen2.5-1.5B-Instruct | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `models/Qwen2.5-1.5B-Instruct/` | 配置中保留的可选小模型 profile |

模型目录已被 `.gitignore` 排除。可在联网机器下载后复制，运行机器不需要联网：

```bash
hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
hf download Qwen/Qwen3-Embedding-0.6B --local-dir models/Qwen3-Embedding-0.6B
# qwen_small profile 未启用时可不下载 Qwen2.5-1.5B-Instruct
```

### 3.2 数据集与结果包

| 资源 | 内容与用途 | 来源 | 放置位置 |
|---|---|---|---|
| B1 advanced benchmark | 127 例：108 个公开派生用例和 19 个控制 fixture | [数据包（提取码 kxm9）](https://pan.baidu.com/s/1NKq4Mu7hc-VoTVuJUk8-aA?pwd=kxm9) | 解压为 `data/b1_advanced/` |
| LoCoMo 派生集 | 24 例，多轮、长历史和摘要 | [snap-research/locomo](https://github.com/snap-research/locomo) | 位于 benchmark 数据包 |
| HotpotQA 派生集 | 24 例，多跳检索和证据综合 | [HotpotQA](https://hotpotqa.github.io/) | 位于 benchmark 数据包 |
| MGSM 派生集 | 30 例，中英文计算、批量和 prompt 切换 | [google-research MGSM](https://github.com/google-research/url-nlp/tree/main/mgsm) | 位于 benchmark 数据包 |
| Tatoeba 派生集 | 30 例，中英翻译、批量 JSON 和 prompt 追加 | [Tatoeba Downloads](https://tatoeba.org/en/downloads) | 位于 benchmark 数据包 |
| B3 消息样例 | 正常、多调用、缺参、未知工具和缓存输入 | 项目自带 | `data/messages/` |
| 服务器运行结果 | B1/B3 个人验收、full demo、CLI 和 benchmark 结果 | [结果包（提取码 shk4）](https://pan.baidu.com/s/1jJHy80y4W-py1OvULVaYSw?pwd=shk4) | 建议单独解压，不覆盖源码 |

公开派生集按原样本组划分为 64 条 development 和 44 条冻结 acceptance；19 条故障注入 fixture 仅在 development 使用。Gold 和评分规则不进入模型输入。

## 4. 环境安装

### 4.1 已验证环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Linux |
| Python | 3.10.20 |
| GPU | NVIDIA H200 NVL，最终验收可用显存约 23 GB |
| CUDA/PyTorch | PyTorch 2.7.1 + CUDA 11.8 wheel |
| 运行方式 | 本地模型、离线推理 |

真实模型验收需要可容纳 Qwen3.5-4B 的 CUDA GPU。`mock` 仅用于接口回归或故障注入，不能替代真实模型结果。

### 4.2 安装步骤

```bash
git clone https://github.com/JUpi5teR/agent_NEU.git
cd agent_NEU

python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 模型准备完成后启用离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

所有正式命令均从仓库根目录执行。使用其他模型位置时，同时修改 `configs/model.yaml`、`configs/tools.yaml` 和 `configs/memory.yaml`。

## 5. 输入与配置

### 5.1 主要配置

| 文件 | 作用 | 重点字段 |
|---|---|---|
| `configs/model.yaml` | B4 模型、路由和生成参数 | `model_name_or_path`、`model_profiles`、`model_routing`、`generation` |
| `configs/tools.yaml` | B2/B3 工具注册、Schema、toolset 和开关 | `schema_mode`、`settings.features`、`toolsets`、`tools` |
| `configs/memory.yaml` | B5 存储目录、向量模型和压缩模型 | `root_dir`、`embedding_model_path`、`llm_model_path` |
| `prompts/local_tool_agent.txt` | 完整系统默认 system prompt | 工具选择、证据使用和回答格式 |

高风险工具不在默认 `basic_tools` 中。`python_executor` 位于 `sandbox_tools`，`web_fetcher` 位于 `network_tools`，应显式选择对应 toolset。

### 5.2 输入方式

| 输入 | 用途 |
|---|---|
| CLI 中直接输入自然语言 | 正式 B1-B5 交互演示 |
| `--once "..."` | 单任务非交互演示 |
| `:run <runtime.json>` | 在 CLI 中运行已有 B1 输入 |
| `data/messages/*.json` | B3 Schema、校验、多 tool calls 和缓存演示 |
| `data/b1_advanced/` | B1 批量 benchmark 和消融实验 |

B1 integrated-mode 输入至少需要 `conversation_id`、`system_prompt_path`、`toolset`、`max_turns`、`save_memory`，以及 `user_input` 或 `conversation_turns`。正式 CLI 会自动构造这些字段。

## 6. 完整流程 Demo

### 6.1 交互式运行

模型和配置准备完成后，正式命令为：

```bash
python code/interactive_agent_cli.py
```

输入自然语言即可连续执行任务。CLI 支持：

```text
:history                  查看本会话任务列表
:show <n> answer          查看第 n 个任务完整答案
:show <n> state           查看 AgentState 和状态迁移
:show <n> tools           查看 tool calls 与 ToolMessage
:show <n> memory          查看记忆选择、注入和保存
:show <n> metrics         查看工具执行指标
:run <runtime.json>       运行已有 B1 输入
:quit                     保存会话并退出
```

### 6.2 固定单任务 Demo

该输入在最终服务器上以真实 Qwen3.5-4B 验证过：

```bash
python code/interactive_agent_cli.py \
  --once "请调用 calculator 工具计算 (15*15)+7，并用一句中文给出结果。" \
  --save_memory none \
  --no_color \
  --outdir outputs/demo_calculator
```

关键参数：

| 参数 | 说明 |
|---|---|
| `--toolset` | 默认 `basic_tools`；决定 B3 暴露的工具集合 |
| `--memory_injection_mode` | `phase_aware`、`legacy` 或 `off` |
| `--save_memory` | `conversation`、`global` 或 `none` |
| `--max_turns` | 单个用户任务允许的最大 B1 循环次数 |
| `--llm_mode` | 正式运行使用 `prompt_json`；`mock` 不作为效果证据 |
| `--outdir` | 会话输出根目录 |

### 6.3 Benchmark 示例

下载并解压数据包后，可运行 development 子集中的固定案例：

```bash
python code/b1_advanced_runner.py \
  --benchmark_root data/b1_advanced \
  --outdir outputs/benchmark_smoke \
  --tools_config configs/tools.yaml \
  --memory_config configs/memory.yaml \
  --model_config configs/model.yaml \
  --system_prompt prompts/local_tool_agent.txt \
  --llm_mode prompt_json \
  --split development \
  --limit 10 \
  --compaction_mode deterministic \
  --ablation_profile enhanced
```

### 6.4 成功判据

不能只根据进程退出码判断成功。至少检查：

- 终端任务状态为 `success`，AgentState 为 `DONE`；
- `final_answer.md` 内容与用户问题一致；
- 需要工具的任务在 `tool_messages.json` 中存在成功 ToolMessage；
- `trace.json` 中 B3、B4、B5 调用没有未处理错误；
- `cli_task_summary.json` 中 `tool_errors=0`，并生成完整任务输出目录。

## 7. 输出与已保存结果

### 7.1 主要输出文件

| 文件 | 说明 |
|---|---|
| `final_answer.md` | 当前任务最终回答 |
| `agent_state_final.json` | B1 最终状态和统计摘要 |
| `messages.json` / `messages_full.jsonl` | 模型消息与完整审计消息 |
| `tool_messages.json` | B3 返回的 ToolMessage |
| `selected_memory.json` | B5 选择的记忆和检索信息 |
| `trace.json` | 状态迁移、模块调用、工具批次、错误和恢复记录 |
| `schema_diff_report.json` | manual/auto Schema 对照 |
| `cli_task_summary.json` | CLI 对单任务结果的结构化摘要 |
| `session_summary.json` / `transcript.md` | 一次交互会话的汇总和可读记录 |

### 7.2 真实 CLI 结果摘录

最终服务器使用 Qwen3.5-4B 执行 calculator Demo，保存结果如下：

```text
status: success
final_answer: 1. 计算结果为 232。
agent_state_phase: DONE
llm_call_count: 2
tool_rounds_used: 1
tool_call: calculator({"expression": "(15*15)+7"})
tool_status: success
tool_errors: 0
B3: success (2 calls)
B4: success (2 calls)
B5: success (2 calls)
```

固定文件问答 full demo 也通过独立 expectations：

```text
Pipeline status: success
Answer acceptance: PASS
Message flow: system -> user -> assistant -> tool -> assistant
Tool rounds: 1
LLM calls: 2
Memory injection: phase_aware
AgentState phase: DONE
Loaded memory documents: 3
Required fact groups matched: 3/3
Forbidden stale facts matched: 0
```

### 7.3 Benchmark 效果

系统对 LoCoMo、HotpotQA、MGSM、Tatoeba 派生的 108 个公开案例执行了完整流程。评分适配器只读取现有 trace 和 ToolMessage，不修改答案或 gold。

| 子集 | 用例 | 运行成功 | 核心答案正确 | 最小证据充分 | 主任务通过 | 严格指标通过 |
|---|---:|---:|---:|---:|---:|---:|
| development | 64 | 61 | 36 | 33 | 25 | 26 |
| acceptance | 44 | 43 | 27 | 24 | 17 | 20 |
| 合计 | 108 | 104 | 63 | 57 | 42 | 46 |

104/108 的运行成功说明工程流程整体可执行；63/108 的核心答案正确和 42/108 的主任务通过则表明，开放任务上的规划、工具遵循、证据覆盖和格式控制仍需继续改进。这里不把“运行成功”等同于“答案通过”。

## 8. 协作实现

- 五个模块通过 `AIMessage`、`ToolMessage`、`SkillResult` 和 YAML 配置约定边界，公开返回结构保持向后兼容。
- 各模块先使用固定正常/异常输入独立演示，再由 B1 统一集成；mock 只用于接口回归和可恢复故障注入。
- 共享配置、入口和数据合同按调用关系逐项合并；协作者模块保留其核心实现，不在其他模块联调时随意改写。
- 服务器验收统一使用 Python 3.10 环境，保存命令、日志、输出文件和 SHA256；模型、数据和源码分开归档。
- `tests/` 覆盖 B1 状态与进阶流程、B2 合同与安全边界、B3 Schema/缓存/重试，以及正式 CLI 和 full demo 判定。

## 9. 已知问题与改进方向

| 问题 | 当前原因 | 改进方向 |
|---|---|---|
| 部分任务答案正确但证据不完整 | 4B 模型会省略中间证据或直接作答 | 强化证据规划、回答约束和任务级反思 |
| 预期工具不一定被调用 | B4 可能判断模型可直接回答 | 增加任务策略约束，并区分“答案正确”和“过程符合”指标 |
| semantic/hybrid 和 B5 向量能力依赖本地模型 | 仓库不分发模型权重 | 启动时检查路径并保留明确的降级原因 |
| Web 成功访问未纳入验收 | 最终服务器离线，且工具有严格域名和网络边界 | 在可控网络环境单独验证，不放宽 SSRF 防护 |
| 当前公开配置改为相对模型路径后未重新跑服务器 | 服务器已释放；最终证据来自同一源码的服务器绝对路径配置 | 在新环境按本 README 路径复验 CLI 和固定 smoke |

## 10. 仓库范围

本仓库只保存源码、配置、小型消息样例和测试，不保存模型、完整 benchmark、memory、缓存或运行输出。外部资源请使用第 3 节链接下载；不要将其提交到 Git。
