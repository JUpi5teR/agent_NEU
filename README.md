# Agent B5 项目

基于 Qwen3.5-4B / Qwen3-Embedding-0.6B 的本地 Agent 系统，支持多工具调用、记忆管理、思维链推理。

## 目录结构

```
code/
  b1_*         — Agent B1：运行时核心（Agent Runtime）
  b2_*         — Agent B2：工具执行层（Tool Executor）
  b3_*         — Agent B3：工具注册与Schema管理（Tool Registry）
  b4_*         — Agent B4：LLM路由与推理层（LLM Router）
  b5_*         — Agent B5：记忆管理层（Memory Manager）
  b1_batch_runner.py
  b1_advanced_runner.py
  b1_ablation_runner.py
  b1_b3_ablation.py
  run_full_demo.py
  common/      — 公共工具（IO、路径、日志、Schema）
skills/
  *.py         — 可调用工具集（计算器、文件读写、搜索、Web抓取等）
configs/
  model.yaml       — 模型配置（backend、路由策略、生成参数）
  tools.yaml       — 工具集配置（工具列表、toolset、功能开关、限制）
  memory.yaml      — 记忆层配置（路径、嵌入模型、LLM压缩）
```

---

## 安装依赖

```bash
pip install numpy sentence-transformers PyYAML
```

> `numpy` 和 `sentence-transformers` 在 B5 记忆模块中为可选依赖（有 fallback）；`PyYAML` 为必需依赖。

---

## 运行指令

### 完整演示（单轮对话）

```bash
python code/run_full_demo.py \
  --input ../data/demo_input.json \
  --output ../outputs/demo_run \
  --tools_config ../configs/tools.yaml \
  --model_config ../configs/model.yaml \
  --memory_config ../configs/memory.yaml
```

### B1：单 Agent 运行

```bash
python code/b1_agent_runtime.py \
  --input_path ../data/runtime_input.json \
  --output_dir ../outputs/agent_run \
  --tools_file ../configs/tools.yaml \
  --model_config ../configs/model.yaml
```

**参数说明：**
- `--input_path` — 输入 JSON，格式见 B1 输入格式
- `--output_dir` — 输出目录（保存 tool_messages.json / selected_memory.json 等）
- `--tools_file` — 工具注册表（tools.yaml）
- `--model_config` — 模型配置（model.yaml）

### B1：批量运行

```bash
python code/b1_batch_runner.py \
  --batch_file ../data/batch_tasks.json \
  --output_root ../outputs/batch_runs \
  --tools_file ../configs/tools.yaml \
  --model_config ../configs/model.yaml
```

**参数说明：**
- `--batch_file` — 包含多个 task 的 JSON，每 task 含 `task_id`、`input_path`/`runtime_input`、`output_subdir`
- `--output_root` — 所有任务输出的根目录

### B1：高级评测运行

```bash
python code/b1_advanced_runner.py \
  --benchmark_dir ../data/benchmarks \
  --output_dir ../outputs/advanced_run \
  --tools_file ../configs/tools.yaml \
  --model_config ../configs/model.yaml
```

**参数说明：**
- `--benchmark_dir` — 包含 `tasks/`、`public_derived/`、`fixtures/` 子目录的评测数据根目录

### B1：Ablation 消融实验

```bash
python code/b1_ablation_runner.py \
  --benchmark_dir ../data/benchmarks \
  --output_dir ../outputs/ablation_run \
  --tools_file ../configs/tools.yaml \
  --model_config ../configs/model.yaml \
  --profiles enhanced stateless no_compaction no_checkpoint static_prompt no_replan_degrade
```

**参数说明：**
- `--profiles` — 指定要运行的消融配置组合，默认为全部 6 种

### B2：执行单个工具

```bash
python code/b2_run_skill.py \
  --skill calculator \
  --args '{"expression": "2**10"}' \
  --tools_config ../configs/tools.yaml
```

**支持的 skill 名称：** `calculator`、`file_reader`、`local_file_search`、`table_analyzer`、`format_converter`、`list_directory`、`python_executor`、`web_fetcher`、`read_and_convert`

### B2 & B3：评测工具调用

```bash
python code/b2_b3_evaluate.py \
  --tools_config ../configs/tools.yaml \
  --output_dir ../outputs/eval_run \
  --benchmark_dir ../data/benchmarks
```

### B3 Ablation：缓存消融

```bash
python code/b1_b3_ablation.py \
  --tools_config ../configs/tools.yaml \
  --output_dir ../outputs/cache_ablation
```

### B4：交互式 CLI

```bash
python code/b4/test_script/interactive_b4_cli.py \
  --model_config ../configs/model.yaml \
  --tools_config ../configs/tools.yaml
```

### B4：基于消息文件的推理

```bash
python code/b4_messages_file_test.py \
  --model_config ../configs/model.yaml \
  --messages_file ../data/test_messages.json
```

### B4：Query 对比

```bash
python code/b4_query_compare.py \
  --model_config ../configs/model.yaml \
  --tools_config ../configs/tools.yaml \
  --output_dir ../outputs/query_compare
```

### B5：记忆评测

```bash
python code/b5_test.py \
  --config ../configs/memory.yaml \
  --save_type conversation \
  --save_input_path ../data/memory_inputs/save_input.json \
  --outdir ../outputs/B5_memory
```

### B5：记忆检索

```bash
python code/b5_memory.py \
  --config ../configs/memory.yaml \
  --query "用户之前问过什么问题" \
  --outdir ../outputs/B5_memory
```

---

## 模块详解

### B1 — Agent Runtime（`b1_agent_runtime.py`）

**职责：** Agent 的核心运行时，负责对话循环、工具调用、记忆检索、checkpoint/retry。

**核心机制：**
- 多轮对话管理（`AgentState`），含 phase / turns / route_history
- 记忆检索注入（`selected_memory`），支持 legacy / off / phase_aware 三种注入模式
- Checkpoint 保存与恢复（`ablation.checkpoint`）
- History Compaction：超长上下文时自动压缩（LLM模式或确定性模式）
- Prompt 变体：default / chinese / english / bilingual / batch_json / json_translation
- Replan 机制：工具失败后自动重新规划（`ablation.replan`）
- Degrade 降级：逐步降级功能直至仅返回直接回答

**关键类：** `AgentState`（@dataclass）、`run_agent()`（主入口）

---

### B1 Batch — 批量运行（`b1_batch_runner.py`）

**职责：** 对 `batch_file` 中多个任务并行（串行）执行 `run_agent`，每个任务独立输出到 `output_root/tasks/<task_id>/`。

**任务输入支持两种方式（二选一）：**
- `input_path`：指向外部 JSON 文件的路径（相对于 batch_file 所在目录）
- `runtime_input`：内联 JSON 对象

---

### B1 Advanced — 高级评测（`b1_advanced_runner.py`）

**职责：** 在批量运行基础上加载评测数据集（public_derived / fixtures），按评分方法（`answer_and_evidence` / `answer_and_supporting_fact_match` / `per_turn_answer_and_evidence`）计算得分，输出汇总报告。

---

### B1 Ablation — 消融实验（`b1_ablation_runner.py`）

**职责：** 对比同一评测集在 6 种消融配置下的得分差异，输出 profile 维度的汇总表（pass_rate / mean_score / mean_primary_answer_score 等）。

---

### B2 — Skill Executor（`b2_run_skill.py`）

**职责：** 独立执行单个 skill 函数（不走完整 Agent），加载 `SKILL_MODULES` 中注册的工具模块，注入 `tools.yaml` 中的配置参数（如 `data_root` / `embedding_model_path` 等），返回结构化结果。

---

### B2 & B3 Evaluate — 评测工具层（`b2_b3_evaluate.py`）

**职责：** 验证工具层的正确性，包括：
- 工具调用是否命中缓存（`enable_cache` 对比）
- 检索评测（`local_file_search` 的 MRR / 命中率 / 延迟）
- 全量工具调用回归测试

---

### B1 B3 Ablation — 工具层消融（`b1_b3_ablation.py`）

**职责：** 针对 B3 工具层的缓存机制做消融测试，对比 `enable_cache=True/False` 下的缓存命中率和延迟。

---

### B3 — Tool Registry & Schema（`b3/`）

**职责：** 管理工具的注册、Schema 生成、参数校验、工具缓存（LRU+TTL）、上下文管理。

**子模块：**

| 文件 | 职责 |
|---|---|
| `context.py` | 工具执行上下文（`ToolExecutionContext`），含 LRU+TTL 缓存 |
| `schema.py` | 从 docstring 自动生成 JSON Schema（`build_auto_tool_schema`）或手动 Schema（`build_manual_tool_schema`） |
| `validation.py` | 参数校验（`validate_arguments`），支持类型检查、required 检查、范围检查 |

---

### B4 — LLM Router（`b4/`）

**职责：** 接收用户消息和工具 Schema，通过路由决策选择执行路径（直接回答 / 深度思考 / 工具调用 / 计划执行），调用本地 Qwen 模型，解析输出，持久化运行记录。

**子模块：**

| 文件 | 职责 |
|---|---|
| `service.py` | `B4LLMService` — 顶层编排：加载配置 → 路由 → 模型调用 → 解析 → 记录 |
| `router.py` | `Router` — 规则驱动 + LLM 辅助的路由决策（4 种 route：direct_answer / deep_think / tool_call / plan_execute） |
| `qwen_client.py` | `qwen_generate_completion()` / `qwen_generate_json()` — 调用本地 Qwen 模型（transformers backend） |
| `qwen_meta.py` | `QwenB4MetaEngine` — Qwen 驱动的元决策（goal 分析、复杂度判断、路由选择） |
| `model_adapters.py` | `MockAdapter`（测试用）和真实模型的适配器封装 |
| `complexity.py` | `ComplexityJudge` — 复杂度判断（simple / multi_step / complex） |
| `goal_analyzer.py` | `GoalAnalyzer` — 意图分析（execute/analyze/compare/search/calculate/explain/direct） |
| `prompt_builder.py` | `_build_prompt_messages()` — 构建带格式约束的 prompt（强制输出 JSON Schema A/B） |
| `output_parser.py` | `_parse_model_output()` — 解析模型原始输出，处理解析失败 |
| `plan_executor.py` | `PlanExecutor` — 创建和本地 replan 多步骤计划 |
| `reflector.py` | `Reflector` — 诊断可见失败（工具错误 / plan 失败），给出诊断和重试建议 |
| `recorder.py` | `RunRecorder` — 持久化 raw_model_output / ai_message / llm_run_log |
| `deep_think_tot.py` | `DeepThinkToT` — Tree-of-Thought 深度思考推理（自助探索 + 反思验证） |
| `errors.py` | 各类 B4 错误定义 |

**路由策略：**
- **direct_answer**：简单问答，直接回复
- **deep_think**：需要推理分析，启用 ToT（Tree-of-Thought）
- **tool_call**：需要操作工具，执行 `execute_tool_calls()`
- **plan_execute**：多步骤任务，先生成计划再执行

---

### B5 — Memory Manager（`b5_memory.py`）

**职责：** 4 层记忆存储 + 6 级渐进压缩策略，支持 Record（记忆写入）和 Retrieve（记忆检索）两种操作模式。

**4 层存储：**
1. **WorkingStorage** — 压缩后的上下文，供 LLM 推理使用
2. **OriginalStorage** — 追加式完整历史消息
3. **OffloadStorage** — 大文件内容的 UUID 引用外链
4. **CompressionLog** — 所有压缩操作的追踪记录

**6 级压缩策略（按优先级链式执行）：**
1. 压缩历史工具调用
2. 大消息外链（保护最近 N 条）
3. 大消息外链（不保护，仅保留最新 assistant）
4. 摘要历史对话轮次
5. 摘要当轮大消息
6. 压缩当轮消息（最后手段）

**检索后端（可选）：**
- `keyword` — TF-IDF 关键词检索
- `semantic` / `hybrid` — SentenceTransformer 向量检索（需 `numpy` + `sentence-transformers`）

---

### Common — 公共工具（`common/`）

| 文件 | 职责 |
|---|---|
| `io_utils.py` | JSON/YAML/TEXT 文件的原子读写（`read_json` / `write_json` / `read_yaml` 等） |
| `path_utils.py` | 路径解析（`resolve_cli_path` / `resolve_from_file` / `bootstrap_project_root`） |
| `logging_utils.py` | ISO 时间戳、日志延迟测量、`append_run_log` |
| `schemas.py` | 消息 Schema 工具（`make_ai_message` / `make_tool_message` / `normalize_tool_call` / `validate_ai_message`） |

---

### Skills — 工具集（`skills/`）

| Skill | 文件 | 功能 |
|---|---|---|
| `calculator` | `calculator.py` | 安全 AST 解析的算术表达式求值（+-\*/%\*\*，支持一元负号） |
| `file_reader` | `file_reader.py` | 读取 .txt/.md/.json/.csv/.tsv 文件，支持字符数/行数截断 |
| `format_converter` | `format_converter.py` | 文本转 Markdown 或 JSON（写文件） |
| `local_file_search` | `local_file_search.py` | 本地文件关键词/语义/混合搜索（依赖 SentenceTransformer） |
| `table_analyzer` | `table_analyzer.py` | CSV/TSV 表格分析（行数/列名/预览/数值统计） |
| `list_directory` | `list_directory.py` | 目录列表（递归/深度限制/条目数限制） |
| `python_executor` | `python_executor.py` | 沙箱子进程执行受限 Python 代码（仅允许 math/statistics import，限制资源） |
| `web_fetcher` | `web_fetcher.py` | HTTP(S) Web 获取（域名白名单/DNS rebinding 检测/重定向限制） |
| `read_and_convert` | `read_and_convert.py` | 先读文件再转格式（组合 file_reader + format_converter） |

**所有 Skill 的错误类型统一为 `SkillError`（定义在 `skills/errors.py`），含分类标签（`validation` / `limit` / `security` / `not_found` 等）。**

---

## 配置文件格式

### `configs/model.yaml`

```yaml
runtime:
  default_mode: prompt_json        # 工具调用格式：prompt_json / functions
model:
  backend: transformers           # 本地 transformers
  model_name_or_path: /path/to/Qwen3.5-4B
  tokenizer_name_or_path: /path/to/Qwen3.5-4B
  local_files_only: true
  trust_remote_code: true
  torch_dtype: bfloat16
  device_map: auto
model_profiles:
  qwen_general: { ... }
  qwen_small:  { ... }
model_routing:
  default: qwen_general
  intent:
    direct: qwen_small
    search: qwen_tool
    calculate: qwen_tool
generation:
  max_new_tokens: 1024
  temperature: 0
tool_calling:
  mode: prompt_json
```

### `configs/tools.yaml`

```yaml
default_toolset: basic_tools
schema_mode: manual               # manual / auto
settings:
  data_root: ../data
  features:
    semantic_search: true
    cache: false
    retry: false
    python_executor: true
    web_fetcher: true
  semantic_search:
    model_path: ../../Qwen3-Embedding-0.6B
  python_executor:
    max_output_chars: 16000
    memory_limit_mb: 256
  web_fetcher:
    allowed_domains: [...]
    allow_http: false
tools:
  calculator: { enabled: true, ... }
  file_reader: { enabled: true, ... }
toolsets:
  basic_tools: [calculator, file_reader, ...]
```

### `configs/memory.yaml`

```yaml
memory:
  root_dir: ../memory
  global_memory_dir: global
  conversation_memory_dir: conversations
  index_path: memory_index.json
  max_memory_chars: 2000
  graph_path: ../memory/memory_graph.json
  embedding_model_path: /path/to/Qwen3-Embedding-0.6B
  llm_model_path: /path/to/Qwen3.5-4B
  llm_tokenizer_path: /path/to/Qwen3.5-4B
```

---

## B1 输入格式（runtime_input.json）

```json
{
  "user_input": "用户的问题",
  "system_prompt_variant": "default",
  "execution_mode": "tool_call",
  "toolset": "basic_tools",
  "max_turns": 10
}
```

或使用多轮对话格式：

```json
{
  "conversation_turns": [
    { "turn_id": 1, "content": "第一轮用户消息" },
    { "turn_id": 2, "content": "第二轮用户消息" }
  ],
  "execution_mode": "tool_call",
  "toolset": "basic_tools"
}
```
