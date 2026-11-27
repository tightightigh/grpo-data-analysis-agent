# 基于 GRPO 的数据分析 Agent 强化学习

面向数据分析与 Text-to-SQL 的实验项目，计划采用 SFT → GRPO / Agentic RL 的训练路线。

目前代码实现了 Qwen 基座模型的 SQL 生成基线、只读 SQLite 执行器与执行结果评测器；强化学习相关依赖已列出，训练流程尚未包含在本仓库中。

## 项目文件

| 文件 | 用途 |
| --- | --- |
| `model_inference.py` | 检查输入、批量生成 SQL、记录基线评测结果和恢复中断运行 |
| `sql_executor.py` | 在只读 SQLite 数据库中执行单条查询，限制时间和结果规模 |
| `sql_evaluator.py` | 比较预测 SQL 与标准 SQL 的执行结果 |
| `tests/test_model_inference.py` | Thinking 输出分离、生成参数和断点恢复的回归测试 |
| `requirement-baseline.txt` | 基线推理所需依赖 |
| `requirement.txt` | 计划用于 SFT / GRPO 训练的依赖 |

## 基线环境

使用 Python 3.11 或以上版本。生成 SQL 需要具备适当 GPU / CUDA 环境的 PyTorch；请先根据运行机器安装相应版本。

```bash
python -m pip install -r requirement-baseline.txt
```

`requirement.txt` 面向 GPU 服务器上的 Linux x86_64、Python 3.12 与 CUDA 13.0 训练环境，具体约束见文件内注释。

## 准备模型和数据

模型、数据集和运行输出保留在本地，由 `.gitignore` 排除。克隆仓库后需要单独准备这些资源。

默认模型为 [Qwen/Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)，默认目录及数据布局如下：

```text
models/
  Qwen3-4B-Thinking-2507/     # 模型权重、tokenizer 和配置
data/bird/
  train/
    train_prompts_final.jsonl
    train_databases/<db_id>/<db_id>.sqlite
  test/
    mini_dev_prompts_final.jsonl
    dev_databases/<db_id>/<db_id>.sqlite
```

每行 JSONL 需要包含整数 `sample_id` 和非空字符串 `db_id`、`prompt`、`gold_sql`。同一数据文件内的 `sample_id` 必须唯一，`db_id` 应与数据库目录名和文件名一致。

也可以通过 `--model-dir` 指定其他本地模型目录。模型和数据的获取与使用请遵循各自的许可条款。

## 运行

检查前 5 条测试输入，不加载模型权重或生成 SQL；此步骤仍需要本地 tokenizer、模型配置和对应数据库：

```bash
python model_inference.py --split test --limit 5 --check-only
```

在 GPU 环境中生成并评测 SQL：

```bash
python model_inference.py --split test --generate
```

默认输出保存在 `outputs/baseline/<模型名>/<split>/`，包括 `run_config.json`、`predictions.jsonl` 和 `summary.json`。可以通过 `--output-dir` 指定目录；在原配置与输入保持一致时，添加 `--resume` 继续中断的生成评测。

```bash
python model_inference.py --split test --generate --resume
python model_inference.py --help
```

## 回归测试

测试不加载模型权重，也不使用 GPU。涉及 Thinking tokenizer 的测试需要默认模型目录内的 tokenizer 文件，缺少时会跳过。

```bash
python -m pip install pytest jinja2 tokenizers "sqlglot>=28,<31"
python -m pytest -q
```
