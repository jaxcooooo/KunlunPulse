# KunlunPulse

用 EvalScope 进行单轮大模型压测，支持 OpenAI Chat Completions 和 Anthropic Messages 兼容接口。每个“输入档位 × 并发数”组合先预热，再正式测量，输出 HTML、Excel 和 JSON 实测结果。

## 1. 安装与预览

已包含 [128k 和 200k 两档中文数据集](SOURCE.md)，共 350 条，约 175 MB。普通 Git 克隆或下载 ZIP 即可获得完整文件，无需 Git LFS 或另行生成样本。

推荐使用 **Linux 或 Windows 的 WSL 2（Ubuntu）**，准备 Python 3.11 和 venv。以下命令在 Bash 中执行，当前目录应能看到 [run.py](run.py) 和 [config.yaml](config.yaml)。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --profile standard --dry-run
```

预览末行应为 `组数 6 | 预热 48 | 正式 360 | 总计 408`。预览仅计算请求计划，不检查数据文件、凭据或分词器，也不连接模型。

**Windows / VS Code** 推荐直接在 WSL 中打开项目，并选择刚创建的解释器。若从 Windows Python 启动，脚本默认转交 WSL；先在 PowerShell 中将 `$env:PERF_WSL_PYTHON` 设为 WSL 内 `which python` 返回的绝对路径。此时配置和数据路径使用 WSL 路径。下文仍以 Bash 为例。

## 2. 配置模型

默认读取项目根目录的 `config.yaml`。如需保留一份被 Git 忽略的本机配置，可复制为 `bench.local.yaml`，并在运行时显式指定。

```bash
cp -n config.yaml bench.local.yaml
python run.py --config bench.local.yaml --dry-run
```

```yaml
model:
  name: "your-model-id"
  protocol: openai
  url: "https://example.com/v1/chat/completions"
  api_key: ""  # 将密钥填在引号内

perf:
  buckets: [128k, 200k]
  concurrency: [1, 4]

warmup: 8
```

- 把示例模型名和地址换成服务商提供的实际值。Messages 接口使用 `protocol: anthropic`，地址通常以 `/v1/messages` 结尾。
- 优先读取 `model.api_key`。默认配置文件受 Git 跟踪，建议使用环境变量或将密钥写入单独指定的 `bench.local.yaml`，不要提交密钥。
- 分词器默认按模型名自动选择，首次使用可能需要联网下载。离线时可在 `model` 下添加 `tokenizer`，填写匹配的分词器目录绝对路径。

如果 `api_key` 留空或省略，才需要在当前 Bash 终端设置环境变量：

```bash
read -rsp 'API Key: ' MODEL_API_KEY
export MODEL_API_KEY
echo
```

日常只需调整 `perf.buckets`（输入档位）、`perf.concurrency`（并发数）和顶层 `warmup`（每组额外预热次数）。上面的示例两档各跑 1、4 并发，正式请求 120 次，预热 32 次，合计 **152 次**。档位和并发可填单值或列表。更多选项见[内置默认值](settings.py)。

## 3. 按配置执行

**先核对模型上下文窗口。** `128k` 档输入范围为 112,000–144,000 Token，`200k` 档为 180,000–220,000 Token，还需预留输出空间（默认 4,096 Token）。只测一个档位时，可填写 `buckets: [128k]` 或 `buckets: [200k]`。

在项目根目录运行。省略 `--config` 时只读取 `config.yaml`，即使存在 `bench.local.yaml` 也不会自动切换。启动时会显示选中的文件名。文件缺失或配置有误时直接报错。

```bash
# 仅预览当前配置，不发送请求
python run.py --dry-run

# 正式执行当前配置
python run.py
```

需要使用本机配置时，运行 `python run.py --config bench.local.yaml`。

如需固定本机环境，可在项目根目录的 `.env` 中按 `名称=路径` 每行填写一项，无需引号。仅支持 `PERF_WSL_PYTHON`（WSL Python 路径）和 `PERF_TOKENIZERS`（分词器根目录），已有环境变量优先。

`--profile standard` 会切换到内置两档矩阵。按自己填写的档位和并发执行时，省略该参数。

### 首次试跑（可选）

下面两条命令分别预览和执行同一组任务。第二条会向模型服务发送 2 次预热和 3 次正式请求，可能产生费用。正式报告应记录 3 次请求，预热单列。

```bash
python run.py --bucket 128k --concurrency 1 --warmup 2 --total 3 --dry-run
python run.py --bucket 128k --concurrency 1 --warmup 2 --total 3
```

扩大规模时先预览。下面的例子有 2 个档位、3 个并发级别，共 6 组，计划发送 48 次预热和 320 次正式请求（每档 20 + 60 + 80）。确认后去掉 `--dry-run` 执行。

```bash
python run.py --bucket 128k,200k --concurrency 1,8,16 --warmup 8 --dry-run
```

| 常用选项 | 含义 |
|---|---|
| `--profile custom` | 默认读取配置中的档位和并发。默认并发为 1、4，每组预热 8 次 |
| `--profile standard` | 使用[两档标准矩阵](SOURCE.md)，高并发会按档位上限裁剪 |
| `--bucket` / `--concurrency` | 指定档位和并发上限，多值用英文逗号分隔，不加空格。并发数不等于每秒请求数 |
| `--total` / `--warmup` | 默认按并发自动匹配正式次数。显式指定时覆盖每组正式次数和预热次数。预热设为 0 可关闭 |
| `--warmup-max-tokens` | 预热输出上限，默认 1；设为 0 时沿用正式输出上限 |

## 4. 查看与分享结果

终端会打印本次的 `results/<时间戳>/` 目录。HTML 和 Excel 报告按 `model.name` 命名，例如 `deepseek-flash.html` 和 `deepseek-flash.xlsx`。模型名中的斜杠、冒号等文件名非法字符会替换为下划线。离线重建时使用 `metrics.json` 中记录的模型名。

HTML 可以离线打开。「核心性能指标」和 Excel 首个工作表「核心指标」按执行计划的上下文顺序、组内并发升序展示全部实测组。切换上下文只更新下方七张趋势图。展开「完整性能指标」可查看全部字段。存在失败请求时，失败汇总和已启用的失败明细会自动展开，可按请求 ID 或状态码筛选明细。

- 概览成功率为所有组成功请求数之和除以实际记录的正式请求总数，预热单列。
- 「失败汇总」按阶段和错误类型计数。「失败明细」记录 HTTP 状态码、可用的请求 ID 和服务端错误原文，敏感凭据会脱敏。网络异常没有 HTTP 响应时，状态码留空并显示异常信息。Excel 中超长正文按列续写。
- `metrics.json` 各组的 `errors` 和 `warmup_errors` 分别保存正式和预热错误，字段包括 `http_status` 和 `error`。关闭 `include_warmup` 时，HTML 和 Excel 不展示预热失败。旧报告中未保存的错误信息无法通过重建恢复。
- TTFT 取首个响应块时延，按 P50、P95、P90 展示，单位为秒，保留 4 位小数。
- Rate 按 P5、P50、P95 展示单请求生成速度，单位为 Token/s，保留 2 位小数。只统计输出至少 5 Token 且总时延减去首包时延至少 0.1 秒的成功请求。每条请求的速度为输出 Token 数除以这段时间。TTFT 和 Rate 均在组内独立计算分位数。
- Avg Cache Hit Ratio 沿用 `cache_pct`，按有效样本的命中 Token 总数除以输入 Token 总数计算。无有效样本时沿用可用的 EvalScope 汇总值。缺失显示为「—」，实际零值显示为 0.00%。

`config.json` 保存执行计划，`metrics.json` 保存统计结果。以下命令按原报告开关在指定目录内重新生成文件。如需保留旧版，请先将 `metrics.json` 复制到新目录，并将 `--input` 指向该目录。

```bash
# 把示例目录名换成本次实际目录名，无需再次请求模型
python run.py report --input results/20261214_143000_123456
```

运行 `python smoke.py --report-only` 可在临时目录验证核心指标顺序、精度、缺失值及可选模块，无需模型接口或分词器。

默认 `report.retention: full` 还会保存原始请求和响应。`compact` 保留精简逐条记录，`report_only` 仅保存配置及报告。对外分享前检查报告中的接口地址、本地路径和错误详情。

## 常见问题

- **没有有效样本**：检查分词器及聊天模板，确认分词后的输入落在[档位范围](SOURCE.md)内。可先用 `--bucket 128k --concurrency 1 --total 1 --warmup 0` 排查。
- **任务完成但有失败请求**：查看报告中的成功数和失败明细。“完成”表示执行和记录完整，不能据此判断所有请求都成功。
- **缓存命中率为空**：服务可能未返回可用的缓存用量。空值与实测 0% 含义不同。

分发项目时排除 `.venv/`、`.deps/`、`__pycache__/`、`results/`、`.env` 和 `*.local.yaml`。
