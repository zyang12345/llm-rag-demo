# llm-rag-demo：最小可用的 RAG + LangGraph 问答工作流

在**公开语料** FastAPI 官方中文教程（`docs/zh/docs/tutorial`，51 篇，排成 130 页 PDF）上做带来源引用的问答，
自带 20 题测试集和 chunk × top-k 的网格评测。全流程离线可跑，接上 API Key 即切换真实大模型，代码不用改。

## 语料（公开、可复现）

- 来源：https://github.com/fastapi/fastapi 的 `docs/zh/docs/tutorial`（MIT 协议），原始 Markdown 已随项目放在 `corpus_src/fastapi-zh/tutorial/`。
- `tools/build_corpus_pdf.py` 把 51 篇 Markdown 清洗后（去代码引入标记/图片/HTML，`/// tip` 提示块转成段落）排成 `data/fastapi_zh_tutorial.pdf`（130 页），重建命令：`python tools/build_corpus_pdf.py`。
- 不含任何个人/私有材料，可直接公开分享或推到 GitHub。

## 快速开始

```bash
cd llm-rag-demo
python -m pip install -r requirements.txt

# 1) 单条问答（约 10 秒建库，出答案 + 引用来源）
python run.py ask "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？"

# 2) 网格评测：chunk 300/500/1000 × top-k 3/5，写 eval/results.csv 与 results.md
python run.py eval
```

> 没配 Key 时，生成器是**离线抽取式替身**（从检索片段里挑句子拼答案），用于验证链路和测检索；
> 它不是大模型。配好 Key 后回答由真实 LLM 生成，评测的“答案准确率”会随模型变化。

## 实测结果

同一套检索、同一份 20 题测试集，只换生成器。语料：130 页 PDF（129 有效页）；向量：`bge-small-zh-v1.5`（本地 ONNX）；检索：FAISS 向量 + BM25，RRF 融合（0.6 / 0.4，k=60）。

**接入 DeepSeek（`--mode api`，`deepseek-chat`，2026-12-27）**

| chunk / overlap | top_k | 块数 | hit@k | MRR | 答案准确率 | 引用率 | 平均时延 |
|---|---|---|---|---|---|---|---|
| 300 / 30 | 3 | 509 | 0.950 | 0.654 | 0.850 | 0.950 | 638 ms |
| **300 / 30** | **5** | 509 | **1.000** | 0.660 | **0.900** | **1.000** | 628 ms |
| 500 / 50 | 3 | 323 | 0.900 | 0.685 | 0.800 | 0.950 | 626 ms |
| 500 / 50 | 5 | 323 | 0.900 | 0.685 | 0.800 | 0.900 | 745 ms |
| 1000 / 100 | 3 | 205 | 0.900 | 0.746 | 0.800 | 0.900 | 808 ms |
| 1000 / 100 | 5 | 205 | 0.950 | 0.751 | 0.850 | 0.950 | 761 ms |

**离线抽取式替身（`--mode local`，不配 Key 也能跑，数字是下限）**

| chunk / overlap | top_k | 块数 | hit@k | MRR | 答案准确率* | 引用率 | 平均时延 |
|---|---|---|---|---|---|---|---|
| 300 / 30 | 3 | 509 | 0.900 | 0.642 | 0.550 | 1.000 | 8 ms |
| **300 / 30** | **5** | 509 | **0.950** | 0.654 | 0.550 | 1.000 | 7 ms |
| 500 / 50 | 3 | 323 | 0.850 | 0.675 | 0.650 | 1.000 | 7 ms |
| 500 / 50 | 5 | 323 | 0.900 | 0.685 | 0.600 | 1.000 | 8 ms |
| 1000 / 100 | 3 | 205 | 0.800 | 0.725 | 0.500 | 1.000 | 6 ms |
| 1000 / 100 | 5 | 205 | 0.850 | 0.738 | 0.500 | 1.000 | 7 ms |

\* 答案准确率是离线抽取式替身的下限；换成真实 LLM 后用 `--mode api` 重跑即可得到上表。

**怎么读这两张表（面试可直接讲）：**

- **换生成器，检索指标完全不动**（两张表的 hit@k、MRR 逐格一致）：检索链路和 chunk / top-k 的选择不依赖大模型；差别全在答案准确率（0.55 -> 0.90）。离线替身的瓶颈是“从片段里拼句子”，不是检索本身。
- 语料变了，最优 chunk 也跟着变：幻灯片语料上 chunk 1000 最好，换成**文档/教程类语料后 chunk 300/30 最好**（hit@5 1.000）。文档每一小节是一段自洽的说明，切到 1000 字会把多个小节、代码示例和注意事项拼在一起，向量被稀释、命中率下降（1.000 -> 0.950）；代价是块数变多（509 块），但检索是毫秒级，基本无感。
- chunk 越小 MRR 反而越低（0.751 -> 0.660）：大块一旦命中，排名更靠前；小块更依赖精确匹配。所以 **hit@k 和 MRR 要一起看**。
- top-k 3 -> 5 在 chunk 300 上把 hit 从 0.950 拉到 1.000，补回了最后一道漏检；再加大 k 只会引入噪声。
- 唯一一次触发重试的是 `q3`（“OpenAPI 模式（JSON）默认由哪个路径对外提供？”，金标 `/openapi.json`）：首次 top-5 仍漏（dense 排第 45、BM25 排第 2、RRF 融合后第 8），校验未通过 → 扩到 k=9 重试，把第 8 名的块捞了回来，回答正确。所以表里 hit@5=1.000 是**带重试**的结果（`avg_retries=0.1`）。
- 答案准确率 0.90 是关键词匹配的保守值：判错的 2 题（`q4` 关闭 OpenAPI 模式、`q5` 禁用 Swagger UI）模型其实答对了，只是输出带 Markdown 反引号（`` `openapi_url` 设为 `None` ``），与金标字符串 `openapi_url=None` 差一个反引号。

明细见 `eval/results.md`、`eval/results.csv`、`eval/details_c*_k*.json`。

## 链路

```
PDF 数据（data/*.pdf）
  └─ loaders.py      pypdf 逐页解析 + 清洗；短页（标题页）合并到下一页当“标题前缀”
      └─ chunking.py   LangChain RecursiveCharacterTextSplitter，按 中文标点 逐级回退
          └─ embeddings.py  bge-small-zh（本地）或 OpenAI 兼容 embedding
              └─ store.py     FAISS 向量检索 + BM25，RRF 融合（默认 0.6 向量 / 0.4 关键词）
                  └─ graph.py   LangGraph：retrieve → generate → check ->(不过则扩 top-k 重试，≤2 次)
                      └─ llm.py   ChatOpenAI（有 Key）或 ExtractiveChat（离线替身）
```

## 接真实大模型

支持任何 OpenAI 兼容接口。以 DeepSeek 为例（DeepSeek 没有 embedding 接口，向量继续用本地 bge）。

**方式一（推荐）：项目根目录建 `.env`**，复制 `.env.example` 为 `.env` 后填入：

```dotenv
CHAT_API_KEY=sk-你的key
CHAT_BASE_URL=https://api.deepseek.com/v1
CHAT_MODEL=deepseek-chat
```

`config.py` 启动时自动读取 `.env`；之后直接 `python run.py ask "..."` / `python run.py eval` 就会走真实模型（`auto` 模式检测到 Key 即切换）。`.env` 已写入 `.gitignore`，不会进 Git。

**方式二：临时环境变量（只对当前终端窗口有效）**

```powershell
$env:CHAT_API_KEY="sk-你的key"
$env:CHAT_BASE_URL="https://api.deepseek.com/v1"
$env:CHAT_MODEL="deepseek-chat"
python run.py ask "BackgroundTasks 这个类本身直接来自 Starlette 的哪个模块？" --mode api
python run.py eval --mode api
```

用 OpenAI 时只需 `$env:OPENAI_API_KEY="sk-..."`（`--mode auto` 会自动同时启用 chat 与 embedding）。
其他变量：`EMBED_API_KEY / EMBED_BASE_URL / EMBED_MODEL`（单独指定 embedding 服务）。

## 文件说明

| 文件 | 作用 |
|---|---|
| `run.py` | 命令行入口：`ask` 单问 / `eval` 评测 |
| `src/ragdemo/config.py` | 配置与 API 开关（auto / api / local） |
| `src/ragdemo/loaders.py` | PDF 解析、清洗、标题页前缀合并 |
| `src/ragdemo/chunking.py` | 递归切分 |
| `src/ragdemo/embeddings.py` | bge 本地向量 / OpenAI embedding / hash 兜底 |
| `src/ragdemo/store.py` | FAISS + BM25 + RRF 混合检索 |
| `src/ragdemo/prompts.py` | system prompt 与上下文拼装 |
| `src/ragdemo/llm.py` | ChatOpenAI 与离线抽取式替身（语料级 IDF、CamelCase 子词、实体问句加权） |
| `src/ragdemo/graph.py` | LangGraph 状态图与校验/重试 |
| `src/ragdemo/pipeline.py` | 组装链路 |
| `src/ragdemo/evaluate.py` | hit@k / MRR / 准确率 / 引用率 / 时延 |
| `eval/qa_set.json` | 20 题测试集（问题 + 金标关键词） |
| `corpus_src/fastapi-zh/` | 公开语料原始 Markdown（FastAPI 中文教程，MIT） |
| `tools/build_corpus_pdf.py` | 从 `corpus_src/` 重新生成 `data/fastapi_zh_tutorial.pdf` |
| `docs/一小时带练.md` | 60 分钟逐段讲解与动手清单 |

## 已知局限（面试可以主动说）

1. 离线模式生成的是抽取式替身，不是 LLM（答案准确率 0.55 是下限）；接 DeepSeek 后为 0.90，但检索指标两者相同。
2. 评测集只有 20 题，且由我按语料出题，偏简单；真实场景要扩充并加入“资料里没有答案”的拒答题。
3. `hit@k` 只检查关键词是否出现，不等价于人工判断的“答对”；后续应加人工评分或 LLM-as-a-judge。
4. 语料是文本型 PDF；扫描件需要先 OCR，表格需要单独解析。
5. 只做了单轮问答，多轮指代消解、增量更新索引、rerank 都没做。
