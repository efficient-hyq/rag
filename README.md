# RAG 项目

面向本地技术文档的 Python RAG：把 Word / Confluence 导出文档清洗成 Markdown，离线建库，在线检索并生成带引用的答案。

## 流程

1. 预处理：`doc` / `docx` 转为清洗后的 Markdown 和图片
2. 切分：写入图片说明，导出 `prepared_chunks/chunks.jsonl`
3. 建库：标注、向量、BM25、依赖图，校验通过后发布索引
4. 查询：改写、多路召回、依赖和邻居扩展、精排，再生成答案

## 环境

- Python 3.11 及以上
- Windows
- 文档预处理需要 LibreOffice `soffice`
- 建议使用项目虚拟环境 `.venv`

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

建库和查询需要设置：

```powershell
$env:DASHSCOPE_API_KEY = "你的 LLM Key"
$env:RAG_EMBEDDING_API_KEY = "你的 Embedding Key"
$env:RAG_CHUNK_CONTEXT_MODEL = "qwen3.6-plus"
```

Embedding 的 Key 需要单独设置，不会回退到 `DASHSCOPE_API_KEY`。完整参数见 [docs/configuration.md](docs/configuration.md)。

## 快速开始

在项目根目录执行。默认产物写到 `storage/`。

预处理：

```bash
.venv/Scripts/python.exe -m rag.cli.preprocess_docs --input-dir "storage/wiki-export"
```

写入图片说明并导出 chunk。这一步会先做预处理；已有清洗结果时加上 `--skip-preprocess`：

```bash
.venv/Scripts/python.exe -m rag.cli.prepare_chunks
```

建库只读取 `storage/prepared_chunks/chunks.jsonl`：

```bash
.venv/Scripts/python.exe -m rag.cli.build_index
```

查询：

```bash
.venv/Scripts/python.exe -m rag.cli.answer_query "我要接入谷歌订阅，现在需要如何处理"
```

查询会输出改写结果、答案、引用来源和候选详情。在线只读取 `storage/manifest.json` 指向的已发布索引；建库失败时不会切换这份清单。

## 其他入口

工具调用测试：

```bash
.venv/Scripts/python.exe -m rag.agent.tools "我要接入谷歌订阅，现在需要如何处理"
.venv/Scripts/python.exe -m rag.agent.tools --chat
```

MCP 服务通过 stdio 暴露检索工具，不生成最终答案：

```bash
.venv/Scripts/python.exe -m rag.agent.mcp_server
```

工具包括 `search_knowledge_base`、`read_chunk`、`get_dependencies`、`read_neighbors`、`grep_docs`。

## 目录

```text
rag/cli/          命令入口
rag/preprocess/   文档清洗、图片说明、chunk 导出
rag/indexing/     离线建库
rag/retrieval/    在线检索、重排、答案生成
rag/agent/        检索工具、多轮会话、MCP
rag/config/       配置
rag/shared/       日志与检查点
prompts/          提示词
docs/             设计与参数说明
storage/          运行产物
```

## 关键产物

| 路径 | 说明 |
| --- | --- |
| `storage/cleaned_markdown/` | 清洗后的 Markdown |
| `storage/enriched_markdown/` | 写入图片说明后的 Markdown |
| `storage/prepared_chunks/chunks.jsonl` | 建库输入 |
| `storage/index_workspace/` | 建库工作区与检查点 |
| `storage/manifest.json` | 当前在线索引目录 |
| `storage/<final_index_dir>/` | 已发布的向量、BM25、metadata 和依赖图 |

## 测试

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m rag.cli.eval_retrieval
.venv/Scripts/python.exe -m rag.cli.eval_retrieval --run snippet
.venv/Scripts/python.exe -m rag.cli.eval_retrieval --run retrieve
```

回归题在本地 `eval/questions.jsonl`，不提交到 Git。切分变化后可用 `--rebind` 重新绑定 `node_id`。

## 文档

- [docs/项目流程文档.md](docs/项目流程文档.md)：预处理、建库、查询和排查步骤
- [docs/技术分析文档.md](docs/技术分析文档.md)：模块职责、数据结构和风险
- [docs/configuration.md](docs/configuration.md)：命令行参数、环境变量和默认值
- [docs/隐式业务依赖漏召回解决方案.md](docs/隐式业务依赖漏召回解决方案.md)：依赖召回设计
