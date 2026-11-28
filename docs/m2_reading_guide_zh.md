# M2 阅读与作战手册

> 给负责 M2（文档向量化 + 向量库）的人。
> 目标：**两小时内能独立讲清这套代码、能和四个队友对接、能写出不心虚的报告、能撑住 2.5 分钟汇报和提问。**
>
> 配套文件：
> - `docs/vector_store.md` —— 对外（M3/M5）的技术契约，英文，可直接进附录
> - `writing/m2_report.md`、`slides/m2_slides.md`、`speaking/m2_notes.md` —— 报告/PPT/讲稿草稿

---

## 0. 先记住三句话

1. **M2 交付的不是“能算相似度”，而是“别人能复跑的知识库”。**
2. **一切设计都是为了 A/B 对比公平**：除了切片方式，其他条件必须完全一致。
3. **最危险的错误不会报错**：模型/维度/前缀不一致时，系统照常返回分数，只是全错。

---

## 1. 这套代码怎么读

### 1.1 数据流（先看这张图，再看代码）

```
data/chunks/A.jsonl ─┐
data/chunks/B.jsonl ─┤
                     ▼
        [1] validate_chunks()        字段 / ID / 策略 / 最短长度
                     ▼
        [2] embed_records()          批量 + 重试 + 缓存（A/B 共享）
                     ▼
        [3] StrategyIndex.replace_all()   DELETE + INSERT 单事务
                     ▼
   artifacts/vector_db/kb_A.sqlite3     ← 文本 + 向量 + 来源，一行一块
   artifacts/vector_db/kb_B.sqlite3
   artifacts/vector_db/manifest.json    ← 模型/维度/计数/拒收/源文件 sha1
                     ▲
                     │  [4] search(strategy, query_vector, top_k)
        M3 的 retrieve() ── src/m2_adapter.py ──┘
```

### 1.2 阅读顺序（约 90 分钟）

| 顺序 | 文件 | 读什么 | 为什么先读它 |
| --- | --- | --- | --- |
| 1 | `config.yaml` `embedding` / `vector_store` | 模型、维度、前缀、metric、collection 名 | 所有行为由它决定；改它就要重建 |
| 2 | `tests/test_pipeline.py` | 19 个测试的函数名 | **测试就是需求文档**：幂等、隔离、重启、报错 |
| 3 | `src/vector_store.py` | `StrategyIndex` 的表结构、`replace_all`、`search` | 弄懂“存了什么、怎么查、分数怎么排” |
| 4 | `src/embeddings.py` | `BaseEmbedder` 的 `encode_documents/encode_query`、`EmbeddingCache` | 弄懂“向量怎么来、前缀在哪加、缓存键是什么” |
| 5 | `src/embed_index.py` | `validate_chunks → embed_records → build → verify` | 串起全流程；`verify` 是验收脚本 |
| 6 | `src/m2_adapter.py` | `create_backend`、`embed_query`、`search` | 这是 M3 唯一会碰的入口 |
| 7 | `src/config.py` | `_normalise()`、`fingerprint()` | 解释“为什么团队 config 的键和内部不一样” |
| 8 | `docs/vector_store.md` | 契约与命令 | 你要能背出第 4 节的 6 条规则 |

**不要**从头到尾读代码。按“测试 → 数据结构 → 生产 → 接口”的顺序，每读一个文件先回答：它接收什么、输出什么、失败时怎样。

### 1.3 每个文件一句话

| 文件 | 一句话 | 关键函数 |
| --- | --- | --- |
| `src/config.py` | 把团队 config 的键翻译成内部键，并给向量相关配置算指纹 | `_normalise`, `fingerprint`, `validate` |
| `src/embeddings.py` | 4 种后端 + 前缀 + 归一化 + 重试 + 内容寻址缓存 | `encode_documents`, `encode_query`, `EmbeddingCache` |
| `src/vector_store.py` | 一个策略一个 SQLite 文件；写入幂等；精确检索 | `replace_all`, `search`, `verify` 用的 `iter_records` |
| `src/embed_index.py` | 命令行总控 + 给 M3 的 `Retriever` | `build`, `verify`, `cmd_doctor` |
| `src/m2_adapter.py` | M3 的工厂协议适配器 | `create_backend`, `M2Backend.embed_query/search` |
| `src/make_examples.py` | 产出 A/B 原始命中样例 | `make_examples` |
| `src/make_demo_chunks.py` | 合成数据，没 M1 数据时排练用 | `write_demo` |

### 1.4 必须能自己解释的 8 个概念

| 概念 | 在本项目里的具体含义 | 一句话解释 |
| --- | --- | --- |
| chunk | 一段 800 或 1600 字符的文本 | 检索的最小单位，也是引用定位的单位 |
| embedding | 384 个浮点数 | 文本在向量空间里的坐标 |
| L2 归一化 | 每个向量除以自己的长度 | 让余弦相似度等于点积，分数落在 [-1,1] |
| 前缀 | `query: ` / `passage: ` 之类 | 有些模型要求问题和文档用不同前缀，漏加会**静默**变差 |
| 指纹 | 12 个向量相关字段的 sha256 前 16 位 | 配置变了但没重建，一眼能看出来 |
| 幂等 | 同一条 build 命令跑两次，行数不变 | 靠 `DELETE`+`INSERT` 单事务 + 主键 upsert |
| manifest | 一次构建的“出生证明” | 模型、维度、计数、拒收原因、源文件 sha1 |
| 精确检索 | 暴力算所有向量的相似度 | 几千块时比 ANN 快，且 A/B 公平（无召回差异） |

### 1.5 三个“讲得出就赢”的实现细节

1. **缓存键 = sha1(model_id + 预处理后文本)**
   `artifacts/cache/embeddings.sqlite3`。A/B 对同一段文本只算一次，所以重跑是秒级；
   换模型或改前缀会得到新键，不会拿到旧向量。
2. **批量失败会退化为逐条重试**
   一条坏数据不会毁掉整个 build，失败项单独记入 `failures`，manifest 里可查。
3. **`verify` 的 10 项检查**
   计数、维度、模型、跨策略、文本哈希、与 M1 原文一致、自检索、分数契约、ID 不相交。
   这十项就是分工文档里的验收清单，报告里可以直接引用。

---

## 2. 和其他成员怎么对接

### 2.1 一张表看清边界

| 模块 | 给你什么 | 你给他们什么 | 你们共同确认什么 |
| --- | --- | --- | --- |
| M1 | `data/chunks/{A,B}.jsonl` + `manifest.csv` + 抓取日期 | `validate` 的拒收报告 | 字段、`location` 格式、ID 字符集、语料版本 |
| M3 | 无（他消费你） | 工厂 `src.m2_adapter:create_backend` | 分数方向、前缀谁加、空结果 vs 异常 |
| M4 | 无（间接消费） | 经由 M3 的 `{doc_id, chunk_id, text}` | 引用格式 `[doc_id:chunk_id]` 能否回查 |
| M5 | 题集与 gold evidence | 可批量复跑的固定配置 | 除切片外全部冻结 |

### 2.2 和 M1：先卡字段，再谈质量

**第一次拿到数据只做一件事**：`python -m src.embed_index validate`。

它会告诉你每条被拒的原因（`missing_field`、`text_too_short`、`strategy_mismatch`、
`duplicate_chunk_id_conflicting_text`）。把这些原文贴给 M1，比口头说“格式不对”有效。

必须提前对齐的 4 件事：

1. `chunk_id` 只含 `[A-Za-z0-9_.-]`。M3 和 M4 的校验器都会拒绝中文 ID；
   如果 M1 想用 `A_00001`，很好；想用 `香港-001`，必须让 M3/M4 一起改，别到最后才发现。
2. `location` 用字符区间最省事（`chars 800-1600`），页码也行，但要能回到原文。
3. A/B 的 `chunk_id` 不能重复；`verify` 会检查交集。
4. `manifest.csv` 里写语料版本/抓取日期。Wikivoyage 的票价和开放时间会过期，
   报告里必须能说“答案是某个日期的快照”。你把日期抄进 `manifest.json` 的构建记录。

M1 改完数据后：**不要只重跑 build，要重跑 verify**。文本变了但行数没变是最容易漏的。

### 2.3 和 M3：契约只有两条方法

M3 的 `src/retrieval.py` 不会 import 你的内部函数，它按 `module:factory` 加载：

```bash
python -m src.retrieval \
  --backend src.m2_adapter:create_backend \
  --stream A \
  --query "Where does the Peak Tram start?"
```

你的对象必须正好有：

```python
backend.embed_query(text) -> list[float]
backend.search(vector, top_k=5, stream="A") -> list[dict]
```

四个必须当面说清的点（M3 的文档里已写明，你要确认执行）：

1. **前缀只加一次。** M3 会自己把 `embedding.query_prefix` 加到问题前，
   所以 `m2_adapter.embed_query()` 内部用 `add_prefix=False`。两边都加会变成
   `"query: query: ..."`，不报错，只是全查不准。
2. **分数方向由 `vector_store.store_similarity` 决定。** 现在是 `true`，
   cosine 相似度，越大越近。M3 会按这个方向自己排序；你不要偷偷改成 distance。
3. **空列表 ≠ 出错。** 空索引返回 `[]`（成功但没证据）；索引缺失/损坏抛异常。
   M3 把异常转成 `BackendError`，M4 才不会把“服务挂了”说成“知识库没有”。
4. **top_k 是上限不是承诺。** 阈值和去重后可能少于 k，甚至 0。

联调验收（10 分钟）：

```bash
# 你这边
python -m src.embed_index build && python -m src.embed_index verify

# 他那边（同一个仓库、同一个 config）
python -m src.retrieval --backend src.m2_adapter:create_backend --stream A --query "..." 
python -m src.retrieval --backend src.m2_adapter:create_backend --stream B --query "..."
```

两次都能返回带 `doc_id/chunk_id/text/score` 的结果，且 `strategy_id` 与 `--stream` 一致，
就算接通。**把你的 build 命令和 verify 输出一起发到群里**，不要只说“好了”。

### 2.4 和 M4：你只需要保证 ID 与文本

M4 的输入是 M3 投影后的 `{doc_id, chunk_id, text}`。它对你的要求只有：

* 三个字段非空；
* 同一次输入里 `(doc_id, chunk_id)` 不重复（你的主键天然保证）；
* ID 字符集同上。

M4 的引用格式是 `[doc_id:chunk_id]`，所以 **`chunk_id` 必须全局唯一且稳定**。
重建时不要改 `chunk_id` 生成规则，否则历史答案的引用会对不上。

### 2.5 和 M5：公平比“高分”重要

M5 要比较 A/B 的 Hit@k 和答案正确率。你要提供的是**可比性**：

* 同一个模型、同一维度、同一个 `top_k`、同一个 metric；
* 只有 `data/chunks/A.jsonl` 与 `B.jsonl` 不同；
* manifest 里记录构建时间与源文件 sha1，证明两次实验用的是同一版语料；
* 任何一次改配置后，A/B **同时**重建，不要只重建一个。

如果 M5 问“为什么 B 的分数普遍低”，先看两件事：B 块更长（相似度被稀释）、
B 是否触发截断（`n_tokens` 在 fastembed 下为 null，要说明用哪种方式统计）。

### 2.6 协作机制（按仓库 README 的规则）

* 每个人一条分支：你在 `m2-vector`，**不要直接 push main**。
* 共享文件（`config.yaml`、`README.md`、`main.py`）改动前在群里说一声。
* 你改了 `embedding` 或 `vector_store` 的任何键，等于让所有人的索引失效：
  发一条消息“我改了 X，请重新 build”，并说明为什么。
* 合并前自查：`git diff main --stat` 里不应出现别人的 `src/retrieval.py`、`src/generate.py`。
* 冲突高发区：`config.yaml`（大家都在填自己的块）、`src/README.md`（表格行）。
  解决方式：保留双方的行，不要整段覆盖。

---

## 3. 怎么写“感悟”和报告

### 3.1 报告里 M2 的骨架（约 700–900 词）

已经写在 `writing/m2_report.md`，结构是：

1. **需求约束**：为什么要 A/B 隔离、可重建、可回查（4 条）。
2. **模型与预处理**：选型理由、维度、前缀、归一化；一句“问题向量必须同源”。
3. **存储与隔离**：一策略一文件；字段表；为什么不用向量数据库。
4. **入库流程**：校验 → 缓存 → 重试 → 单事务重建；给出真实计数。
5. **检索接口**：字段、分数方向、空结果与异常。
6. **验证**：10 项检查 + 跨进程重启；贴真实结果。
7. **局限**：截断、跨模型分数不可比、语料时效。

写作时把 `{{...}}` 全部替换成 `manifest.json` 里的真实数字。**没有数字的段落删掉**。

### 3.2 论证一个设计选择的四步法

不要写“我们选择了 SQLite，因为它很好”。用这个模板：

> **主张**：一个策略一个 SQLite 文件，而不是一个集合加元数据过滤。
> **替代方案**：单表单集合，查询时 `WHERE strategy_id = ?`。
> **理由**：过滤条件依赖调用方记得传；一旦漏传，A 的结果会混入 B，而实验结论
> 仍然“看起来正常”。物理分文件让这种错误在结构上不可能发生。
> **代价/边界**：多一个文件要管理；语料规模到百万级时应换 ANN 索引。

这个模板能直接套到：精确检索 vs HNSW、缓存键设计、为什么不用 Chroma、
为什么分数用 cosine、为什么 `max_top_k` 要设上限。

### 3.3 失败与反思怎么写才不空

“我学到了很多”“团队合作很重要”是无效反思。有效的反思长这样：

| 事件 | 具体表现 | 你做了什么 | 如果重来 |
| --- | --- | --- | --- |
| 前缀被加两次 | 联调时分数普遍偏低，程序无报错 | 对比 `encode_query` 调用链，改成 `add_prefix=False` 并由测试锁住 | 接口文档先写“谁负责加前缀”，再写代码 |
| 重建后行数翻倍 | 早期用 `INSERT` 而非 `replace_all`，第二次 build 变 32 行 | 改为单事务 `DELETE`+`INSERT`，加幂等测试 | 一开始就把“跑两遍”写进验收 |
| ID 被下游拒绝 | M3/M4 只接受 `[A-Za-z0-9_.-]` | 在 `validate` 提前警告，推动 M1 统一命名 | 第一次交接就确认跨模块约束 |
| 模型下载失败 | 机房网络慢、PyTorch 太大 | 增加 fastembed（ONNX）后端，CPU 可用 | 选型时先问“队友机器能不能装” |

这些素材来自真实开发过程，写进报告的 Discussion 比任何形容词都有说服力。

### 3.4 个人贡献怎么写

分工文档要求在最后一页写贡献比例并全员签名。写法要**可核对**：

> M2（姓名，20%）：实现文档向量化与双库存储（`src/embeddings.py`、
> `src/vector_store.py`、`src/embed_index.py`、`src/m2_adapter.py`）；
> 完成 19 项离线测试与 A/B 入库验证；撰写 M2 报告段落、2 页 slides 与讲稿；
> 参与 11/20 联调与最终复跑。

避免“参与了全部工作”这类无法验证的表述；比例合计必须是 100%。

---

## 4. 怎么准备汇报

### 4.1 2.5 分钟的结构（讲稿在 `speaking/m2_notes.md`）

| 时间 | 内容 | 目的 |
| --- | --- | --- |
| 0:00–0:15 | 从 M1 接手：同一批文档，两种切法 | 衔接，不重复 M1 |
| 0:15–0:50 | 存了什么：向量 + 出处；A/B 分文件 | 建立“可引用、可对比” |
| 0:50–1:25 | 怎么建、怎么重建：校验、缓存、单事务、manifest | 证明工程性 |
| 1:25–1:55 | 给 M3 的接口：两个方法、分数方向、空 vs 错 | 证明能对接 |
| 1:55–2:20 | 证据：10 项检查 + 重启测试 | 证明不是口头 |
| 2:20–2:30 | 局限 + 交给 M3 | 收束 |

**只讲这三个数字**：切片数（A/B）、维度、verify 通过项数。数字多了记不住。

### 4.2 两页 slides 的写法

* 第 1 页：流程图（4 个框）+ 一条真实数据库记录 + 4 个保证（一行一个）。
* 第 2 页：两行接口代码 + verify 结果表 + 底部的模型/维度/耗时。

规则：
* 一页一个观点，字越少越好；
* **不要放 Hit@k 或正确率**，那是 M5 的数字，放错会被追问；
* 放一条真实 JSON（截图或代码块），比任何架构图都可信；
* 备用：终端里留好 `stats` 输出，被问到就切过去。

### 4.3 演示脚本（30 秒，可选）

```bash
python -m src.embed_index stats
python -m src.embed_index search -S A -q "Where does the Peak Tram start?" -k 3
```

讲解词：“这是刚才那两页背后的真实索引；注意每行都有 doc_id 和字符区间，
评审可以按这个位置回查原文。”

如果现场模型加载慢或断网：**不要现场 build**，提前跑好，只演示 `stats` 和 `search`。
`search` 需要加载模型，仍然可能慢；最稳的是放录屏或静态 JSON。

### 4.4 可能被问的 12 个问题

| 问题 | 回答要点 |
| --- | --- |
| 为什么不用 FAISS/Chroma？ | 语料只有数千块，精确检索亚毫秒且无 ANN 召回差异，A/B 才公平；文件级隔离更强 |
| 为什么选这个模型？ | 中英混排 + CPU 可装；384 维够用；换 bge-m3 只改 config（代价是 PyTorch 和 2GB） |
| 维度为什么是 384？ | 模型输出维度，不是我们调的；加载时强校验，错了直接报错 |
| 怎么保证问题和文档用同一模型？ | M3 通过工厂拿同一个 embedder；索引里存 `model_id`，不一致直接拒绝 |
| 怎么知道索引过期了？ | 配置指纹 + manifest；`verify` 检查 dim/model 与当前配置 |
| 重建会不会重复？ | 单事务 DELETE+INSERT，主键 upsert；有幂等测试 |
| A/B 真的只差切片吗？ | 同模型、同维度、同 metric、同 top_k；manifest 记录源文件 sha1 |
| B 为什么不一定更好？ | 块更长，主题被稀释，且可能触发截断；这正是要实验回答的问题 |
| 中文问题能查英文文档吗？ | 多语模型可以；demo 里中文问 Peak Tram 能命中，正式数据要复测 |
| 分数 0.43 算高吗？ | 只在同一集合内可比较；不能跨模型/跨集合解读绝对值 |
| 为什么 `n_tokens` 是空的？ | fastembed 不暴露 tokenizer；用 sentence_transformers 或按模型上下文估算，报告要写明 |
| 数据会不会过期？ | 会。语料固定快照日期，答案反映该日期；报告 Limitations 明确写 |

---

## 5. 从零到能讲：一条 2 小时路径

| 时间 | 做什么 | 产出 |
| --- | --- | --- |
| 0:00–0:15 | 读 `config.yaml` + 本文 §1.1/§1.4 | 能画出数据流 |
| 0:15–0:35 | 跑 `doctor`、`build --demo --backend hash`、`verify --demo` | 看到 19 个测试与 verify 输出 |
| 0:35–0:55 | 读 `vector_store.py` 的 `replace_all` 和 `search` | 能解释幂等与排序 |
| 0:55–1:15 | 读 `embeddings.py` 的 `encode_query` + 缓存 | 能解释前缀与缓存键 |
| 1:15–1:30 | 跑一次真实模型 build（M1 数据或 demo） | 记住耗时与维度 |
| 1:30–1:45 | 按 §2.3 和 M3 联调一次 | 一条真实检索结果 |
| 1:45–2:00 | 用 `writing/` 草稿填数字，计时讲一遍 | 2.5 分钟版本 |

---

## 6. 提交前检查清单

**代码与数据**

- [ ] `python -m src.embed_index build` 无报错，`--strict` 无排除项
- [ ] `python -m src.embed_index verify` 全 PASS，输出存档
- [ ] `python tests/test_pipeline.py` 19/19
- [ ] `manifest.json` 里有真实计数、模型、维度、源文件 sha1、语料日期
- [ ] 没有提交 `artifacts/vector_db/*.sqlite3`、模型文件、密钥
- [ ] `config.yaml` 的 `embedding`/`vector_store` 已定稿，`generation` 的 TODO 由 M4 填

**接口**

- [ ] M3 能用 `src.m2_adapter:create_backend` 在 A/B 各跑通一条
- [ ] M4 收到 `{doc_id, chunk_id, text}` 后能生成带 `[doc_id:chunk_id]` 的答案
- [ ] M5 能用同一配置批量跑 A/B，并回溯到 `chunk_id`

**材料**

- [ ] 报告段落数字与 manifest 一致
- [ ] slides 没有出现 M5 的指标
- [ ] 讲稿计时 ≤2:40
- [ ] 贡献比例与签名页已交给合并人

---

## 7. 常见坑（按出现频率排序）

1. **改了模型但没重建**：`verify` 会 FAIL；不要用旧库解释新结果。
2. **只重建了 A**：A/B 对比立刻失效；养成 `build`（两个一起）的习惯。
3. **把异常当空结果**：会得出“知识库没有答案”的错误结论；接口层要分开。
4. **在 main 上直接提交**：仓库规则明确禁止；用 `m2-vector` 分支 + PR。
5. **把 demo 数字写进报告**：`data/chunks_demo` 是合成文本，manifest 会标 `demo: true`。
6. **Python 版本不一致**：M3/M4 用了 3.10+ 语法，M2 代码 3.9 也能跑；
   整组统一到 3.10+ 再联调，别在 3.9 上报 `X | None` 的语法错。
7. **Windows 路径/编码**：config 读取已兼容 BOM；命令行用 `python -m` 而不是双击脚本。
