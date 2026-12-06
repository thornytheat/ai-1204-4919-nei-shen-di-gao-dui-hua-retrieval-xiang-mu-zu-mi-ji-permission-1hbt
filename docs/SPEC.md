# 规格与数据契约（SPEC）· audit_rag_vault

本文档定义 `audit_rag_vault` 七个独立模块之间的数据契约、数学评分公式、状态不变量、误差容限以及异常原因码清单。

---

## 1. 模块依赖有向无环图（DAG）

- **底层基础设施**：`src/audit_rag_vault/core/vault_wal_db.py`（SQLite WAL 连接、UTC ISO-8601 解析、SHA-256 稳定摘要、原子 JSON 落盘、策略加载）
- **Level 0（相互独立）**：
  - `M1 workpaper_chunk_indexer`
  - `M2 followup_intent_tracker`
  - `M3 clearance_acl_gate`
  - `M5 revision_expiry_chain`
- **Level 1**：
  - `M4 dual_evidence_retriever` → 仅通过公开契约/服务门面引用 `M1`, `M3`, `M5`
- **Level 2**：
  - `M6 citation_span_verifier` → 仅通过公开契约/服务门面引用 `M1`, `M4`
- **Level 3**：
  - `M7 audit_rag_journal` → 仅通过公开契约引用 `M2`, `M4`, `M6`

跨模块导入严禁穿透目标子包私有算法实现文件，所有编排由 `cli.py` 与 `api.py` 串联。

---

## 2. 核心数据结构与字段约束

### 2.1 底稿切片与原文偏移（M1）

- 切片与词元统一使用半开字符区间 `[char_start, char_end)`，索引基准为原始未改写字符串 `raw_text`。
- 不变量：对任意 `IndexedChunk` 与 `OffsetToken`，严格满足：
  - `0 <= char_start < char_end <= len(raw_doc)`
  - `raw_doc[chunk.char_start : chunk.char_end] == chunk.raw_text`
  - `raw_doc[tok.char_start : tok.char_end] == tok.raw_surface`
- 字符级 NFKC 映射表 `span_map[i] = (raw_start, raw_end)` 将任意归一位点回溯至原文簇边界（含组合重音 `e + U+0301`、全角金额 `￥１，２８０，５００．００` 与 Emoji `📌`）。

### 2.2 多轮意图状态与束搜索改写（M2）

- 长度归一化目标（Wu Penalty）：
  $$\text{score}(y) = \frac{\sum_{t=1}^{L} \log P(y_t) + \gamma L}{\left(\frac{5 + L}{6}\right)^\alpha}, \quad \alpha \ge 0$$
- 防重复约束：候选扩展阶段同时阻止词项重复、连续复读与 `no_repeat_ngram_size`-gram 重复循环。
- 序列槽位标注（Viterbi BIO）：标签集 `{O, B-SUBJ, I-SUBJ, B-TOPIC, I-TOPIC, B-PERIOD, I-PERIOD}`，对非法转移（`O -> I-*` 或 `B-X -> I-Y (X != Y)`）施加硬掩码 `-1e9`。

### 2.3 项目组密级与半开授权窗（M3）

- 密级偏序：`PUBLIC (0) < INTERNAL (1) < CONFIDENTIAL (2) < CORE_WORKPAPER (3)`。
- 授权窗采用严格半开区间 `[grant_start, grant_end)`（UTC 规范化）：
  - 生效条件：`not revoked and grant_start <= query_ts < grant_end`
  - 相邻窗 `[t0, t1)` 与 `[t1, t2)` 在接缝时刻 `t1` 仅激活后一段，无重算亦无空窗。
- 前置裁剪原则：所有不满足项目范围 `engagement_id`、密级等级或授权时间窗的底稿必须在 BM25 与向量计算之前剔除，不参与 IDF 统计与排序。

### 2.4 底稿修订链、生效窗与缓存指纹（M5）

- 状态枚举：`DRAFT | ACTIVE | SUPERSEDED | REVOKED`。
- 环检测（DFS 三色标记）：对 `revision_id -> supersedes_id` 边集检测自环与多跳环，发现即抛 `REVISION_CYCLE_DETECTED` 并附环路径。
- 生效窗重叠拦截：同一 `workpaper_id` 下任意两条 `ACTIVE` 修订的半开窗 `[s1, e1)` 与 `[s2, e2)` 若满足 `max(s1, s2) < min(e1, e2)` 即抛 `REVISION_WINDOW_OVERLAP`；首尾相接 `e1 == s2` 允许。
- 替代登记目标强校验（写入前、任何 UPDATE 之前）：`supersedes_id` 非空时，被替代修订必须
  1. 存在（否则抛 `SUPERSEDE_TARGET_NOT_FOUND`；自引用 `supersedes_id == revision_id` 留给环检测判 `REVISION_CYCLE_DETECTED`）；
  2. 与登记记录同属一个项目组 `engagement_id`（否则抛 `SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH`，HTTP 403）；
  3. 与登记记录同属一条底稿线 `workpaper_id`（否则抛 `SUPERSEDE_WORKPAPER_MISMATCH`，HTTP 403）。
  违反任一条即整笔登记拒收，不执行自动替代 UPDATE，因此不可能悄悄改写别组现行版本或留下悬空替代链。
- 缓存失效指纹：
  $$\text{composite\_key} = \text{SHA256}(\text{code\_version} \parallel \text{policy\_digest} \parallel \text{lineage\_digest})$$
  下游检索缓存键额外并入 `acl_digest` 与 `config_digest`，任一版本替代/撤销、授权变更或超参修改即自动失效重算。

### 2.5 双路 RRF 秩融合与 IPS 纠偏（M4）

- 词法通道：在通过 M3 与 M5 前置过滤的活跃授权切片子集上计算 Okapi BM25（科目代码匹配加权 `2.4x`）。
- 语义通道：基于 BLAKE2b 确定性特征哈希与审计概念轴投影至 `D=64` 维 L2 单位向量计算余弦相似度。
- 秩融合与逆倾向纠偏：
  $$\text{RRF}(d) = \frac{w_{\text{lex}}}{k_{\text{rrf}} + r_{\text{lex}}(d)} + \frac{w_{\text{sem}}}{k_{\text{rrf}} + r_{\text{sem}}(d)}$$
  $$\text{IPS}(d) = 1 + \beta \cdot \ln\!\left(\min\!\left(3.0,\, r_{\text{exp}}(d)^{\gamma_{\text{ips}}}\right)\right) \cdot \mathbb{I}[\text{lex}(d)>0 \land \text{sem}(d)>0]$$
  由于秩序与正负符号门控对任意正尺度乘子 $c > 0$ 不变，将词法或语义原始分放大 `250x` 后融合排序严格一致。

### 2.6 逐句引用核验、温度校准与 OOD 拒识（M6）

- 温度缩放概率：$\hat{p} = \sigma(z / T)$，其中 $T > 0$ 通过最小化二元负对数似然（NLL）拟合，显著降低期望校准误差（ECE）：
  $$\text{ECE} = \sum_{b=1}^{B} \frac{|I_b|}{N} \left|\text{acc}(I_b) - \text{conf}(I_b)\right|$$
- 自由能 OOD 指标：$E(z_1,\dots,z_k) = -T \log \sum_i \exp(z_i / T)$，当 $E > \tau_{\text{ood}}$ 或 $\hat{p} < p_{\min}$ 或词项覆盖不足时明确拒识。
- 数值核验：开启 `strict_numeric_match` 时，输出句中出现的全部规范化金额与百分比必须在所引原文片段中逐项存在。

### 2.7 合规台账与零泄密断言（M7）

- 零泄密不变量：
  $$(\text{cited\_revisions} \cup \text{returned\_hits}) \cap (\text{blocked\_revisions} \cup \text{pruned\_revisions}) = \emptyset$$
- 违反零泄密断言时拒绝写入台账并抛出 `COMPLIANCE_LEAKAGE_VIOLATION`。
- 导出采用「同目录临时文件 + `fsync` + `os.replace`」原子替换，避免半写入损坏文件。

### 2.8 多段冲突核验口径（M6 裁定策略）

核验入口不再只取 `retrieval.hits[0]` 单段，而是按策略 `verification.multi_segment_review` 分层：

- `auto`（默认）：查询含科目代码且至少有 **2 个不同修订** 的授权活跃命中共享该科目时，进入 `multi_segment_parallel`，按 RRF 秩序对至多 `max_parallel_revisions` 个修订、每个至多 `max_sentences_per_revision` 句执行逐句偏移/数值核验；否则走 `SINGLE_TOP_SEGMENT_FAST_PATH`（与历史行为完全一致，保证快路径答复速度）。
- `always`：总是执行有界多段并列复核；`never`：退回最高分单段旧入口（仅用于对照/压测）。

冲突检测把候选量化断言按 `(subject_code, metric, unit/currency)` 对齐：金额先做 NFKC 归一化并保留原文 `[start, end)` 偏移，指标由所在逗号/句法子句内的关键词裁定（`confirmed_balance / overdue_balance / bad_debt_provision / provision_ratio / ...`），避免把同一文档内的余额与计提比例误判为冲突。同一槽位出现 `>=2` 个不同修订且归一化数值在 `amount_conflict_relative_tolerance` 外不一致，即生成 `SubjectAmountConflict`，每一侧都携带修订/底稿/金额偏移与已核验 `CitationSpan`。

裁定动作由 `verification.on_amount_conflict` 决定：

- `escalate`（默认）：报告 `abstained=true`、码 `ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT`，消息逐条列出冲突金额与全部来源修订，`adjudication.decision=CONFLICT_ESCALATED`，两侧引用均保留入 `cited_revision_ids` 并落台账——冲突金额绝不被悄悄略过，结论转人工裁定。
- `flag_all`：保留 grounded 答复，但 `adjudication.decision=CONFLICT_FLAGGED` 并附带全部冲突侧证。

### 2.9 问询版本钉与提交前围栏（编排 / M3 / M5 / M7）

同一次问询在入口捕获不可变 `VersionPin`：`pin_digest = SHA256(auditor_id, engagement_id, query_ts, lineage_digest, acl_digest, active_revision_ids, active_grant_ids, allowed_revision_ids)`，并持有该时刻全部修订记录与正文快照。检索（`retrieve(..., version_pin=pin)`）、原文核验（`raw_revision_contents` 取钉快照）与台账写入（`report_payload.version_pin`）必须使用同一钉；台账条目顶层 `acl_digest/lineage_digest` 亦来自该钉。

台账落盘前执行 `check_pin_fresh`：重算当前 lineage/ACL 摘要、`query_ts` 下活跃修订集与审计师有效授权集。若摘要变化或钉内活跃修订/授权已失效，`assert_pin_fresh` 抛 `QUERY_VERSION_PIN_DRIFT`（HTTP 409，detail 含 `reasons/invalidated_revision_ids/lost_grant_ids`），**不写入任何台账行**，调用方应基于最新版本重新发起。该围栏消除「检索用 v1、写台账时已撤销为 v2」的 TOCTOU 窗口；调用方也可显式传入预捕获钉以确定性复现并发撤销/收权竞态。

---

## 3. 错误码与拒识码表

| 代码 | 所属模块 | 触发条件 |
|---|---|---|
| `INVALID_TIMESTAMP` | core | 非法 ISO-8601 时间戳格式 |
| `INVALID_GRANT_WINDOW` | M3 | 授权窗 `grant_end <= grant_start` |
| `ENGAGEMENT_SCOPE_MISMATCH` | M3 | 底稿不属于当前审计项目组 |
| `GRANT_WINDOW_EXPIRED` | M3 | 查询时刻位于授权窗右端点或之后 |
| `GRANT_REVOKED` | M3 | 对应授权记录已撤销 |
| `INSUFFICIENT_CLEARANCE_LEVEL` | M3 | 底稿密级高于审计师有效最高密级 |
| `REVISION_CYCLE_DETECTED` | M5 | 修订替代链存在自环或多跳环 |
| `REVISION_WINDOW_OVERLAP` | M5 | 同底稿存在两条生效窗重叠的活跃修订 |
| `SUPERSEDE_TARGET_NOT_FOUND` | M5 | 替代登记的 `supersedes_id` 指向不存在的底稿修订（HTTP 404） |
| `SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH` | M5 | 被替代底稿属于另一项目组，跨组替代登记直接拒收且不改写别组版本（HTTP 403） |
| `SUPERSEDE_WORKPAPER_MISMATCH` | M5 | 被替代底稿与登记记录不在同一 `workpaper_id` 修订线（HTTP 403） |
| `ABSTAIN_UNAUTHORIZED` | M6 | 提问涉及越权密级或过期授权窗底稿 |
| `ABSTAIN_SUPERSEDED_ONLY` | M6 | 提问指向已替代或已作废底稿版本 |
| `ABSTAIN_OOD_LOW_CONFIDENCE` | M6 | 校准后置信度不足或域外问题触发拒识 |
| `ABSTAIN_UNGROUNDED_CLAIM` | M6 | 候选陈述存在数值篡改或原文偏移不匹配 |
| `ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT` | M6 | 同一科目多份有效授权底稿同口径金额冲突，并列呈证并转人工裁定，不输出单一金额结论 |
| `QUERY_VERSION_PIN_DRIFT` | 编排/M7 | 台账写入前版本钉校验发现修订链或授权已并发变更，本次问询拒绝落盘需重查（HTTP 409） |
| `COMPLIANCE_LEAKAGE_VIOLATION` | M7 | 台账落盘前检测到越权或失效版本泄密 |
