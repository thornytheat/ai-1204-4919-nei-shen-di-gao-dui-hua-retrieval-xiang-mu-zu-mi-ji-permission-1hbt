# 系统设计文档 · 内审底稿对话检索与项目组密级权限版本失效（`audit_rag_vault`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向内部审计底稿核查的多轮对话 RAG 后端引擎，串联原文字符级偏移索引、长度归一化防循环改写束搜索、项目组密级与半开授权窗前置裁剪、底稿修订替代链环/重叠检测与指纹缓存失效、双路 BM25 + 向量 RRF/IPS 秩融合检索、温度校准置信拒识与 SQLite WAL 零泄密合规台账。
- 使用者与场景：内部审计师与合规复核团队在多项目隔离与底稿频繁修订环境下进行多轮追问核查，严格阻断越权密级泄密、过期/作废底稿引用与域外幻觉回答。
- **业务对象与输出**：对象：审计师多轮底稿核查提问与底稿密级 ACL/修订链；结果：严禁越权泄密与过期底稿引用的逐句核验答复报告
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 底稿字符偏移索引 | 切片内审底稿并建立中英混排/科目代码/金额原文 `[start, end)` 精确索引 | `POST /api/index/chunk` | `src/audit_rag_vault/workpaper_chunk_indexer/span_segmenter.py` `src/audit_rag_vault/workpaper_chunk_indexer/contracts.py` `src/audit_rag_vault/workpaper_chunk_indexer/service.py` | `tests/test_workpaper_chunk_indexer.py` |
| 多轮追问意图改写 | 跟踪审计师多轮指代焦点并执行长度归一化防循环改写束搜索与 BIO 标注 | `POST /api/dialogue/rewrite` | `src/audit_rag_vault/followup_intent_tracker/rewrite_beam.py` `src/audit_rag_vault/followup_intent_tracker/contracts.py` `src/audit_rag_vault/followup_intent_tracker/service.py` | `tests/test_followup_intent_tracker.py` |
| 项目组密级权限门禁 | 持久化项目组密级授权与半开授权窗并在检索前完成零泄密前置裁剪 | `POST /api/acl/check` | `src/audit_rag_vault/clearance_acl_gate/acl_guard.py` `src/audit_rag_vault/clearance_acl_gate/contracts.py` `src/audit_rag_vault/clearance_acl_gate/service.py` | `tests/test_clearance_acl_gate.py` |
| 双路证据秩融合检索 | 在前置过滤后的活跃授权切片上执行 BM25 + 向量 RRF 秩融合与指纹缓存 | `POST /api/retrieve` | `src/audit_rag_vault/dual_evidence_retriever/rrf_ranker.py` `src/audit_rag_vault/dual_evidence_retriever/contracts.py` `src/audit_rag_vault/dual_evidence_retriever/service.py` | `tests/test_dual_evidence_retriever.py` |
| 底稿修订失效链 | 维护底稿修订替代图、拦截环依赖与生效窗重叠并输出版本配置失效指纹 | `POST /api/revisions/register` | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py` `src/audit_rag_vault/revision_expiry_chain/contracts.py` `src/audit_rag_vault/revision_expiry_chain/service.py` | `tests/test_revision_expiry_chain.py` |
| 逐句引用核验与拒识 | 校验逐句原文偏移与数值一致性并执行温度缩放概率校准与 OOD 能量拒识 | `POST /api/verify` | `src/audit_rag_vault/citation_span_verifier/grounding_calibrator.py` `src/audit_rag_vault/citation_span_verifier/contracts.py` `src/audit_rag_vault/citation_span_verifier/service.py` | `tests/test_citation_span_verifier.py` |
| 合规台账与原子导出 | 校验零泄密不变量、落盘 SQLite WAL 合规核查台账并原子导出 JSON 快照 | `POST /api/journal/export` | `src/audit_rag_vault/audit_rag_journal/compliance_ledger.py` `src/audit_rag_vault/audit_rag_journal/contracts.py` `src/audit_rag_vault/audit_rag_journal/service.py` | `tests/test_audit_rag_journal.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 同义图与依赖环路检测 | 底稿修订替代链出现自环或三节点环 `R1 -> R2 -> R3 -> R1`；直觉处理易导致：递归追踪最新版本时死循环或栈溢出 | 写入前执行 DFS 三色环检测，返回精确环路径并抛 `REVISION_CYCLE_DETECTED` | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:43` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_detects_self_reference_and_multi_hop_supersedes_cycles` |
| 半开时间与数值区间边界 (审计师授权窗边界 `grant_end` 时刻访问或相邻授权窗接缝时刻查询) | 闭区间判定导致过期时刻越权放行，或相邻两段授权重复命中 | 统一采用半开区间 `[grant_start, grant_end)`，右端点精确拒绝且相邻窗仅激活后段 | `src/audit_rag_vault/clearance_acl_gate/acl_guard.py:39` | `tests/test_clearance_acl_gate.py::TestClearanceAclGate::test_half_open_window_boundary_excludes_exact_grant_end` |
| 版本生效时间窗重叠控制 | 同一底稿存在两条生效时间窗重叠的 `ACTIVE` 修订版本；直觉处理易导致：检索结果随机命中旧版或新版，导致审计结论漂移 | 写入前按底稿聚合检查半开生效窗重叠并阻断写入，仅放行首尾相接窗口 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:82` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_blocks_overlapping_active_effective_windows_allows_abutting` |
| 置信度校准与分布外拒识 | 未校准过自信 Logits 盲目放行与域外问题（OOD）高置信胡答；直觉处理易导致：对毫无底稿支撑的域外问题仍给出高分误答 | 最小化 NLL 拟合温度参数 $T$ 显著降低 ECE，并结合自由能门限触发 `ABSTAIN_OOD_LOW_CONFIDENCE` | `src/audit_rag_vault/citation_span_verifier/grounding_calibrator.py:73` | `tests/test_citation_span_verifier.py::TestCitationSpanVerifier::test_temperature_calibration_significantly_reduces_ece` |
| 多字节混排与偏移映射保真 | 中英混排、全角金额（`￥１，２８０，５００．００`）、组合重音（`Cafe\u0301`）与 Emoji 下引用偏移错位；直觉处理易导致：直接在 NFKC/小写字符串上算下标，切回原文发生截断错位 | 维护字符簇级 NFKC 到原文 `[start, end)` 映射并保护科目代码与金额词元，逐字校验通过 | `src/audit_rag_vault/workpaper_chunk_indexer/span_segmenter.py:39` | `tests/test_workpaper_chunk_indexer.py::TestWorkpaperChunkIndexer::test_unicode_nfkc_combining_and_emoji_exact_offsets` |
| 束搜索预算与合法序列约束 | 多轮改写束搜索偏好极短空串、陷入复读循环，或 BIO 槽位出现 `O -> I-SUBJ` 非法转移；直觉处理易导致：改写退化为单字残缺词、重复词死循环或产出断裂槽位标签 | 应用 Wu 长度归一化与 n-gram 重复阻断，Viterbi 对非法 BIO 转移施加 `-1e9` 硬掩码 | `src/audit_rag_vault/followup_intent_tracker/rewrite_beam.py:221` | `tests/test_followup_intent_tracker.py::TestFollowupIntentTracker::test_length_normalized_beam_blocks_short_collapse_and_loops` |
| 多路异构分数融合与位置纠偏 | BM25 与向量余弦异构分数直接相加被单路垄断，或历史高曝光旧底稿压制低曝光定稿；直觉处理易导致：词法分放大 250 倍后完全主导排序，新定稿被埋没 | 使用基于秩序的 RRF 融合（正尺度缩放严格不变）并结合符号门控 IPS 逆倾向纠偏 | `src/audit_rag_vault/dual_evidence_retriever/rrf_ranker.py:140` | `tests/test_dual_evidence_retriever.py::TestDualEvidenceRetriever::test_rrf_ranking_strictly_invariant_to_250x_channel_scale_shift` |
| 版本与参数变更缓存自动失效 | 底稿替代/作废、授权撤销或检索超参变更后仍静默复用旧查询缓存；直觉处理易导致：审计师继续读到已废止底稿或已失效策略产生的陈旧命中 | 以 `code_version + policy_digest + lineage_digest + acl_digest + config_digest` 构造复合指纹键自动失效 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:121` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_fingerprint_invalidates_on_revision_supersede_revoke_or_policy_change` |
| 同科目多份有效底稿金额冲突 | 同一科目有两份仍在有效期内、授权可见但金额对不上的底稿（可能分属不同 `workpaper_id`，绕开同底稿窗口重叠拦截）；只取最高分单段答复快却会让初审忽略另一金额，全量多段并列又明显变慢 | `auto` 口径按科目检测到 ≥2 个不同有效修订时才启动有界多段并列核验；金额按 `(科目, 指标, 币种)` 子句级对齐，冲突时 `ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT` 并列全部带偏移引用并落台账，默认升级人工裁定；一致则多段互证放行；策略支持 `flag_all/never` | `src/audit_rag_vault/citation_span_verifier/conflict_adjudicator.py` | `tests/test_multi_segment_conflict_pin_guard.py::TestMultiSegmentConflictAdjudication` |
| 跨项目组/幽灵替代登记 | 替代登记指向不存在的被替代底稿，或指向别项目组现行版本；自动替代 UPDATE 会越权把别组版本改为 SUPERSEDED 并裁剪生效窗 | 写入前校验目标存在、`engagement_id` 与 `workpaper_id` 一致；违例抛 `SUPERSEDE_TARGET_NOT_FOUND` / `SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH` / `SUPERSEDE_WORKPAPER_MISMATCH`，零写入；自环仍归环检测 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py` | `tests/test_multi_segment_conflict_pin_guard.py::TestSupersedeTargetGuard` |
| 并发撤销/收权的跨阶段版本漂移 | 同一次问询检索后、台账写入前另一线程撤销修订或收权，台账仍记录旧指纹并引用写入时已失效的底稿（TOCTOU） | 问询入口捕获 `VersionPin`（链/ACL 摘要、活跃修订与授权集、正文快照）贯穿检索/核验/台账；提交前 `check_pin_fresh` 围栏，漂移抛 `QUERY_VERSION_PIN_DRIFT` 且不写台账；支持传入旧钉确定性复现竞态 | `src/audit_rag_vault/version_pin.py`、`src/audit_rag_vault/cli.py::AuditRagVaultEngine.query_turn` | `tests/test_multi_segment_conflict_pin_guard.py::TestQueryVersionPinConsistency::test_concurrent_revocation_and_grant_withdrawal_drifts_pin_and_blocks_ledger` |

## 4. 核心不变式与一致性约束

- **零泄密不变量**：任意一次核查问答返回命中集合与逐句引用集合与未授权密级集合、已替代/作废版本集合的交集必须严格为空；违反时 `audit_rag_journal` 拒绝落盘并抛出 `COMPLIANCE_LEAKAGE_VIOLATION`。
- **原文逐字一致不变量**：所有通过核验的 `CitationSpan` 必须满足 `raw_revision_content[char_start:char_end] == quoted_raw`，且句中出现的金额与百分比均需在引用原文中得到数值匹配。
- **跨模块失效传播不变量**：`revision_expiry_chain` 或 `clearance_acl_gate` 在 SQLite WAL 中发生任意版本替代/撤销或授权变更后，其摘要指纹立即变化，触发 `dual_evidence_retriever` 缓存自动失效并重算最新授权活跃版本。
- **单问询版本钉不变量**：同一次问询的检索命中、核验原文与台账记录必须源自同一个 `VersionPin`（相同 `lineage_digest/acl_digest/active_revision_ids/active_grant_ids`）；台账提交前围栏发现钉已漂移时拒绝落盘并返回 `QUERY_VERSION_PIN_DRIFT`。
- **冲突不静默不变量**：同一科目同一口径存在 ≥2 个有效授权来源的不一致金额时，报告必须包含全部冲突侧的金额与可核验引用，并以显式冲突裁定码收口；任何单段最高分捷径都不得丢弃其余金额。

## 5. 运行边界与非目标范围

- 本系统为纯标准库后端与检索算法引擎，不含外部神经重排大模型权重托管，也不提供图形化 Web 前端界面（所有能力均通过 CLI 与 HTTP JSON API 暴露）。
