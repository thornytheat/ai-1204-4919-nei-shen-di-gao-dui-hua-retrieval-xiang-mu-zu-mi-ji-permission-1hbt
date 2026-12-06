# 架构与核心设计 · audit_rag_vault · 内审底稿对话检索与项目组密级权限版本失效系统

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：面向内部审计底稿核查的多轮对话 RAG 后端引擎，串联原文字符级偏移索引、长度归一化防循环改写束搜索、项目组密级与半开授权窗前置裁剪、底稿修订替代链环/重叠检测与指纹缓存失效、双路 BM25 + 向量 RRF/IPS 秩融合检索、温度校准置信拒识与 SQLite WAL 零泄密合规台账。
- **业务场景**：内部审计师与合规复核团队在多项目隔离与底稿频繁修订环境下进行多轮追问核查，严格阻断越权密级泄密、过期/作废底稿引用与域外幻觉回答。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 切片内审底稿并建立中英混排/科目代码/金额原文 `[start, end)` 精确索引 | `POST /api/index/chunk` | `src/audit_rag_vault/workpaper_chunk_indexer/span_segmenter.py` `src/audit_rag_vault/workpaper_chunk_indexer/contracts.py` `src/audit_rag_vault/workpaper_chunk_indexer/service.py` | `tests/test_workpaper_chunk_indexer.py` |
| `多轮追问意图改写` | 跟踪审计师多轮指代焦点并执行长度归一化防循环改写束搜索与 BIO 标注 | `src/audit_rag_vault/followup_intent_tracker/rewrite_beam.py` `src/audit_rag_vault/followup_intent_tracker/contracts.py` `src/audit_rag_vault/followup_intent_tracker/service.py` | `tests/test_followup_intent_tracker.py` |
| `项目组密级权限门禁` | 持久化项目组密级授权与半开授权窗并在检索前完成零泄密前置裁剪 | `src/audit_rag_vault/clearance_acl_gate/acl_guard.py` `src/audit_rag_vault/clearance_acl_gate/contracts.py` `src/audit_rag_vault/clearance_acl_gate/service.py` | `tests/test_clearance_acl_gate.py` |
| `双路证据秩融合检索` | 在前置过滤后的活跃授权切片上执行 BM25 + 向量 RRF 秩融合与指纹缓存 | `src/audit_rag_vault/dual_evidence_retriever/rrf_ranker.py` `src/audit_rag_vault/dual_evidence_retriever/contracts.py` `src/audit_rag_vault/dual_evidence_retriever/service.py` | `tests/test_dual_evidence_retriever.py` |
| `底稿修订失效链` | 维护底稿修订替代图、拦截环依赖与生效窗重叠并输出版本配置失效指纹 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py` `src/audit_rag_vault/revision_expiry_chain/contracts.py` `src/audit_rag_vault/revision_expiry_chain/service.py` | `tests/test_revision_expiry_chain.py` |
| `逐句引用核验与拒识` | 校验逐句原文偏移与数值一致性并执行温度缩放概率校准与 OOD 能量拒识 | `src/audit_rag_vault/citation_span_verifier/grounding_calibrator.py` `src/audit_rag_vault/citation_span_verifier/contracts.py` `src/audit_rag_vault/citation_span_verifier/service.py` | `tests/test_citation_span_verifier.py` |
| `合规台账与原子导出` | 校验零泄密不变量、落盘 SQLite WAL 合规核查台账并原子导出 JSON 快照 | `src/audit_rag_vault/audit_rag_journal/compliance_ledger.py` `src/audit_rag_vault/audit_rag_journal/contracts.py` `src/audit_rag_vault/audit_rag_journal/service.py` | `tests/test_audit_rag_journal.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 底稿修订替代链出现自环或三节点环 `R1 -> R2 -> R3 -> R1`：写入前执行 DFS 三色环检测，返回精确环路径并抛 `REVISION_CYCLE_DETECTED` | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:43` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_detects_self_reference_and_multi_hop_supersedes_cycles` |
| INV-02 | 审计师授权窗边界 `grant_end` 时刻访问或相邻授权窗接缝时刻查询：统一采用半开区间 `[grant_start, grant_end)`，右端点精确拒绝且相邻窗仅激活后段 | `src/audit_rag_vault/clearance_acl_gate/acl_guard.py:39` | `tests/test_clearance_acl_gate.py::TestClearanceAclGate::test_half_open_window_boundary_excludes_exact_grant_end` |
| INV-03 | 同一底稿存在两条生效时间窗重叠的 `ACTIVE` 修订版本：写入前按底稿聚合检查半开生效窗重叠并阻断写入，仅放行首尾相接窗口 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:82` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_blocks_overlapping_active_effective_windows_allows_abutting` |
| INV-04 | 未校准过自信 Logits 盲目放行与域外问题（OOD）高置信胡答：最小化 NLL 拟合温度参数 $T$ 显著降低 ECE，并结合自由能门限触发 `ABSTAIN_OOD_LOW_CONFIDENCE` | `src/audit_rag_vault/citation_span_verifier/grounding_calibrator.py:73` | `tests/test_citation_span_verifier.py::TestCitationSpanVerifier::test_temperature_calibration_significantly_reduces_ece` |
| INV-05 | 中英混排、全角金额（`￥１，２８０，５００．００`）、组合重音（`Cafe\u0301`）与 Emoji 下引用偏移错位：维护字符簇级 NFKC 到原文 `[start, end)` 映射并保护科目代码与金额词元，逐字校验通过 | `src/audit_rag_vault/workpaper_chunk_indexer/span_segmenter.py:39` | `tests/test_workpaper_chunk_indexer.py::TestWorkpaperChunkIndexer::test_unicode_nfkc_combining_and_emoji_exact_offsets` |
| INV-06 | 多轮改写束搜索偏好极短空串、陷入复读循环，或 BIO 槽位出现 `O -> I-SUBJ` 非法转移：应用 Wu 长度归一化与 n-gram 重复阻断，Viterbi 对非法 BIO 转移施加 `-1e9` 硬掩码 | `src/audit_rag_vault/followup_intent_tracker/rewrite_beam.py:221` | `tests/test_followup_intent_tracker.py::TestFollowupIntentTracker::test_length_normalized_beam_blocks_short_collapse_and_loops` |
| INV-07 | BM25 与向量余弦异构分数直接相加被单路垄断，或历史高曝光旧底稿压制低曝光定稿：使用基于秩序的 RRF 融合（正尺度缩放严格不变）并结合符号门控 IPS 逆倾向纠偏 | `src/audit_rag_vault/dual_evidence_retriever/rrf_ranker.py:140` | `tests/test_dual_evidence_retriever.py::TestDualEvidenceRetriever::test_rrf_ranking_strictly_invariant_to_250x_channel_scale_shift` |
| INV-08 | 底稿替代/作废、授权撤销或检索超参变更后仍静默复用旧查询缓存：以 `code_version + policy_digest + lineage_digest + acl_digest + config_digest` 构造复合指纹键自动失效 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py:121` | `tests/test_revision_expiry_chain.py::TestRevisionExpiryChain::test_fingerprint_invalidates_on_revision_supersede_revoke_or_policy_change` |
| INV-09 | 同一科目存在两份仍在有效期内且授权可见的底稿、金额对不上时，核验入口只引用最高分单段会让初审忽略另一金额：`auto` 口径下按科目 fan-out 多段并列核验，按 `(科目, 指标, 币种/单位)` 对齐金额，冲突时抛 `ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT` 并把全部冲突侧原文引用写入报告与台账，绝不静默略过 | `src/audit_rag_vault/citation_span_verifier/conflict_adjudicator.py` `src/audit_rag_vault/citation_span_verifier/service.py` | `tests/test_multi_segment_conflict_pin_guard.py::TestMultiSegmentConflictAdjudication::test_two_valid_segments_with_mismatched_amounts_escalate_with_all_sides` |
| INV-10 | 替代登记指向不存在或跨项目组/跨底稿线的被替代版本时，自动替代 UPDATE 会越权改写别组现行版本或留下悬空链：写入前强校验目标存在性、`engagement_id` 与 `workpaper_id` 一致性，违例分别抛 `SUPERSEDE_TARGET_NOT_FOUND` / `SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH` / `SUPERSEDE_WORKPAPER_MISMATCH` 且不产生任何写入 | `src/audit_rag_vault/revision_expiry_chain/lineage_graph.py`（`RevisionLineageStore._validate_supersedes_target`） | `tests/test_multi_segment_conflict_pin_guard.py::TestSupersedeTargetGuard::test_cross_project_group_replacement_rejected_and_other_group_version_untouched` |
| INV-11 | 并发撤销/收权使同一次问询的检索、核验与台账落在不同修订链/授权版本，导致台账引用写入时已失效底稿：问询入口捕获不可变 `VersionPin`（链/ACL 摘要+活跃集+授权集+正文快照）并贯穿三阶段，台账提交前 `check_pin_fresh` 围栏，漂移即抛 `QUERY_VERSION_PIN_DRIFT` 且不落台账 | `src/audit_rag_vault/version_pin.py` `src/audit_rag_vault/cli.py`（`AuditRagVaultEngine.query_turn`） | `tests/test_multi_segment_conflict_pin_guard.py::TestQueryVersionPinConsistency::test_concurrent_revocation_and_grant_withdrawal_drifts_pin_and_blocks_ledger` |
