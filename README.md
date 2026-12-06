> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# audit_rag_vault · 内审底稿对话检索与项目组密级权限版本失效系统

基于 Python 3.11 纯标准库实现的企业内审底稿对话式检索增强（RAG）后端引擎。系统围绕「项目组密级前置裁剪」「底稿修订替代链版本失效」与「逐句原文字符级引用核验」三大防线设计，确保多轮审计核查问答过程中零越权泄密、零过期底稿引用与分布外问题显式拒识。

## 系统架构与七个独立功能模块

```text
用户多轮核查提问
  │
  ▼
[M2 followup_intent_tracker]  多轮指代消解 + 长度归一化防循环束搜索 + Viterbi 合法 BIO 槽位标注
  │
  ▼
[M3 clearance_acl_gate] ─────┐  项目组密级（PUBLIC/INTERNAL/CONFIDENTIAL/CORE_WORKPAPER）
[M5 revision_expiry_chain] ──┤  半开授权窗 [grant_start, grant_end) 与修订链环/重叠检测（SQLite WAL）
[M1 workpaper_chunk_indexer] ┘  中英混排/科目代码/全角金额字符级 [start, end) 精确索引
  │
  ▼  (前置裁剪 + 配置/权限/版本指纹缓存失效)
[M4 dual_evidence_retriever]  BM25 词法 + 哈希语义向量 RRF 秩融合（250x 尺度不变）+ IPS 纠偏
  │
  ▼
[M6 citation_span_verifier]   逐句原文偏移核验 + 数值一致性校验 + 温度缩放校准与能量 OOD 拒识
                              └─ 同科目多段金额冲突裁定（并列呈证 / 升级人工，不静默略过）
  │
  ▼
[M7 audit_rag_journal]        零泄密不变量断言 + SQLite WAL 合规台账落盘 + 原子 JSON 导出
                              └─ 问询版本钉 VersionPin：检索/核验/台账同版链与授权，提交前漂移围栏
```

## 快速运行（Python 3.11 零第三方依赖）

### 1. 运行全量单元测试与端到端集成测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 命令

```bash
# 正常多轮核查与修订版本缓存失效演示
PYTHONPATH=src python3 -m audit_rag_vault.cli demo

# 退化与对抗边界测试（修订环、生效窗重叠、跨组/幽灵替代拒收、越权探测、授权右端点、作废底稿、
# 同科目多段金额冲突裁定、并发撤销/收权版本钉漂移、OOD、250x 缩放、混合 Unicode）
PYTHONPATH=src python3 -m audit_rag_vault.cli degraded

# 同科目两份有效底稿金额冲突的多段并列核验与人工裁定演示（两端金额与来源修订全部呈证）
PYTHONPATH=src python3 -m audit_rag_vault.cli conflict

# 执行单条带权限与时间戳校验的底稿核查提问
PYTHONPATH=src python3 -m audit_rag_vault.cli query \
  --auditor auditor_lin \
  --engagement ENG-2026-FIN-01 \
  --ts 2026-08-15T10:30:00Z \
  --question "请核查科目 1122.01-RMB 华东区应收账款的最新函证余额和坏账计提比例"

# 撤销指定底稿修订版本并查看指纹变更
PYTHONPATH=src python3 -m audit_rag_vault.cli revise --action revoke --revision-id REV-INV-402-V1

# 导出合规核查台账（原子写入 JSON）
PYTHONPATH=src python3 -m audit_rag_vault.cli journal --run-demo-first --export ./data/compliance_journal.json
```

### 3. 启动 HTTP API 服务（本地或 Docker Compose）

```bash
# 本地启动（监听 8000）
PYTHONPATH=src python3 -m audit_rag_vault.api

# Docker Compose 启动（宿主机 18219 映射容器 8000，兼容 Apple Silicon arm64 / amd64）
docker compose up --build -d
curl -s http://127.0.0.1:18219/healthz
curl -s http://127.0.0.1:18219/routes
```

## 主要 HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 服务健康与 SQLite WAL 状态检查 |
| `GET` | `/routes` | 枚举已注册 API 路由清单 |
| `GET` | `/api/revisions` | 查询底稿修订记录与当前版本链摘要 |
| `GET` | `/api/grants` | 查询项目组密级授权记录与 ACL 摘要 |
| `GET` | `/api/journal` | 查询合规台账记录与聚合统计指标 |
| `POST` | `/api/index/chunk` | M1 原始底稿切片与字符级偏移索引 |
| `POST` | `/api/dialogue/rewrite` | M2 多轮追问指代消解与束搜索改写 |
| `POST` | `/api/acl/grant` | M3 登记项目组密级与半开授权窗 |
| `POST` | `/api/acl/check` | M3 前置密级权限裁剪校验 |
| `POST` | `/api/retrieve` | M4 前置过滤后 BM25 + 向量 RRF 检索 |
| `POST` | `/api/revisions/register` | M5 登记/替代底稿修订（拦截环依赖与窗口重叠） |
| `POST` | `/api/revisions/revoke` | M5 作废底稿修订并触发缓存指纹失效 |
| `POST` | `/api/verify` | M6 逐句引用偏移核验与校准后拒识 |
| `POST` | `/api/query` | 全链路七模块核查问答并落盘合规台账 |
| `POST` | `/api/journal/export` | M7 原子导出 JSON 格式合规台账 |

## 三项核验口径硬约束

1. **多段冲突不静默略过**：`/api/query` 与 M6 入口在 `verification.multi_segment_review=auto`（默认）下，仅当查询科目被 ≥2 个不同的有效授权修订覆盖时，才从「最高分单段」切换为有界多段并列核验（至多 4 修订 × 3 句）。同一 `(科目代码, 指标, 币种/单位)` 出现不一致金额时，返回 `ABSTAIN_MULTI_SEGMENT_AMOUNT_CONFLICT` 与 `adjudication.conflicts`，逐侧给出规范化金额、原文 `[start, end)` 偏移、引用句与修订/底稿 ID，两侧均进入 `cited_revision_ids` 和合规台账；金额一致则 `MULTI_SEGMENT_CORROBORATED` 正常放行。策略可切 `flag_all`（保留答复但挂冲突标记）或 `never`（旧单段快路径）。内置演示：`PYTHONPATH=src python3 -m audit_rag_vault.cli conflict`。
2. **替代登记越界直接拒收**：`/api/revisions/register`（及 `RevisionExpiryChainService.register_revision`）携带 `supersedes_id` 时，目标不存在 → `SUPERSEDE_TARGET_NOT_FOUND`（HTTP 404）；跨项目组 `engagement_id` → `SUPERSEDE_ENGAGEMENT_SCOPE_MISMATCH`（HTTP 403）；跨 `workpaper_id` 修订线 → `SUPERSEDE_WORKPAPER_MISMATCH`（HTTP 403）。校验先于任何写入与自动替代 UPDATE，别组现行版本的状态与生效窗不会被改动；自环仍由环检测判 `REVISION_CYCLE_DETECTED`。
3. **一次问询同一版链与授权**：每次 `/api/query` 在入口捕获 `VersionPin`（`lineage_digest + acl_digest + 活跃修订集 + 有效授权集 + 正文快照`），检索（`retrieve(version_pin=...)`）、核验原文与台账 `report_payload.version_pin` 全部落在该钉上；台账写入前执行提交前围栏，发现并发撤销/收权导致摘要或活跃集漂移即抛 `QUERY_VERSION_PIN_DRIFT`（HTTP 409）且不写台账，避免报告引用台账写入时已失效的底稿。`degraded` 场景第 10 项以「先捕钉、再撤销修订与授权、用旧钉发起问询」确定性复现该竞态。

## 工程文档

- 契约与数学规格：[docs/SPEC.md](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
