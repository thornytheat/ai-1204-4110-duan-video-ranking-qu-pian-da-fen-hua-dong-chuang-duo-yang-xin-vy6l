# 深度设计与模块登记（DEPTH）

- 项目名称：`feed_diversity_arbiter`（短视频信息流精排去偏打分、作者类目滑动窗打散与热点时效衰减重排器）
- 领域：AI/ML - 搜索与推荐
- 运行形态：纯后端（CLI + 标准库 HTTP JSON API，零第三方依赖）
- 主业务对象：短视频信息流精排候选与热点生命周期状态
- 主业务产出：满足滑动窗多样性配额与时效衰减约束的终排序列
- 持久化状态引擎：SQLite WAL（`viral_topics`、`author_impressions`、`creator_quota_ledger`、`feed_slates`、`slate_items`、`exposure_recycle_orders`、`exposure_recycle_ledger`）

## 功能模块

| 模块编号 | 子包与职责 | 核心状态 / 算法特性 | 核心代码路径 | 专属测试路径 |
| --- | --- | --- | --- | --- |
| M1 | `ips_bias_corrector`：位置逆倾向去偏与异构互动排序融合 | 因果时间过滤（无未来点击泄漏）、SNIPS 裁剪权重、RRF 跨量纲排序融合 | `src/feed_diversity_arbiter/ips_bias_corrector/contracts.py`, `src/feed_diversity_arbiter/ips_bias_corrector/propensity_fuser.py`, `src/feed_diversity_arbiter/ips_bias_corrector/service.py` | `tests/test_ips_bias_corrector.py` |
| M2 | `ctr_watchtime_scorer`：多目标 CTR + 观看时长稳定打分器 | 平移 Sigmoid / Softplus / Log-Sum-Exp、掩码填充单批一致性 | `src/feed_diversity_arbiter/ctr_watchtime_scorer/contracts.py`, `src/feed_diversity_arbiter/ctr_watchtime_scorer/stabilized_logit_scorer.py`, `src/feed_diversity_arbiter/ctr_watchtime_scorer/service.py` | `tests/test_ctr_watchtime_scorer.py` |
| M3 | `viral_decay_clock`：热点话题半衰期与生命周期衰减时钟 | SQLite WAL 持久化热点状态、半开窗口 `[publish_ts, expire_ts)`、增速阻尼 | `src/feed_diversity_arbiter/viral_decay_clock/contracts.py`, `src/feed_diversity_arbiter/viral_decay_clock/halflife_clock.py`, `src/feed_diversity_arbiter/viral_decay_clock/service.py` | `tests/test_viral_decay_clock.py` |
| M4 | `author_window_cap`：作者与热点滚动时间窗频控与槽位间隔守卫 | SQLite WAL 历史曝光回溯、软疲劳衰减、硬频控拦截与槽位间隔审计 | `src/feed_diversity_arbiter/author_window_cap/contracts.py`, `src/feed_diversity_arbiter/author_window_cap/sliding_cap_guard.py`, `src/feed_diversity_arbiter/author_window_cap/service.py` | `tests/test_author_window_cap.py` |
| M5 | `category_mmr_rerank`：滑动窗类目 MMR 打散与重排指标计算 | 语义相似度惩罚、分级约束降级、空候选池与零正例安全指标 | `src/feed_diversity_arbiter/category_mmr_rerank/contracts.py`, `src/feed_diversity_arbiter/category_mmr_rerank/windowed_mmr_engine.py`, `src/feed_diversity_arbiter/category_mmr_rerank/service.py` | `tests/test_category_mmr_rerank.py` |
| M6 | `cold_creator_boost`：冷启动创作者保量槽位守恒分配器 | `Decimal` 最大余额法整数槽位守恒、SQLite WAL 台账轮转与插入位分配 | `src/feed_diversity_arbiter/cold_creator_boost/contracts.py`, `src/feed_diversity_arbiter/cold_creator_boost/quota_slot_allocator.py`, `src/feed_diversity_arbiter/cold_creator_boost/service.py` | `tests/test_cold_creator_boost.py` |
| M7 | `feed_slate_recorder`：端到端终排编排、状态传播与审计存储 | 经公开契约与服务编排 M1..M6、写回 M4/M6/M7 WAL 表及原子 JSON 快照 | `src/feed_diversity_arbiter/feed_slate_recorder/contracts.py`, `src/feed_diversity_arbiter/feed_slate_recorder/slate_orchestrator.py`, `src/feed_diversity_arbiter/feed_slate_recorder/service.py` | `tests/test_feed_slate_recorder.py` |
| M8 | `exposure_recycle`：风控无效曝光回收与可核对回收台账 | 软标记失效不删行、回收单号幂等、单曝光唯一回收、系统裁定范围说明、冷启额度反向冲减、剩余有效曝光重算 | `src/feed_diversity_arbiter/exposure_recycle/contracts.py`, `src/feed_diversity_arbiter/exposure_recycle/service.py` | `tests/test_exposure_recycle.py` |

## 模块依赖 DAG 与隔离边界

- 无环有向依赖：`M1`、`M3`、`M4` 零同级业务依赖；`M2 -> M1 (contracts)`；`M5 -> M4 (service)`；`M6 -> M4 (contracts)`；`M7 -> M1..M6 (contracts, service)`；`M8 -> core (SlateDatabase)`，并通过 `M7` 门面暴露，只读 `feed_slates`/`slate_items`、软标记 `author_impressions`、反向冲减 `creator_quota_ledger`，不改写 M7 历史记录。
- 禁止穿透同级私有算法文件（如 `propensity_fuser.py`、`stabilized_logit_scorer.py`、`halflife_clock.py`、`sliding_cap_guard.py`、`windowed_mmr_engine.py`、`quota_slot_allocator.py`、`slate_orchestrator.py`）。
- 端到端集成测试独立置于 `tests/test_e2e_arbiter.py`，不计入任一单模块专属测试配额。

## 深度登记表（TRAP）

| 陷阱编号 | 类别 | 工程风险与防线机制 | 处理位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| TRAP-23 | 时间窗口边界 | 热点生命周期严格使用半开新鲜度区间 `[publish_ts, expire_ts)`，在 `query_ts == expire_ts` 处立即过期为 `1.0`，避免相邻热点波次在边界重叠或重复加权 | `src/feed_diversity_arbiter/viral_decay_clock/halflife_clock.py:35` | `tests/test_viral_decay_clock.py::TestViralDecayClock::test_trap23_half_open_window_includes_publish_excludes_expire` |
| TRAP-24 | 整数配额守恒 | 冷启动创作者槽位分配采用 `Decimal` 最大余额法（Hamilton 配额）及容量缺口再分配，严格保证各分层整数配额之和等于总冷启动预算，杜绝浮点舍入丢槽 | `src/feed_diversity_arbiter/cold_creator_boost/quota_slot_allocator.py:29` | `tests/test_cold_creator_boost.py::TestColdCreatorBoost::test_trap24_largest_remainder_exact_slot_conservation_three_equal_tiers` |
| TRAP-31 | 数值稳定性 | CTR 与观看时长多目标打分采用分段平移 Sigmoid、Softplus 与 Log-Sum-Exp，在极端 logit（±500、±1000）输入下避免 `exp()` 溢出与 `NaN` | `src/feed_diversity_arbiter/ctr_watchtime_scorer/stabilized_logit_scorer.py:32` | `tests/test_ctr_watchtime_scorer.py::TestCtrWatchtimeScorer::test_trap31_extreme_logits_plus_minus_500_stay_finite` |
| TRAP-42 | 因果时间防泄漏 | IPS 位置去偏前置因果事件过滤器，严格丢弃 `event_ts >= request_ts` 或标记 `is_post_impression=True` 的曝光后点击信号，防止未来标签倒灌精排得分 | `src/feed_diversity_arbiter/ips_bias_corrector/propensity_fuser.py:34` | `tests/test_ips_bias_corrector.py::TestIpsBiasCorrector::test_trap42_drops_future_and_post_impression_events` |
| TRAP-43 | 边界评测安全 | 终排质量指标 `NDCG@K`、`ILAD`、类目熵与基尼系数在空候选池及全零正例（`IDCG == 0`）场景下安全返回 `0.0` 与显式状态码，不触发除零异常或 `NaN` | `src/feed_diversity_arbiter/category_mmr_rerank/windowed_mmr_engine.py:73` | `tests/test_category_mmr_rerank.py::TestCategoryMmrRerank::test_trap43_zero_positive_labels_avoid_division_by_zero` |
| TRAP-50 | 异构多目标融合 | 完播率、点赞率、转发率与评论率量纲差异显著，采用分通道排序倒数融合（RRF + 排名百分位）替代原始值线性相加，对任意单通道正单调缩放保持严格不变 | `src/feed_diversity_arbiter/ips_bias_corrector/propensity_fuser.py:120` | `tests/test_ips_bias_corrector.py::TestIpsBiasCorrector::test_trap50_heterogeneous_rank_fusion_is_scale_invariant` |
| TRAP-53 | 批单推理一致性 | 批量多目标打分与 Softmax 归一化通过显式有效掩码完全隔离 `is_padding=True` 占位项，确保单条推理与带极端填充值批处理输出误差不超过 `1e-12` | `src/feed_diversity_arbiter/ctr_watchtime_scorer/stabilized_logit_scorer.py:112` | `tests/test_ctr_watchtime_scorer.py::TestCtrWatchtimeScorer::test_trap53_single_vs_padded_batch_invariance` |
| TRAP-61 | 回收幂等与单曝光唯一 | 回收单以 `recycle_id` 为主键、曝光以 `impression_id UNIQUE` 入台账，且 UPDATE 时再校验 `recycle_id IS NULL`，保证同一回收单重试/重复提交只生效一次、任一曝光不会被两张回收单重复回收；并发首写冲突降级为幂等回放 | `src/feed_diversity_arbiter/exposure_recycle/service.py:47` | `tests/test_exposure_recycle.py::TestExposureRecycle::test_duplicate_order_submission_is_idempotent_and_applies_once` |
| TRAP-62 | 历史不可变与软标记 | 回收只对 `author_impressions` 写入 `recycle_id/recycled_ts` 软标记，绝不删行、绝不改写 `feed_slates`/`slate_items`/审计 JSON；M4 频控查询统一追加 `recycle_id IS NULL`，使下一次推荐按剩余有效曝光重算，而未确认曝光（无溯源行）照常占用 | `src/feed_diversity_arbiter/author_window_cap/service.py:46` | `tests/test_exposure_recycle.py::TestExposureRecycle::test_historical_slate_payload_remains_unchanged_after_recycle` |
| TRAP-63 | 冷启额度守恒冲减 | 回收冷启槽位时按创作者/分群对 `creator_quota_ledger` 的 `allocated_slots` 与 `consumed_slots` 同步做 `MAX(...,0)` 反向冲减，释放冷启额度且杜绝负余额，未被回收的冷启曝光额度保持不变 | `src/feed_diversity_arbiter/exposure_recycle/service.py:216` | `tests/test_exposure_recycle.py::TestExposureRecycle::test_recycled_cold_creator_slots_release_cold_start_quota` |
| TRAP-64 | 旧库平滑迁移 | M8 之前的 `author_impressions` 无回收列，初始化时以 `PRAGMA table_info` 探测并幂等 `ALTER TABLE` 补列，新索引在迁移步骤内创建，避免在旧表上直接建部分索引导致 `no such column` 失败 | `src/feed_diversity_arbiter/core/slate_store.py:208` | `tests/test_exposure_recycle.py::TestRecycleSchemaMigration::test_legacy_author_impressions_table_gains_recycle_columns` |
