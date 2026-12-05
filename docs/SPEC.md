# 技术规范与数据契约（SPEC）

## 1. 系统边界与数据流

`feed_diversity_arbiter` 接收短视频召回/精排候选集合及请求时间戳 `request_ts`，依次执行以下 8 个模块：

1. **M1 `ips_bias_corrector`**：按 `event_ts < request_ts` 且 `is_post_impression == False` 过滤历史交互事件，基于展示位计算裁剪后的逆倾向权重（IPS / SNIPS），再用 RRF + 排名百分位融合完播、点赞、转发、评论四通道得分。
2. **M2 `ctr_watchtime_scorer`**：使用平移 Sigmoid / Softplus / Log-Sum-Exp 计算稳定的点击率、期望观看时长与复合多目标得分，并基于有效掩码屏蔽 `is_padding=True` 样本。
3. **M3 `viral_decay_clock`**：从 SQLite WAL `viral_topics` 读取话题生命周期，在半开区间 `[publish_ts, expire_ts)` 内按半衰期与增速阻尼计算热度乘子；区间外一律返回 `1.0`。
4. **M4 `author_window_cap`**：查询 SQLite WAL `author_impressions` 中 `[request_ts - lookback_sec, request_ts)` 且**未被 M8 回收（`recycle_id IS NULL`）**的历史曝光次数，执行作者/话题硬拦截、软疲劳衰减以及列表内最小槽位间隔校验。
5. **M5 `category_mmr_rerank`**：结合语义相似度（类目 `0.55` + 话题 `0.20` + 标签 Jaccard `0.25`）与滑动窗类目上限执行贪心 MMR 重排，并输出 `NDCG@K`、`ILAD`、类目熵与基尼系数。
6. **M6 `cold_creator_boost`**：基于 `Decimal` 最大余额法分配冷启动创作者整数槽位，按 SQLite WAL `creator_quota_ledger` 优先轮转低消耗创作者并插入保量槽位；M8 回收的冷启槽位会反向冲减该台账。
7. **M7 `feed_slate_recorder`**：将终排曝光写回 `author_impressions`（携带 `slate_id` 溯源键）、将冷启动发放写回 `creator_quota_ledger`、将终排摘要与明细写入 `feed_slates` / `slate_items`，并在指定路径时原子写入 JSON 审计快照。
8. **M8 `exposure_recycle`**：风控无效曝光回收。按回收单对历史推荐单的仍有效曝光做软标记失效（不删行、不改写历史推荐单），同步反向冲减冷启额度并写入逐条回收台账；同一 `recycle_id` 重试或重复提交只生效一次，下一次推荐按剩余有效曝光重算频控。

## 2. 配置文件契约（`configs/feed_rerank.json`）

| 字段段 | 关键参数 | 说明 |
| --- | --- | --- |
| `slate_size` | 整数默认 `10` | 默认终排返回槽位数 |
| `ips_debias` | `position_decay_alpha`, `min_propensity`, `max_ips_weight`, `rrf_k`, `signal_weights` | 位置倾向衰减与四通道权重 |
| `ctr_watchtime` | `ctr_weight`, `watchtime_weight`, `debias_weight`, `temperature`, `max_watchtime_sec` | 多目标融合权重与时长上限 |
| `viral_decay` | `default_half_life_sec`, `max_boost_multiplier`, `min_boost_multiplier`, `velocity_damp_coef` | 热点半衰期与增速阻尼边界 |
| `author_window_cap` | `lookback_sec`, `max_author_impressions_in_window`, `max_topic_impressions_in_window`, `min_author_slot_gap`, `min_topic_slot_gap`, `soft_fatigue_penalty` | 滚动窗频控与单页间隔阈值 |
| `category_mmr` | `lambda_relevance`, `sliding_window_size`, `max_same_category_in_window`, `max_consecutive_same_category` | 相关性/多样性折中与滑窗上限 |
| `cold_creator_boost` | `cold_slot_ratio`, `min_cold_slots`, `max_cold_slots`, `earliest_slot_index`, `tier_weights` | 冷启动保量比例与分层权重 |

## 3. SQLite WAL 持久化表结构

数据库启用 `PRAGMA journal_mode=WAL`、`PRAGMA foreign_keys=ON`、`PRAGMA busy_timeout=5000`：

- `viral_topics (topic_id PK, label, publish_ts, expire_ts, half_life_sec, peak_boost, heat_velocity, updated_ts)`：强制约束 `expire_ts > publish_ts` 与 `half_life_sec > 0.0`。
- `author_impressions (id PK, user_id, author_id, topic_id, item_id, slot_index, served_ts, slate_id, recycle_id, recycled_ts)`：按 `(user_id, served_ts)` 与 `(user_id, author_id, served_ts)` 建立索引，并对 `slate_id` 及非空 `recycle_id` 建索引。`recycle_id IS NULL` 表示仍有效曝光；被 M8 回收后写入回收单号与回收时间戳，行本身保留（软标记），历史推荐单与审计载荷保持原样。对 M8 之前的旧库通过幂等 `ALTER TABLE` 自动补列。
- `creator_quota_ledger (creator_id, tier, user_segment, allocated_slots, consumed_slots, last_grant_ts, PK(creator_id, user_segment))`：记录冷启动创作者分群发放台账；M8 回收冷启槽位时按创作者/分群对 `allocated_slots`、`consumed_slots` 做不低于 0 的反向冲减。
- `feed_slates (slate_id PK, user_id, user_segment, request_ts, slot_count, gini_category, ilad_score, ndcg_at_k, metric_status, cold_slots_granted, payload_json, created_ts)`：终排审计摘要表，M8 回收不会改写其中任何字段。
- `slate_items (slate_id, rank_pos, item_id, author_id, primary_category, topic_id, debiased_score, multi_obj_score, decay_multiplier, final_score, is_cold_creator, PK(slate_id, rank_pos))`：终排逐位明细表，外键级联关联 `feed_slates`；M8 经 `(slate_id, rank_pos)` 关联判定曝光是否为冷启槽位。
- `exposure_recycle_orders (recycle_id PK, slate_id, user_id, scope_mode, requested_item_ids, status, recycled_exposure_count, cold_quota_released_count, scope_rule, scope_note, created_ts, applied_ts)`：回收单台账。`recycle_id` 主键保证同一回收单重试或重复提交只生效一次；`scope_mode` 取值 `full_slate`（只写单号、系统裁定整单全部仍有效曝光）或 `targeted_items`（指定条目）；`status` 取值 `applied` 或 `no_effective_exposures`。
- `exposure_recycle_ledger (id PK, recycle_id FK, slate_id, impression_id UNIQUE, user_id, author_id, topic_id, item_id, slot_index, served_ts, is_cold_creator, created_ts)`：逐条回收明细，`impression_id UNIQUE` 保证任一条曝光至多被回收一次，是交付可核对回收结果的凭据表。

## 4. HTTP JSON API 规范

| 方法 | 路径 | 请求体 / 查询参数 | 响应状态与语义 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 无 | `200` 返回服务存活状态与 `journal_mode`（`wal`） |
| `GET` | `/routes` | 无 | `200` 返回全部已注册路由清单 |
| `POST` | `/api/rerank` | JSON `{user_id, request_ts, candidates, user_segment?, slate_size?, persist_state?}` | `200` 返回终排序列、指标、频控拦截与跨模块写回计数；参数非法返回 `400` / `422` |
| `POST` | `/api/trends/update` | JSON `{topics: [...], updated_ts?}` | `200` 返回更新热点数量与 `topic_ids`；窗口非法返回 `422` |
| `GET` | `/api/slates` | `?user_id=...&limit=20` | `200` 返回按请求时间倒序排列的历史终排摘要 |
| `GET` | `/api/slates/{slate_id}` | 路径参数 `slate_id` | `200` 返回单次终排完整明细与审计载荷；未找到返回 `404` |
| `POST` | `/api/recycle` | JSON `{recycle_id, slate_id, item_ids?, note?}` | `200` 返回可核对回收结果（范围、逐条明细、剩余有效曝光数、冷启释放数、`idempotent_replay`）；单号不存在 `404 SLATE_NOT_FOUND`，指定条目无仍有效曝光 `404 RECYCLE_TARGET_NOT_FOUND`，参数非法 `400 FEED_VALIDATION_ERROR`。同一 `recycle_id` 重放返回首次结果且 `idempotent_replay=true` |
| `GET` | `/api/recycle/{recycle_id}` | 路径参数 `recycle_id` | `200` 返回回收单结果与逐条台账；不存在返回 `404 RECYCLE_ORDER_NOT_FOUND` |

## 5. CLI 子命令规范

入口：`python3 -m feed_diversity_arbiter.cli [--db-path PATH] [--config-path PATH] <subcommand>`

- `demo`：使用 `sample_data/short_video_candidates.json` 执行热点写入与两次连续重排，输出完整 JSON。
- `degraded`：使用 `sample_data/degraded_feed_cases.json` 验证极端 logit、padding 一致性、单作者刷屏、零正例与空候选池。
- `rerank --input FILE [--snapshot FILE]`：执行单次重排并落盘可选原子 JSON 快照。
- `decay-update --input FILE`：批量写入或刷新热点半衰期窗口。
- `history [--user-id UID] [--limit N]`：查询持久化终排历史。
- `recycle (--input FILE | --recycle-id RID --slate-id SID [--item-id VID ...] [--note TEXT])`：提交 M8 回收单。省略 `--item-id`（或输入不含 `item_ids`）即只写推荐单号，由系统裁定整单范围；可重复 `--item-id` 定向回收具体条目。同一 `recycle_id` 重复提交只生效一次。
- `recycle-history [--slate-id SID] [--limit N]`：查询 M8 回收单台账与逐条回收明细。
