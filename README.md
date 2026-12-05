> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# feed_diversity_arbiter

短视频信息流精排去偏打分、作者类目滑动窗打散与热点时效衰减重排器（纯 Python 3.11 标准库后端，提供 CLI 与 HTTP JSON API）。

## 核心能力

- **M1 `ips_bias_corrector`**：因果特征时间窗过滤（剔除 `event_ts >= request_ts` 及曝光后回流事件）与位置逆倾向加权（IPS / SNIPS），通过排序倒数融合（RRF + 百分位）合并完播率、点赞率、转发率与评论率，消除异构量纲扭曲。
- **M2 `ctr_watchtime_scorer`**：基于平移 Sigmoid、Softplus 与 Log-Sum-Exp 的多目标 CTR + 观看时长打分器，在极端 logit（±500 及以上）下保持数值稳定，并确保填充样本（`is_padding=True`）不影响有效样本的单条与批量一致结果。
- **M3 `viral_decay_clock`**：基于 SQLite WAL 持久化的热点话题半衰期衰减时钟，严格采用半开新鲜度区间 `[publish_ts, expire_ts)` 与热度增速阻尼系数。
- **M4 `author_window_cap`**：基于 SQLite WAL 的作者与热点滚动时间窗频控器，同时执行历史曝光软疲劳惩罚、硬频控拦截以及单页列表内最小槽位间隔约束。
- **M5 `category_mmr_rerank`**：滑动窗类目打散 Maximal Marginal Relevance（MMR）重排引擎，并内置空候选池与零正例安全的 `NDCG@K`、`ILAD`、类目熵与基尼系数计算。
- **M6 `cold_creator_boost`**：基于 `Decimal` 最大余额法（Hamilton 配额）的冷启动创作者保量槽位分配器，保证跨分层整数槽位严格守恒，并将冷启动配额台账持久化至 SQLite WAL。
- **M7 `feed_slate_recorder`**：端到端重排编排器与终排审计记录器，在输出终排序列时同步更新作者频控、冷启动配额台账、热点状态评估与终排明细表，并支持原子 JSON 快照落盘。
- **M8 `exposure_recycle`**：风控无效曝光回收器。支持只给推荐单号（系统裁定整单全部仍有效曝光并说明范围）或指定具体条目两种回收单；以软标记方式让已回收曝光立即失效、不再占用作者/话题频控与冷启额度（冷启台账反向冲减），而未确认曝光照常占用；历史推荐单与审计记录保持原样。同一回收单号重试或重复提交只生效一次，下一次推荐按剩余有效曝光重算，并交付含逐条明细的可核对回收结果。

## 目录结构

```text
configs/
  feed_rerank.json                 # 全链路重排与多样性约束配置
docs/
  DEPTH.md                         # 模块清单与核心技术陷阱登记表
  SPEC.md                          # 数据契约、SQLite 表结构与 API/CLI 规范
sample_data/
  short_video_candidates.json      # 正常短视频候选池与初始热点配置
  trend_lifecycle_updates.json     # 热点生命周期半开窗口更新样例
  degraded_feed_cases.json         # 退化场景样例（极端 logit / padding / 刷屏 / 零正例）
src/feed_diversity_arbiter/
  core/slate_store.py              # SQLite WAL 连接管理、表初始化、原子快照与错误定义
  ips_bias_corrector/              # M1 位置去偏与异构排序融合
  ctr_watchtime_scorer/            # M2 数值稳定多目标打分与填充不变性
  viral_decay_clock/               # M3 热点半衰期与半开窗口衰减时钟
  author_window_cap/               # M4 作者与话题滚动窗频控与槽位间隔
  category_mmr_rerank/             # M5 滑动窗类目 MMR 打散与安全指标
  cold_creator_boost/              # M6 冷启动创作者整数槽位守恒分配
  feed_slate_recorder/             # M7 终排编排、状态传播与审计存储
  exposure_recycle/                # M8 风控无效曝光回收、幂等回收单与逐条台账
  cli.py                           # argparse 命令行入口
  api.py                           # 纯标准库 ThreadingHTTPServer 与路由分发器
tests/                             # 9 个 unittest 测试文件（每模块独立测试 + 端到端测试）
```

## 快速运行（零第三方依赖）

要求：Python 3.11+，无需安装任何第三方包。

### 1. 运行全部单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 运行 CLI 示例与退化场景自检

```bash
# 正常短视频候选池重排 + 二次请求频控状态传播
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli demo

# 退化场景自检（±500 极端 logit、padding 不变性、单作者刷屏、零正例与空池）
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli degraded

# 自定义持久化数据库执行热点更新 -> 重排 -> 查询历史
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 decay-update --input sample_data/trend_lifecycle_updates.json
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 rerank --input sample_data/short_video_candidates.json --snapshot data/latest_slate.json
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 history --limit 10

# M8 风控回收：只给推荐单号 -> 系统裁定整单全部仍有效曝光（重复提交同单号只生效一次）
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 recycle \
  --recycle-id rc_20261205_001 --slate-id slate_xxx
# M8 风控回收：回收单指定具体条目（可重复 --item-id）
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 recycle \
  --recycle-id rc_20261205_002 --slate-id slate_xxx --item-id vid_001 --item-id vid_003
# 查询回收台账（含逐条回收明细与剩余有效曝光数）
PYTHONPATH=src python3 -m feed_diversity_arbiter.cli --db-path data/local.sqlite3 recycle-history --slate-id slate_xxx
```

### 3. 启动 HTTP API 服务

```bash
PYTHONPATH=src python3 -m feed_diversity_arbiter.api --host 127.0.0.1 --port 8000
```

或使用容器编排（默认宿主机端口 `18210`）：

```bash
docker compose up --build
curl -s http://127.0.0.1:18210/healthz
curl -s http://127.0.0.1:18210/routes
```

M8 回收接口（同一 `recycle_id` 重复调用只生效一次，重放响应带 `idempotent_replay: true`）：

```bash
# 只写推荐单号：系统裁定回收该单全部仍有效曝光并在 scope_note 说明范围
curl -s -X POST http://127.0.0.1:18210/api/recycle \
  -H 'Content-Type: application/json' \
  -d '{"recycle_id":"rc_001","slate_id":"slate_xxx"}'
# 回收单指定具体条目
curl -s -X POST http://127.0.0.1:18210/api/recycle \
  -H 'Content-Type: application/json' \
  -d '{"recycle_id":"rc_002","slate_id":"slate_xxx","item_ids":["vid_001","vid_003"]}'
# 按回收单号核对结果与逐条台账
curl -s http://127.0.0.1:18210/api/recycle/rc_001
```
