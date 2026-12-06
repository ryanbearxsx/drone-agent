# 美团无人机履约智能客服 Agent（坐席副驾）

面向美团无人机外卖一线客服坐席的 **Copilot（坐席副驾）** 工程实现：
负责「16 位订单准入校验 → 意图识别 → 三层并发事实取证 → 四路召回与重排 → 大模型结构化裁定 → 引用硬校验 → 坐席确认与幂等执行 → 分歧台账回流」全链路闭环。

## 开发进度（6 步渐进式落地）

- [x] **Step 1**：项目骨架、统一网关配置（`app/config.py`）与全链路核心数据结构（`app/schemas.py`），通过 105 条金标准全量结构校验
- [x] **Step 2**：知识库解析与入库（`kb_rule` + `kb_chunk` + `must_include` 例外自动关联 + SQLite/PG 双存储）
- [x] **Step 3**：16 位订单号入口拦截 + 基于 105 条事实快照的三层并发取证工具（含事实反推纠偏）
- [x] **Step 4**：R1–R4 四路并行召回 + RRF 融合 + 真重排 + 1.2s 超时降级与配额组装
- [x] **Step 5**：统一网关 LLM 裁定 + 第 ⑥ 步引用硬校验 + 坐席确认与幂等执行回流（5 类分歧台账）
- [x] **Step 6**：座舱双栏演示网页（FastAPI）+ 35 题超时 / 105 题全量自动评测报告 + `Dockerfile`

## 环境准备

1. 复制 `.env.example` 为 `.env`，填入硅基流动（SiliconFlow）或兼容 OpenAI 协议的模型网关地址与 API Key（`.env` 已被 `.gitignore` 忽略，切勿提交到仓库）。
2. 安装依赖：

```powershell
pip install -r coding/requirements.txt
```

## 快速启动座舱双栏工作台

在仓库根目录执行（Windows 如存在多版本 Python，请使用已安装依赖的 Python 3.11 路径）：

```powershell
python -m uvicorn app.main:app --app-dir coding --host 127.0.0.1 --port 8000
```

启动后在浏览器打开 `http://127.0.0.1:8000`，即可从下拉框一键加载 105 条预置测试题或自由输入多轮对话，体验：
- 左栏：多轮顾客对话、坐席补充、16 位订单号
- 右栏：事实取证快照、纠偏/冲突预警横幅、可展开规则原文、B-⑧ 坐席采纳/修改/否决与 B-⑨ 幂等防重刷回执

## 一键自动评测与 5 类分歧台账

```powershell
# 快速 10 题冒烟
python coding/eval/run_eval.py --scope sample10 --concurrency 3

# 先跑 35 条「超时催送」核心场景（Q001–Q035）
python coding/eval/run_eval.py --scope timeout35 --concurrency 3 --llm-timeout 20

# 跑全量 105 题（100 条 8 类意图 + 5 条入口拦截）
python coding/eval/run_eval.py --scope all105 --concurrency 3 --llm-timeout 20
```

每次评测会自动在 `coding/eval_runs/<时间戳>_<scope>/` 下生成：
- `report.md`：总指标（对标验收红线）+ 按一级意图拆分表
- `divergence_ledger.csv`：自动按上游优先原则归因的 5 类分歧台账
- `raw_results.jsonl`：每题完整输入/输出明细

## 分步验收测试

```powershell
python coding/tests/test_step1_schemas.py
python coding/tests/test_step2_kb.py
python coding/tests/test_step3_facts.py
python coding/tests/test_step4_retrieval.py
python coding/tests/test_step5_agent.py
python coding/tests/test_step6_web.py
```

## Docker 构建与运行

```powershell
docker build -t drone-copilot coding
docker run -p 8000:8000 --env-file coding/.env drone-copilot
```
