# 短视频推荐多样性优化与预算约束重排

基于 RecFlow 的真实曝光日志训练长观看精排。结合 DDRO 可微 Top-k 训练对照与逐请求换片策略，检验推荐榜单能否覆盖更多用户愿意长看的类别，并控制预测收益损失。

## 方法

1. **长观看精排**。使用曝光时间之前的历史训练 DeepFM，按验证 LogLoss 选模型，再用独立校准期拟合长观看概率。原始排序按 logit，预算使用校准概率。
2. **可微多样性对照**。在同一个 DeepFM 检查点、相同候选批次和更新步数下，比较继续纯 BCE 与加入 DDRO 风格软 Top-k 多样性奖励。
3. **GBDT 预算重排**。保留首位，检查第 2、3 位的单次换片。两个梯度提升树模型用滚动样本外精排分数构造训练动作，分别预测长看类别与长看条数的变化。只考虑预测收益损失在 1.5% 以内的换法，收益或风险未达门槛时保留原榜。

## 独立时间留出

2024 年 2 月 12–18 日共有 **134.7 万个真实请求**，其中 **66.3 万个**包含 4–6 个去重后的已曝光候选，覆盖约 **1.92 万名用户**。三个种子共享请求和反馈。下表为可换片口径的用户等权平均，差值相对各自的对照。

| 比较 | 长看类别数 Δ | 长看条数 Δ | NDCG@3 Δ |
| --- | ---: | ---: | ---: |
| GBDT 换片 vs. 原始 DeepFM | **+0.00932** | **+0.00430** | **+0.00222** |
| GBDT 换片 vs. 简单去重（相近预测代价） | −0.00170 | **+0.00238** | **+0.00109** |
| 可微多样性微调 vs. 等步数 BCE | **+0.00185** | −0.00023 | −0.00018 |

固定预算 GBDT 相对原榜的长看类别数提高约 **1.26%**，1.5% 预测预算**零违例**。全量请求计入原榜回退后，NDCG@3 增量为 **+0.00113**。最强简单去重规则获得更高的类别增量，预先设定的类别优越性检验未通过。结果基于原曝光反馈的离线重放。[逐方法汇总](results/holdout_comparison.csv) · [分种子结果和用户配对区间](results/holdout.json)

## 快速演示

使用 Python 3.11 或 3.12，从仓库根目录运行。示例用模拟数据训练两个小型 GBDT，分别展示换片和预算不足回退。输出包含原榜、新榜、预计变化和每种换法的预测收益损失。

~~~bash
python -m pip install -r requirements.txt
python -m recflow demo
~~~

真实请求实验可在获取数据后复跑。原实验的本地 CPU 单并发混合请求 P95 为 **4.42 ms**，计时包括 JSON、特征查找、精排、重排及解释。[压测结果](results/latency.json) · [实验复跑指南](docs/reproduce.md)

## 代码结构

~~~text
recflow/
├── data/          数据审计、按时间切分、留出数据准备
├── features/      ID 编码、历史记录与率特征
├── models/        DeepFM / DIN、软 Top-k、GBDT、CPU 推理
├── rerank/        单次换片、置信门槛、预算规则、MMR
├── evaluation/    候选与指标校验、事后上限、留出回放
├── experiments/   精排训练、滚动样本外评分、DDT 对照与冻结
└── serving/       换片演示、真实请求解释与计时
configs/           时间协议、训练和验证配置
results/           聚合指标与实测延迟
~~~

| 想看什么 | 代码 |
| --- | --- |
| 精排模型与校准 | [模型定义](recflow/models/rankers.py) · [训练入口](recflow/experiments/train_ranker.py) |
| 软 Top-k 奖励和公平微调 | [多样性目标](recflow/models/soft_topk.py) · [BCE/DDT 对照](recflow/experiments/train_arms.py) |
| 每次为什么换或不换 | [GBDT](recflow/models/swap_heads.py) · [预算与决策](recflow/rerank/swap.py) |
| 统一候选上的对照与消融 | [重排基线](recflow/rerank/baselines.py) · [验证选择](recflow/experiments/validate_strategies.py) · [留出评测](recflow/evaluation/holdout.py) |

数据来自 [RecFlow（ICLR 2025）](https://github.com/RecFlow-ICLR/RecFlow)。训练对照参考 [Gradient-Based Diversity Optimization with Differentiable Top-k Objective（ICLR 2026）](https://openreview.net/forum?id=cuzWopwoZG)。可微排序使用 [torchsort](https://github.com/teddykoker/torchsort)。
