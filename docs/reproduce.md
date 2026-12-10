# 复跑 RecFlow 曝光实验

从仓库根目录运行。真实数据实验读取发布的 `long_view` 标签，候选按同一请求的已曝光视频构造。每个目标日只使用 D−2 及更早日志中最近 20 个事件，当前反馈与特征分文件保存。原归档和生成文件保存在 Git 忽略的 `data/`、`runs/`。

## 环境

CPU 演示直接安装 `requirements.txt`。完整 GPU 实验建议在 Linux x86-64 或 WSL Ubuntu 的 Python 3.11 环境运行。准备依赖后，核对 PyTorch 能识别 CUDA。

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-deps 'https://github.com/teddykoker/torchsort/releases/download/v0.1.10/torchsort-0.1.10+pt25cu121-cp311-cp311-linux_x86_64.whl'
python -c "import torch; assert torch.cuda.is_available()"
python -m recflow --help
~~~

显卡推理、精排和 DDT 的原实验在 RTX 4060 Laptop 上执行。为数据归档、解压和缓存预留本地磁盘空间。

## 下载与切分

从 [RecFlow 数据项目](https://github.com/RecFlow-ICLR/RecFlow) 获取曝光归档 `realshow.tar.gz`，放到 `data/recflow/`。也可使用仓库的下载入口从 Hugging Face 获取相同归档并检查 SHA-256。其他 RecFlow 文件无需下载。

~~~bash
python -m recflow download data/recflow
python -m recflow audit --archive data/recflow/realshow.tar.gz \
  --input data/recflow/development_realshow --extract --out runs/exposure_audit/data_audit.json
python -m recflow split
python -m recflow check-protocol
python -m recflow encode --fraction 0.25 --out runs/features
~~~

归档 SHA-256 为 `dcdabb81bcb62ab91123582baf53d19c19f4b533434e2ce4f8ca9edab488d276`。RecFlow 论文声明数据集采用 CC BY-NC-SA 4.0。审计读取截至 2 月 17 日的候选与反馈质量统计。开发切分只写入 2 月 11 日及以前。模型训练、校准、验证分别按 [协议文件](../configs/protocol.json) 的截止条件读取反馈。

## 精排训练与策略验证

~~~bash
python -m recflow train-ranker --cache runs/features --out runs/rankers \
  --models deepfm --epochs 3 --seeds 42 43 44 --device cuda
python -m recflow oracle --out runs/oracle
python -m recflow sample-ddt --cache runs/features --out runs/ddt_batches.npz
python -m recflow train-strategies run --out runs/strategy_training --device cuda
python -m recflow validate --out runs/strategy_validation
python -m recflow check-strategies runs/strategy_validation
~~~

选择精排的开发对照可以在新输出目录将 `--models` 改为 `logistic mlp deepfm din interest interest_equal din_no_history`。两个 GBDT 头使用分时间折输出的精排分数训练。DDT 和 BCE 固定各运行 120 次更新。策略训练失败后可以按原参数增加 `--resume` 核对并复用已完整产出的阶段。

## 冻结与最终评分

~~~bash
python -m recflow freeze --out runs/holdout/freeze.json
python -m recflow prepare-holdout --freeze runs/holdout/freeze.json --out runs/holdout/cache
python -m recflow score-holdout --freeze runs/holdout/freeze.json \
  --cache runs/holdout/cache/manifest.json --out runs/holdout/scores
python -m recflow evaluate-holdout --freeze runs/holdout/freeze.json \
  --cache runs/holdout/cache/manifest.json --scores runs/holdout/scores/manifest.json --out runs/holdout/eval
~~~

GPU 打分入口只读特征。评分阶段按日和候选索引与留出反馈对齐。NDCG 只统计有正例的请求，主结果在用户内先平均、再对用户等权。配对区间重采样用户 5,000 次，三个种子共用抽样单位。

## 真实请求回放

~~~bash
python -m recflow portable export
python -m recflow portable verify
python -m recflow replay --freeze runs/holdout/freeze.json --benchmark runs/demo
~~~

`runs/demo/examples.json` 保存换片、收益门槛回退和预算回退示例。用其中的请求 ID 运行 `python -m recflow replay --freeze runs/holdout/freeze.json --request ID` 可以查看单条榜单。计时使用预加载的模型和本地特征缓存。

## 公开结果

`results/` 收录原实验的聚合证据。模型权重、真实曝光、逐用户指标和单条请求明细由复跑生成。原实验的验证与留出结果来自同一套实验协议，公开版的文件名和代码指纹按仓库布局重新生成。
