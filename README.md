# High-speed rail network analysis

[![CPU checks](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml)

同一张高铁网络上，比较 GCN 与原始结构特征的社区划分，并在留出的城市上检验节点影响估计。

Build city graphs from train stops and explore structural communities with a GCN.

[核心模型](src/hsr_network/communities.py) · [实验实现](src/hsr_network/study.py) · [复验指南](REPRODUCE.md) · [基础示例](QUICKSTART.md) · [关键测试](tests/test_disruption.py)

## 从停站表识别城市社区与关键节点

**铁路停站表**

取输入表中最先出现的 80 个车次，每个车次保留所有停站，共 149 座城市、266 条城际边。下表是当前实现的独立实验结果，训练 80 轮，使用 7、19、42 三个种子。数值为跨种子均值和总体标准差。

| 指标 | 均值 | 标准差 |
| --- | ---: | ---: |
| GCN 社区模块度 | 0.4344 | 0.0119 |
| 原始特征模块度 | 0.1483 | 0.0045 |
| 留出城市影响 MAE | 0.0810 | 0.0034 |
| 均值基线 MAE | 0.0883 | 0.0054 |
| 影响排序 NDCG | 0.3227 | 0.1639 |
| 度排序 NDCG | 0.2978 | 0.0718 |

本次样本上 GCN 划分的模块度更高，节点影响估计与均值基线的差距较小。影响标签按删点后可达性重新定义，与旧脚本的矩阵伪逆指标不同。排序取前十名或全部留出节点中较小者。若留出集影响全为零，排序分数记为零并同时报告非零目标数。

[查看逐种子记录](benchmarks/case.json) · [数据要求与评估口径](REPRODUCE.md)

## 从安装到复验

在仓库根目录使用干净的 Python 3.11 虚拟环境。以下命令使用内置的城市线路，无需下载研究数据。四轮短训练用于检查数值可复现性。上表的实际数据实验另见[完整命令](REPRODUCE.md)。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
python -m pytest -q
python -m hsr_network.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m hsr_network.research --out outputs/reference --verify
```

训练保存每个种子的模型与 `report.json`。最后一条命令在新进程中加载检查点，重新计算评估结果，发生偏差时以非零状态退出。要与已提交的[数值基准](benchmarks/reference.json)核对，可在最后一条命令末尾加 `--reference benchmarks/reference.json`。

## 研究范围

此处记录本仓库的评估协议和本次 CPU 实验。原始研究数据、历史权重与整套论文对照实验未随仓库分发。

## 相关研究

Xu, Z., Li, J., Moulitsas, I., Niu, F. *Analysis of China’s High-Speed Railway Network Using Complex Network Theory and Graph Convolutional Networks*. Big Data and Cognitive Computing, 2025, 9(4), 101.
