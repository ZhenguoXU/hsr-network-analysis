# High-speed rail network analysis

把按车次排列的停站记录转换成城市网络，用图卷积学习城市表示，再观察哪些城市具有相似的连接结构。

Build city graphs from train stops and explore structural communities with a GCN.

[![CPU checks](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml)

## 快速运行

在仓库根目录使用 Python 3.11 虚拟环境。以下命令安装 CPU 版 PyTorch，运行示例并执行测试。无需下载研究数据或预训练权重。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m hsr_network --input examples/stops.csv --clusters 2 --epochs 10
python -m pytest -q
```

## 从停站表到城市网络

[示例 CSV](examples/stops.csv) 每行有 `train` 和 `city` 两列。一趟车必须使用唯一标识，同一车次内的行序就是停站顺序。两趟车的记录可以交错出现。输入缺少 `city` 时，程序还支持从 `id_EN` 去掉常见的拼音车站后缀。存在歧义的站名请先做城市映射。

1. [建图](src/hsr_network/network.py) 先按车次分组。相邻两站位于不同城市时连一条无向边，多趟列车经过同一区间只保留一条边。图中保留途经车次集合。
2. [表示学习](src/hsr_network/communities.py) 以度中心性、介数中心性、接近中心性和局部聚类系数作为节点特征。两层 GCN 通过成对相似度损失学习表示，最后用 K-means 聚类。
3. 输出 JSON 列出城市数、连接数、连通分量、平均度、平均聚类系数、传递性、平均最短路径和各城市的社区标签。图不连通时平均最短路径为 `null`。

示例 CSV 包含 6 座城市和 7 条不同的城际边。省略 `--input` 可运行另一张内置图。`--seed` 控制初始化与聚类，默认取 42。

## 解释范围

图描述班次可达关系。班次频率、客流量和换乘成本均未用作权重。成对损失度量分配相似度落在非边上的比例，包含对角线，内存开销随城市数平方增长。社区编号仅用于区分聚类。

## 相关论文

Xu, Z., Li, J., Moulitsas, I., Niu, F. *Analysis of China’s High-Speed Railway Network Using Complex Network Theory and Graph Convolutional Networks*. Big Data and Cognitive Computing, 2025, 9(4), 101.

这里提供城市建图和社区识别的可运行实现。示例采用合成停站记录，原始时刻表和论文图表未随代码分发。
