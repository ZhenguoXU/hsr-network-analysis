# 从高铁停站表识别网络社区与关键城市

[![CPU checks](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml/badge.svg)](https://github.com/chrisxu003/hsr-network-analysis/actions/workflows/test.yml)　[停站表示例](examples/stops.csv) · [运行指南](QUICKSTART.md) · [实验协议](REPRODUCE.md)

*High-speed rail networks · Community detection and node removal*

同样是高铁枢纽，哪些城市一旦退出网络，会使其他城市之间失去连接？这个项目用高铁停站记录构建城市图，识别联系紧密的城市社区，并估计每座城市退出网络后会造成多大的连通性损失。

## 六座城市就能看清的差别

[示例数据](examples/stops.csv)有四趟车。S1 依次停靠 A、B、C，因此增加 A–B 和 B–C 两条边。A–C 来自另一趟车 S2。建图时只连接同一车次相邻停靠的不同城市，重复区间合并，并记录途经车次。

```mermaid
flowchart LR
    A((A)) --- B((B))
    A --- C((C))
    B --- C
    C --- D((D))
    D --- E((E))
    D --- F((F))
    E --- F
    classDef joint fill:#fef3c7,stroke:#b45309,color:#78350f
    class C,D joint
```

假设移除 C。留下的五座城市原来有 10 对互通，移除后 A、B 与 D、E、F 之间的 6 对失去连接，C 的影响值就是 **6 / 10 = 0.6**。移除 A 时，剩余城市仍然互通，影响值为 0。

分母只统计移除前已连通、且两端都保留下来的城市对。这样可以排除“所有以 C 为终点的路径自然消失”带来的影响。实现中先找出[割点](src/hsr_network/study.py)，只对割点实际执行删点和连通分量计算。

### 自己验证这个例子

在仓库根目录的 Python 3.11 虚拟环境中安装 CPU 依赖。

```bash
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e ".[dev]"
```

```python
import csv
from hsr_network.network import build_graph
from hsr_network.study import loss_of_connectivity

with open("examples/stops.csv", encoding="utf-8") as f:
    graph = build_graph(csv.DictReader(f))
print(loss_of_connectivity(graph))
```

输出为 `{'A': 0.0, 'B': 0.0, 'C': 0.6, 'D': 0.6, 'E': 0.0, 'F': 0.0}`。这一步只用图算法就能得到精确标签。

## 已经能计算影响值，为什么还训练 GCN？

图算法负责生成可核对的答案。模型实验检验的是，给定完整网络结构和部分城市的标签，能否估计其余城市的影响。另一项实验则检验结构相近的城市能否形成连接更紧密的社区。

两项任务都从介数中心性、接近中心性、度中心性和局部聚类系数出发，分别训练两套参数。

- **社区划分**　[两层 GCN](src/hsr_network/communities.py) 将相邻城市的特征纳入表示。训练时，先把表示转换为软分配，再降低非相邻城市对在总相似度中的占比。推理时在节点表示上运行 K-means，并与直接对四项原始特征聚类的结果比较。两组使用相同的聚类数和随机种子。
- **影响估计**　[ImpactGCN](src/hsr_network/study.py) 为每座城市输出一个 0 到 1 之间的标量。训练损失只计算有标签的城市。测试时分别检验估计值的绝对误差，以及影响最大的城市能否排在前十。

## 在 149 座城市上，哪项任务更有把握？

按原表顺序保留前 80 个车次的全部停站，得到 266 条无向边。每次随机留出 37 座城市的影响标签，训练 80 轮。下表为种子 7、19、42 的均值 ± 总体标准差。

| 任务 | GCN | 对照 |
| --- | ---: | --- |
| 三个社区的模块度 ↑ | 0.4344 ± 0.0119 | 原始特征聚类 0.1483 ± 0.0045 |
| 影响估计 MAE ↓ | 0.0810 ± 0.0034 | 训练集均值 0.0883 ± 0.0054 |
| 影响排序 NDCG@10 ↑ | 0.3227 ± 0.1639 | 按度排序 0.2978 ± 0.0718 |

社区划分的差异最清楚。影响排序的平均收益较小，三个留出集分别只有 12、16、9 个非零标签，排名随划分波动较大。图中没有客流、班次权重或换乘时间，影响值仅描述城市间能否连通。公开版使用的删点指标与早期研究中的矩阵伪逆指标不同。

**排序改善是否稳定？** 按种子 7、19、42 展开，GCN 的前十名排序得分分别为 0.2020、0.2118 和 0.5544，按度排序分别为 0.2653、0.3973 和 0.2307。平均排序得分的提高来自第三次划分。影响值的平均绝对误差则在三次划分中都低于训练集均值对照。两项指标对应不同的应用，估计影响大小与选出前十座城市要分开评价。

[六城例子的独立核算](tests/test_city_pairs.py)逐一删除城市，枚举其余城市对的可达性，并与基于割点的算法比较。测试还覆盖原本就不连通的图，分母只包含删除前相互可达的幸存城市对。

[逐种子结果](benchmarks/case.json) · [输入字段与真实数据命令](REPRODUCE.md) · [删点测试](tests/test_disruption.py)

## 运行两项任务

下面的短训练使用内置线路，构建的图与六城例子不同。真实停站表未随仓库分发。每次训练使用新的输出目录。

```bash
python -m pytest -q
python -m hsr_network.research --epochs 4 --seeds 7 19 42 --out outputs/reference
python -m hsr_network.research --out outputs/reference --verify
```

在 `outputs/reference/report.json` 中，每个种子的 `evaluation.partitions` 对应两种社区划分，同级字段 `test_indices` 给出留出城市在 `nodes` 中的位置。将 `impact_predicted` 和 `impact_observed` 按位置配对即可逐城核对。复验命令会重新加载权重，加上 `--reference benchmarks/reference.json` 还可比较[内置算例的数值记录](benchmarks/reference.json)。

**相关论文**

Xu, Z., Li, J., Moulitsas, I., Niu, F. *Analysis of China’s High-Speed Railway Network Using Complex Network Theory and Graph Convolutional Networks*. Big Data and Cognitive Computing, 2025, 9(4), 101.
