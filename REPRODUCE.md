# 城市网络结构诊断

[返回首页](README.md) · [基础操作](QUICKSTART.md) · [训练与评估源码](src/hsr_network/study.py)

## 1. 准备数据

CSV 或 Excel 活动工作表。必填 `train` 与 `city`，也可用 `id_EN` 推断城市。每个服务标识须唯一，按站序排列。车次的首次出现顺序决定子集，`--limit-services 0` 使用全部记录。原停站表未随项目分发，外部读者可用内置线路重跑同一流程。

取输入表中最先出现的 80 个车次，每个车次保留所有停站，共 149 座城市、266 条城际边。

## 2. 在仓库根目录运行

按首页安装依赖。`--out` 必须指向新目录。若只需要验证安装与训练链路，直接运行首页的内置算例即可。

```bash
python -m hsr_network.research --limit-services 80 --input data/stops.xlsx --epochs 80 --seeds 7 19 42 --out outputs/case
python -m hsr_network.research --out outputs/case --input data/stops.xlsx --verify
```

训练时传入的数据文件必须在复验时原样提供。若文件与本仓库中记录的输入逐字节相同，可在第二条命令末尾加 `--reference benchmarks/case.json`。压缩头或 Excel 元数据改变也会影响输入指纹。自备等价数据可以使用自己的报告和检查点复验。

## 3. 训练与评估协议

1. 按车次聚合后构建无向图，计算度、介数、接近中心性及聚类系数。输出基础统计和未归一化的富人俱乐部系数。系数随阈值变化本身不足以证明富人俱乐部效应。
2. 两层 GCN 用成对相似度损失训练，K-means 对最终节点表示分组。对照组使用同样的聚类数与随机种子，直接对四项结构特征聚类。用模块度比较划分质量。
3. 逐一移除城市，计算原本连通的剩余城市对中有多大比例失去连通性。分母排除所有涉及被移除城市的配对。只对割点进行实际删除，其余得分为零。
4. 从同一张图随机留出约四分之一城市。第二个 GCN 只用训练节点的影响标签进行标量回归，和训练节点均值、度排序分别比较。全图结构对模型可见。该设计测量已知网络上的标签估计能力。

## 4. 读取结果

| 文件 | 内容 |
| --- | --- |
| `outputs/case/report.json` | 配置、版本、输入指纹、训练历史、逐种子指标、汇总统计与权重校验值 |
| `outputs/case/seed-7.pt` 等 | 用于恢复评估状态的检查点，未包含优化器续训进度 |
| [benchmarks/case.json](benchmarks/case.json) | 本次实际数据的配置与逐种子指标 |
| [benchmarks/reference.json](benchmarks/reference.json) | 无外部输入文件的四轮数值基准 |

`--verify` 从本地报告读取配置，不重新训练。在 CPU 上以单线程和固定种子重建数据，校验权重文件的 SHA-256，然后逐字段比较重新计算出的评估结果。只加载本机生成或已确认可信的检查点。

`--reference` 还会检查每个种子的指标和汇总值。浮点数使用相对容差 `1e-5` 和绝对容差 `1e-6`。不同硬件、数学库或排序并列处理可能导致偏差。单次权重复验通过只证明本地评估可重放。独立重训后再通过数值基准，才能确认当前环境复现了对应结果。

## 5. 检查代码

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

[持续集成](.github/workflows/test.yml) 在 Linux CPU 上执行上述检查、单模型示例和两种子短训练，并在独立进程中验证权重。持续集成不需要访问实际研究数据。
