# Phase 2 Jupyter Labs

这里的 Notebook 与 [`notes/`](../notes/README.md) 知识章节一一对应。建议先读一章笔记，再完成对应 Lab；不要只按顺序运行代码，应先预测结果、修改变量并写下结论。

## 实验指导

| Lab | 对应知识 | 核心实验 | 完成标准 |
|---|---|---|---|
| [01](01_linear_algebra.ipynb) | 线性代数 | 内积、矩阵乘法、广播、NCHW | 能在运行前写出每一步 shape |
| [02](02_probability_softmax.ipynb) | 概率统计 | 抽样、softmax、交叉熵 | 能解释真实类概率和 loss 的关系 |
| [03](03_gradient_descent.ipynb) | 微积分与优化 | 数值梯度、autograd、学习率 | 能区分反向传播与参数更新 |
| [04](04_logistic_regression.ipynb) | 机器学习概念 | 从零逻辑回归、决策边界、XOR | 能解释线性模型能力边界 |
| [05](05_metrics_and_generalization.ipynb) | 泛化与评估 | 混淆矩阵、阈值、过拟合、泄漏 | 能按任务选择指标并识别泄漏 |
| [06](06_autograd_and_mlp.ipynb) | 神经网络 | 激活函数、MLP、Dropout、小数据过拟合 | 能正确匹配输出、标签和损失 |
| [07](07_cnn_feature_maps.ipynb) | CNN | 边缘核、逐层形状、BatchNorm | 能计算卷积形状和参数量 |
| [08](08_cifar10_workflow.ipynb) | PyTorch 流程 | CIFAR-10 最小训练闭环 | 能保存日志、曲线和最佳模型 |

## 使用一次性 Docker 环境

这种方式不会向 macOS 的系统 Python 安装任何包。只有 Docker 镜像包含 Jupyter、
NumPy、PyTorch 等依赖；`Phase2` 目录会挂载到容器的 `/workspace`，所以对 notes、
Notebook 和实验输出的修改仍会保存在本机仓库。

在终端执行：

```bash
cd /Users/qx/TeleAI/repo/Phase2
docker compose up --build
```

第一次构建需要下载基础镜像和 Python 依赖，之后启动会快很多。日志出现 Jupyter
地址后，在浏览器打开：

```text
http://127.0.0.1:8888/lab?token=phase2-local
```

结束时在终端按 `Ctrl+C`，然后删除容器：

```bash
docker compose down
```

完成全部实验后，如需同时删除本项目构建的镜像和匿名数据卷：

```bash
docker compose down --rmi local --volumes --remove-orphans
```

这不会删除仓库中的 notes、labs、`data/` 或 `outputs/`，因为它们位于本机挂载目录。
如需释放 CIFAR-10 数据和实验输出占用的磁盘空间，应先确认不再需要，再手动删除
`Phase2/data/` 和 `Phase2/outputs/`。

默认 token 仅用于绑定在本机回环地址上的学习环境。也可以在启动前设置自己的 token：

```bash
JUPYTER_TOKEN='your-private-token' docker compose up --build
```

> macOS 上的 Docker Linux 容器不能使用 Apple MPS。容器中的 PyTorch 使用 CPU，
> 但足够运行当前 8 个小实验。以后在 NVIDIA 服务器上可再切换为 CUDA 镜像。



## 建议使用方式

每个实验都执行以下循环：

1. 阅读目标和相关 notes；
2. 在运行代码前预测输出；
3. 逐单元运行并解释图表；
4. 修改至少一个变量；
5. 完成末尾练习；
6. 在 Notebook 末尾新增“我的总结”Markdown 单元；
7. 最后执行 `Restart Kernel and Run All Cells`，确认无隐藏状态。

Notebook 用于学习和探索。正式 CIFAR-10 对比实验应在流程跑通后整理到 `src/`，
使用命令行、配置文件和独立输出目录运行，避免实验结果依赖 Notebook 执行顺序。

## 本机运行规模

默认 Lab 只使用小数据或 CIFAR-10 子集，适合 16GB MacBook Air。Lab 08 首次运行
会下载数据；默认 `num_workers=0` 以减少 Jupyter 多进程问题。遇到内存压力时先
降低 `batch_size`。Docker 环境固定使用 CPU；本地 venv 才可能使用 MPS。
