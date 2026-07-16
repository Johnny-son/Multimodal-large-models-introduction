# Phase 2 机器学习与深度学习复习笔记

目标不是记住所有公式，而是建立一条完整因果链：**数据如何表示 → 模型如何计算 → 损失如何衡量错误
→ 梯度如何更新参数 → 如何判断模型真的有效**。

## 学习顺序

| 顺序 | 知识笔记 | 对应实验 | 学完后应能回答 |
|---|---|---|---|
| 1 | [线性代数](01-linear-algebra.md) | [Lab 01](../labs/01_linear_algebra.ipynb) | 一个 batch 经过线性层时，各矩阵维度是什么？ |
| 2 | [概率与统计](02-probability-and-statistics.md) | [Lab 02](../labs/02_probability_softmax.ipynb) | softmax 为什么可以表示类别概率？ |
| 3 | [微积分与优化](03-calculus-and-optimization.md) | [Lab 03](../labs/03_gradient_descent.ipynb) | 反向传播和梯度下降分别在做什么？ |
| 4 | [机器学习基本概念](04-machine-learning-concepts.md) | [Lab 04](../labs/04_logistic_regression.ipynb) | 监督、自监督和无监督学习有何区别？ |
| 5 | [泛化与评估](05-generalization-and-metrics.md) | [Lab 05](../labs/05_metrics_and_generalization.ipynb) | 验证集为何不能替代测试集？F1 何时比准确率合适？ |
| 6 | [神经网络基础](06-neural-networks.md) | [Lab 06](../labs/06_autograd_and_mlp.ipynb) | 非线性激活为什么不可缺少？ |
| 7 | [CNN 与归一化](07-cnn-and-normalization.md) | [Lab 07](../labs/07_cnn_feature_maps.ipynb) | 卷积为何适合图像？BatchNorm 训练和推理有何不同？ |
| 8 | [PyTorch 完整流程](08-pytorch-workflow.md) | [Lab 08](../labs/08_cifar10_workflow.ipynb) | 如何完成训练、验证、保存和推理？ |
| 9 | [复习与实验准入清单](09-review-checklist.md) | 汇总前 8 个 Lab | 是否具备开展正式 CIFAR-10 实验的条件？ |

## 符号约定

- $N$：样本数或 batch size；
- $D$：输入特征数；
- $C$：类别数；
- $x \in \mathbb{R}^D$：一个输入样本；
- $X \in \mathbb{R}^{N\times D}$：一批输入；
- $y$：真实标签；
- $\hat y$：模型预测；
- $\theta$：模型全部可训练参数；
- $\mathcal{L}$：损失函数。
