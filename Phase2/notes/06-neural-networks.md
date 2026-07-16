# 06 神经网络基础：从线性模型到可学习的非线性函数

配套实践：[Lab 06：PyTorch 自动微分与 MLP](../labs/06_autograd_and_mlp.ipynb)

神经网络是由可微模块组合而成的参数化函数。它并不是模拟每个生物细节，而是用
多层线性变换和非线性变换逐步学习表示。

## 1. 单个神经元和全连接层

一个神经元计算：

$$z=w^Tx+b,\qquad a=\phi(z)$$

$w$ 决定各输入的重要性，$b$ 平移决策边界，$\phi$ 是激活函数。多个神经元并行
构成全连接层：

$$Z=XW+b$$

对 `Linear(D, H)`，输入 `[N, D]`，输出 `[N, H]`。

```python
import torch
from torch import nn

x = torch.randn(32, 128)
layer = nn.Linear(128, 64)
y = layer(x)
print(y.shape)          # [32, 64]
print(layer.weight.shape)  # [64, 128]
```

## 2. 多层感知机（MLP）

```python
class MLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=256, classes=10):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, classes),
        )

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        return self.network(x)  # logits，不做 softmax
```

第一层组合原始特征，后续层组合已经学习到的中间特征。层数带来层级表示能力，但
网络更深不保证效果更好，还受数据量、优化和正则化影响。

## 3. 激活函数

### ReLU

$$\mathrm{ReLU}(x)=\max(0,x)$$

计算简单，正区间梯度稳定，是 CNN 常见默认选择。缺点是神经元长期落在负区间时
梯度为 0，可能形成“死亡 ReLU”。LeakyReLU 为负区间保留小斜率。

### Sigmoid

$$\sigma(x)=\frac1{1+e^{-x}}$$

输出范围 $(0,1)$，适合二分类或多标签输出概率。输入绝对值较大时梯度接近 0，
隐藏层中较少作为默认激活。

### Tanh

输出范围 $(-1,1)$ 且以 0 为中心，但同样会饱和。现代 Transformer 中还常见
GELU。

```python
x = torch.tensor([-2., -0.5, 0., 0.5, 2.])
print(torch.relu(x))
print(torch.sigmoid(x))
print(torch.tanh(x))
```

## 4. 输出层与损失必须匹配

### 互斥多分类

- 输出：`[N, C]` logits；
- 标签：`[N]`，整数类型，取值 `0..C-1`；
- 损失：`nn.CrossEntropyLoss()`；
- 不在模型里 softmax。

```python
logits = torch.randn(8, 10)
targets = torch.randint(0, 10, (8,))
loss = nn.CrossEntropyLoss()(logits, targets)
```

### 二分类或多标签分类

- 输出：二分类可 `[N]`，多标签 `[N, C]` logits；
- 标签：相同形状的浮点 0/1；
- 损失：`nn.BCEWithLogitsLoss()`；
- 不在模型里 sigmoid。

### 回归

- 输出：连续值；
- 常用 MSE、MAE 或 Huber loss；
- 通常不加分类激活。

`CrossEntropyLoss` 与 `BCEWithLogitsLoss` 中的 “with logits” 思路都在避免手动
概率变换导致的数值不稳定。

## 5. 参数初始化

如果所有神经元权重完全相同，它们会得到相同梯度，无法学习不同特征，因此需要
随机初始化。初始化尺度过大可能使激活和梯度爆炸，过小可能使信号逐层衰减。

常见方案：Xavier/Glorot 适合 tanh 一类激活，Kaiming/He 适合 ReLU。PyTorch
层通常已有合理默认初始化；除非有明确目的，不要随意全部改成同一个分布。

```python
layer = nn.Linear(128, 64)
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
nn.init.zeros_(layer.bias)
```

## 6. Dropout

训练时，Dropout 以概率 $p$ 随机将部分激活置零，并对保留激活缩放；推理时不再
随机丢弃。它减少神经元之间的过度共适应，是一种正则化手段。

```python
dropout = nn.Dropout(p=0.5)
x = torch.ones(10)
dropout.train()
print(dropout(x))  # 每次可能不同
dropout.eval()
print(dropout(x))  # 全为 1
```

这说明 `model.train()` 和 `model.eval()` 不只是风格差异，而会改变 Dropout 和
归一化层行为。

## 7. 模型容量与通用逼近

具有足够隐藏单元和合适非线性的网络能够逼近很广泛的连续函数，但该结论不代表：

- 一定能通过现有优化找到正确参数；
- 一定能从有限数据泛化；
- 一层巨大网络就是最好结构；
- 不需要领域先验。

CNN 把图像的局部性和平移结构作为先验，因此通常比把像素全部展平的 MLP 更高效。

## 8. 自动微分和梯度控制

```python
model = MLP()
x = torch.randn(4, 1, 28, 28)
target = torch.randint(0, 10, (4,))

logits = model(x)
loss = nn.CrossEntropyLoss()(logits, target)
loss.backward()

for name, parameter in model.named_parameters():
    print(name, parameter.shape, parameter.grad.norm().item())
```

推理时无需构建梯度图：

```python
model.eval()
with torch.inference_mode():
    logits = model(x)
    prediction = logits.argmax(dim=1)
```

`inference_mode()` 通常比 `no_grad()` 更严格且可能更高效；训练中的验证环节也可
使用它，只要不需要对输出求导。

## 9. 参数量计算

`Linear(D, H)` 参数量为 $D\times H+H$。例如 `Linear(784, 256)` 有
$784\times256+256=200960$ 个参数。

```python
model = MLP()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(trainable)
```

参数量影响内存和过拟合风险，但计算量还与输入尺寸、操作类型和激活保存有关。

## 10. 一个 batch 的完整形状

以 Fashion-MNIST 为例：

```text
images             [N, 1, 28, 28]
flatten            [N, 784]
Linear(784, 256)   [N, 256]
ReLU               [N, 256]
Linear(256, 10)    [N, 10] logits
targets             [N] int64
loss                [] scalar
```

训练前能写清这张形状表，很多错误会提前消失。

## 常见误区

1. 在每个全连接层之间不加激活；
2. 多分类模型最后主动 softmax 后再传给交叉熵；
3. 把多标签问题误当互斥多分类；
4. 验证前忘记 `model.eval()`；
5. 认为参数量越大效果必然越好；
6. 不检查标签 dtype 和形状。

## 自测题

1. 为什么多个线性层之间需要激活函数？
2. CIFAR-10 模型输出和标签分别应是什么形状？
3. `model.eval()` 会冻结参数吗？它主要改变哪些层的行为？
4. 二分类为何推荐 `BCEWithLogitsLoss` 而不是手动 sigmoid 后计算 BCE？
5. `Linear(100, 20)` 有多少可训练参数？

答案提示：`2020`；`eval()` 不修改 `requires_grad`，也不自动禁止梯度。
