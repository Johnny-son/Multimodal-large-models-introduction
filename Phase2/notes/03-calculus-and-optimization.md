# 03 微积分与优化：模型如何从错误中学习

配套实践：[Lab 03：导数、链式法则与梯度下降](../labs/03_gradient_descent.ipynb)

训练神经网络的核心循环是：前向计算预测，损失衡量错误，反向传播计算每个参数
对错误的影响，再由优化器更新参数。

## 1. 导数：局部变化率

函数 $y=f(x)$ 在一点的导数描述 $x$ 微小变化时 $y$ 如何变化：

$$f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}$$

若 $f'(x)>0$，在该点附近增大 $x$ 通常使 $f$ 增大；若小于 0，则使其减小。
导数绝对值越大，函数局部越陡。

例如 $f(x)=x^2$，导数为 $2x$。在 $x=3$ 处导数为 6，若 $x$ 增加 0.01，
$f$ 大约增加 $6\times0.01=0.06$。

```python
def f(x):
    return x ** 2

x = 3.0
h = 1e-5
numerical_grad = (f(x + h) - f(x - h)) / (2 * h)
print(numerical_grad)  # 接近 6
```

数值梯度适合检查实现，不适合训练大模型，因为每个参数都需要额外前向计算。

## 2. 偏导数和梯度

多变量函数 $f(x_1,\ldots,x_D)$ 对某一个变量的偏导数，是固定其他变量后考察
该变量的变化率。全部偏导数组成梯度：

$$\nabla f=\left[\frac{\partial f}{\partial x_1},\ldots,
\frac{\partial f}{\partial x_D}\right]$$

梯度指向函数增长最快方向，负梯度指向局部下降最快方向。

例如 $f(x,y)=x^2+2y^2$：

$$\nabla f=[2x,4y]$$

在 $(1,1)$ 处梯度是 $(2,4)$，负梯度方向是 $(-2,-4)$。

## 3. 链式法则

模型通常是函数复合。若 $z=f(y)$，$y=g(x)$，则：

$$\frac{dz}{dx}=\frac{dz}{dy}\frac{dy}{dx}$$

例：$y=wx+b$，$L=(y-t)^2$：

$$\frac{\partial L}{\partial y}=2(y-t),\quad
\frac{\partial y}{\partial w}=x$$

所以：

$$\frac{\partial L}{\partial w}=2(y-t)x$$

这句话可以读作：“参数 $w$ 先影响输出 $y$，输出再影响损失 $L$；将沿途的
局部影响相乘，得到 $w$ 对最终损失的影响。”

## 4. 计算图与反向传播

前向传播把计算拆成节点并保存必要的中间结果。反向传播从损失开始，按照计算图
反方向反复应用链式法则。

以 $x=2,w=3,b=1,t=10$ 为例：

1. $y=wx+b=7$；
2. $L=(y-t)^2=9$；
3. $\partial L/\partial y=2(7-10)=-6$；
4. $\partial y/\partial w=x=2$；
5. $\partial L/\partial w=-6\times2=-12$。

增加 $w$ 会降低损失，因此梯度为负。梯度下降更新时减去负数，$w$ 会增大。

```python
import torch

x = torch.tensor(2.0)
t = torch.tensor(10.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

y = w * x + b
loss = (y - t) ** 2
loss.backward()

print(loss.item())  # 9.0
print(w.grad.item())  # -12.0
print(b.grad.item())  # -6.0
```

`requires_grad=True` 表示需要追踪与该张量相关的运算。`backward()` 把梯度累加
到 `.grad`，因此每轮训练前需要清空梯度。

## 5. 梯度下降

设参数为 $\theta$，学习率为 $\eta$：

$$\theta_{t+1}=\theta_t-\eta\nabla_\theta\mathcal{L}(\theta_t)$$

学习率控制每步大小：

- 太大：越过最优区域，损失震荡甚至发散；
- 太小：训练稳定但非常慢，也可能在有限训练时间内学不充分；
- 合适：损失总体下降，验证性能逐步改善。

### Batch、SGD 与 mini-batch

- Batch Gradient Descent：每次用全部训练数据，准确但慢；
- Stochastic Gradient Descent：每次用一个样本，噪声大；
- Mini-batch：每次用一小批样本，是深度学习中的主流折中。

通常所说 PyTorch 的 `SGD` 优化器，实际也是配合 mini-batch 使用。

## 6. 常见优化器

### SGD

直接沿 mini-batch 梯度更新。简单、内存开销小，视觉模型中常有良好泛化。

### Momentum

累计历史更新方向，减少来回震荡并加速稳定方向：

$$v_t=\beta v_{t-1}+g_t,\quad \theta_{t+1}=\theta_t-\eta v_t$$

### Adam

同时估计梯度的一阶矩和二阶矩，为不同参数自适应调整步长。通常较容易快速得到
可用结果，但仍需要调学习率和权重衰减。

```python
model = torch.nn.Linear(10, 2)
sgd = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
adam = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
```

不存在所有任务都最好的优化器。公平比较时要分别使用合理超参数，而不是只替换
优化器名称。

## 7. 正则化

正则化限制模型过度适应训练数据。

### L2 正则化

$$\mathcal{L}_{total}=\mathcal{L}_{data}+\lambda\|\theta\|_2^2$$

它倾向让参数整体较小。优化器中的 `weight_decay` 与 L2 正则化密切相关，但在
Adam 等自适应优化器中实现细节并不总完全等价；`AdamW` 显式解耦了权重衰减。

### L1 正则化

$$\mathcal{L}_{total}=\mathcal{L}_{data}+\lambda\|\theta\|_1$$

它更倾向产生稀疏参数。深度学习入门实验更常见权重衰减、数据增强和 Dropout。

## 8. 学习率调度

训练早期用较大学习率快速移动，后期减小学习率精细收敛。常见调度：Step、
Cosine Annealing、ReduceLROnPlateau 和带 warmup 的调度。

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=100
)

for epoch in range(100):
    # train_one_epoch(...)
    scheduler.step()
```

必须明确调度器是每个 batch 调用还是每个 epoch 调用，不同调度器约定不同。

## 9. 梯度消失与梯度爆炸

深层网络反向传播会连乘很多局部导数：

- 多个小于 1 的因子使梯度趋近 0，前层几乎学不到；
- 多个大于 1 的因子使梯度急剧增大，训练不稳定。

合适初始化、ReLU、归一化、残差连接和梯度裁剪都可缓解部分问题。

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

梯度裁剪不是修复所有训练问题的万能方法。若损失实现或输入尺度错误，应先找根因。

## 10. 一个最小训练循环

```python
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
criterion = torch.nn.MSELoss()

x = torch.linspace(-1, 1, 100).unsqueeze(1)
y = 3 * x + 2 + 0.1 * torch.randn_like(x)

for step in range(200):
    prediction = model(x)             # 1. 前向传播
    loss = criterion(prediction, y)   # 2. 计算损失
    optimizer.zero_grad()             # 3. 清除旧梯度
    loss.backward()                   # 4. 反向传播
    optimizer.step()                  # 5. 更新参数

print(model.weight.item(), model.bias.item())  # 接近 3 和 2
```

通常将 `zero_grad()` 放在前向前或反向前都可以，关键是每次反向前清除不需要累积
的旧梯度。

## 常见误区

1. 把反向传播和梯度下降当成同一件事；前者计算梯度，后者使用梯度更新参数；
2. 忘记 `zero_grad()`，导致梯度意外累加；
3. 认为损失每一步都必须下降；mini-batch 梯度含噪声；
4. 看到训练不稳就盲目换优化器，而不检查数据、损失和学习率；
5. 在验证阶段调用 `backward()` 或更新参数；
6. 误以为梯度为 0 一定到达全局最优，也可能是局部极值或鞍点。

## 自测题

1. 反向传播的数学基础是什么？
2. `loss.backward()` 和 `optimizer.step()` 各做什么？
3. 为什么 `.grad` 默认累加？训练循环应如何处理？
4. 学习率过大和过小分别可能出现什么训练曲线？
5. mini-batch 梯度与全数据梯度有何关系？

完成后应能不看资料写出“前向 → 损失 → 清梯度 → 反向 → 更新”的五步循环，
并解释顺序。
