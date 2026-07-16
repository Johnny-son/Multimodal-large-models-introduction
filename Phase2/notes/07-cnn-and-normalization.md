# 07 CNN 与归一化：如何利用图像结构

配套实践：[Lab 07：CNN 形状、特征图与归一化](../labs/07_cnn_feature_maps.ipynb)

图像相邻像素高度相关，同一种物体可能出现在不同位置。CNN 通过局部连接和权重
共享利用这些结构，比将所有像素展平后直接连接更高效。

## 1. 卷积的基本过程

卷积核在图像上滑动，每个位置对局部区域进行加权求和。深度学习框架中的
`Conv2d` 严格说通常实现互相关（不翻转卷积核），但习惯仍称卷积。

输入 `[N, C_in, H, W]`，权重 `[C_out, C_in, K_h, K_w]`，输出
`[N, C_out, H_out, W_out]`。每个输出通道都有一组覆盖全部输入通道的卷积核。

输出尺寸：

$$H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}+1\right\rfloor$$

$P$ 是 padding，$S$ 是 stride，$D$ 是 dilation。宽度同理。

```python
import torch
from torch import nn

x = torch.randn(32, 3, 32, 32)
conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
y = conv(x)
print(y.shape)          # [32, 16, 32, 32]
print(conv.weight.shape)  # [16, 3, 3, 3]
```

## 2. 局部连接和权重共享

若把 CIFAR-10 图像展平后连接到 256 个神经元，需要
$3\times32\times32\times256\approx78.6$ 万个权重。

`Conv2d(3, 16, 3)` 只有 $16\times3\times3\times3+16=448$ 个参数，且同一
卷积核在所有位置复用。这意味着模型在左上角学到的边缘检测器也可用于右下角。

卷积具有平移等变性：输入平移时，特征图相应平移。池化和全局平均可进一步提供
一定平移不变性，但现实中的边界、步幅等会使性质不是绝对的。

## 3. Padding、Stride 和感受野

- Padding：在边界补值；3×3 卷积配 `padding=1` 常保持空间尺寸；
- Stride：每次移动距离；`stride=2` 通常将高宽近似减半；
- Dilation：扩大核元素间距，在不大幅增加参数时扩大感受野；
- 感受野：某个高层特征所依赖的原图区域。

多层 3×3 卷积能逐步扩大感受野，并在层间加入更多非线性。深层特征不一定严格
对应“边缘→纹理→部件→物体”的固定顺序，但这种层级直觉很有帮助。

## 4. 池化与下采样

最大池化选择局部最大值，平均池化取局部均值。下采样减少计算并扩大后续特征的
有效感受野，但也会损失位置信息。现代架构也常用 stride 卷积完成下采样。

```python
pool = nn.MaxPool2d(kernel_size=2, stride=2)
print(pool(torch.randn(8, 16, 32, 32)).shape)  # [8, 16, 16, 16]
```

分类网络末端常用全局平均池化，把每个通道的空间维平均为一个数：

```python
gap = nn.AdaptiveAvgPool2d((1, 1))
x = gap(torch.randn(8, 64, 8, 8))
print(x.shape)  # [8, 64, 1, 1]
```

## 5. Batch Normalization

BatchNorm 对每个通道使用 mini-batch 统计量标准化，再学习缩放和平移：

$$\hat x=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat x+\beta$$

训练时使用当前 batch 统计并更新 running mean/variance；推理时使用累计统计。
因此：

- 训练时必须 `model.train()`；
- 验证/推理必须 `model.eval()`；
- batch 太小时统计不稳定，BatchNorm 效果可能变差。

BatchNorm 常使优化更稳定，允许更大学习率，并带来一定正则化效果。不要简单理解
为“只为把数据变成标准正态分布”。

## 6. 其他归一化

- LayerNorm：通常沿一个样本的特征维归一化，Transformer 常用；
- GroupNorm：将通道分组归一化，对小 batch 更稳定；
- InstanceNorm：常用于风格迁移等图像生成任务。

不同层的归一化轴和训练/推理行为不同。选用时先明确统计量在哪些轴上计算。

## 7. 一个适合 CIFAR-10 的小型 CNN

```python
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                # 32 -> 16

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                # 16 -> 8

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)                # [N, 128, 1, 1]
        x = torch.flatten(x, 1)             # [N, 128]
        return self.classifier(x)           # [N, 10]

model = SmallCNN()
dummy = torch.randn(4, 3, 32, 32)
print(model(dummy).shape)  # [4, 10]
```

## 8. 卷积参数量和计算量

普通卷积参数量：

$$C_{out}\times C_{in}\times K_h\times K_w+C_{out}$$

参数量与输入高宽无关，但计算量与输出空间尺寸相关。网络前部特征图大，即使通道数
较少也可能消耗大量计算和激活内存。

## 9. 数据增强

数据增强对训练样本施加保持标签语义的随机变换。例如 CIFAR-10 常用随机裁剪和
水平翻转：

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    ),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616),
    ),
])
```

验证和测试不能使用随机增强，否则同一个模型每次评估结果可能变化且任务定义被
改变。增强必须符合标签语义：数字识别中随意水平翻转可能改变含义；医学图像也需
结合成像方向判断。

## 10. ResNet 的核心直觉

普通深层网络直接学习 $H(x)$，残差块改为学习：

$$y=F(x)+x$$

恒等捷径为信息和梯度提供直接路径，使更深网络更容易优化。若形状不同，需要用
投影匹配。残差思想后来也广泛用于 Transformer 和多模态模型。

## 常见误区

1. 忘记 PyTorch 图像布局是 `[N,C,H,W]`；
2. 手算卷积输出时忽略 padding、stride 或 dilation；
3. 认为池化必不可少；
4. 训练和验证使用相同随机增强；
5. 验证时忘记 `eval()`，导致 BatchNorm 使用当前 batch 统计；
6. 数据增强改变了标签语义；
7. 只根据参数量判断运行速度。

## 自测题

1. 输入 `[32,3,32,32]` 经 `Conv2d(3,16,3,padding=1)` 后是什么形状？
2. 上述卷积有多少参数？
3. CNN 相比全连接层利用了图像的哪两种结构？
4. BatchNorm 在训练和推理时分别使用什么统计量？
5. 为什么验证集通常不能使用随机裁剪？

答案提示：输出 `[32,16,32,32]`；参数量 `16*3*3*3+16=448`。
