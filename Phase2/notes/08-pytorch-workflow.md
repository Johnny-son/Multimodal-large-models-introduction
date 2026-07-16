# 08 PyTorch 完整流程：训练、验证、测试与推理

配套实践：[Lab 08：CIFAR-10 最小训练闭环](../labs/08_cifar10_workflow.ipynb)

本章把前面的概念连接为完整工程闭环。示例以 CIFAR-10 多分类为背景，代码片段
可作为后续实验骨架，但正式项目应进一步拆成数据、模型、训练和评估模块。

## 1. Tensor、设备和 dtype

```python
import torch

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

x = torch.randn(32, 3, 32, 32, dtype=torch.float32, device=device)
y = torch.randint(0, 10, (32,), dtype=torch.long, device=device)
print(x.shape, x.dtype, x.device)
print(y.shape, y.dtype)
```

模型和输入必须位于同一设备。多分类交叉熵通常要求 logits 为浮点，标签为 `long`
整数类别编号。不要用 `.to(device)` 后忘记接收返回值，因为它通常不原地修改张量。

## 2. Dataset 与 DataLoader

`Dataset` 定义“如何取一个样本”，`DataLoader` 负责组成 batch、打乱、多进程加载
和预取。

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])
eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

# 正式实验应确保 train/val 使用不同 transform。最清晰的方式是先固定索引，
# 再用两个指向相同原始数据、transform 不同的数据集包装这些索引。
full_train_aug = datasets.CIFAR10("data", train=True, download=True,
                                  transform=train_tf)
full_train_eval = datasets.CIFAR10("data", train=True, download=False,
                                   transform=eval_tf)

generator = torch.Generator().manual_seed(42)
train_size = 45_000
val_size = 5_000
train_subset, val_indices_subset = random_split(
    range(50_000), [train_size, val_size], generator=generator
)

class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

train_set = IndexedDataset(full_train_aug, train_subset)
val_set = IndexedDataset(full_train_eval, val_indices_subset)
test_set = datasets.CIFAR10("data", train=False, download=True,
                            transform=eval_tf)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True,
                          num_workers=2, pin_memory=(device.type == "cuda"))
val_loader = DataLoader(val_set, batch_size=256, shuffle=False,
                        num_workers=2, pin_memory=(device.type == "cuda"))
test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                         num_workers=2, pin_memory=(device.type == "cuda"))
```

训练集应 `shuffle=True`；验证和测试无需打乱。macOS/Jupyter 中多进程加载若出现
问题，可先设 `num_workers=0` 排查。

## 3. 先检查一个 batch

```python
images, labels = next(iter(train_loader))
print(images.shape, images.dtype)  # [N, 3, 32, 32], float32
print(labels.shape, labels.dtype)  # [N], int64
print(labels.min().item(), labels.max().item())
```

正式训练前还应可视化反归一化后的样本并检查标签。很多“模型问题”其实是通道顺序、
标签映射或增强错误。

## 4. 模型、损失和优化器

可使用上一章的 `SmallCNN`：

```python
model = SmallCNN(num_classes=10).to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-3, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=30
)

dummy = torch.randn(2, 3, 32, 32, device=device)
assert model(dummy).shape == (2, 10)
```

先用 dummy input 验证形状，再训练。模型输出原始 logits。

## 5. 训练一个 epoch

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }
```

为什么损失乘以 `batch_size` 再累加？PyTorch 损失默认是 batch 平均值，最后一个
batch 可能更小。直接平均每个 batch 的 loss 会让小 batch 获得相同权重。

## 6. 验证和测试

```python
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(1) == targets).sum().item()
            total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }
```

验证与测试可以共用函数，但用途不同：验证结果参与选择，测试结果只做最终报告。
评估阶段不调用 `backward()`，也不更新参数。

## 7. 保存最佳 checkpoint

只保存最后一轮不一定最好。常按验证 loss 最低或验证指标最高保存最佳模型。

```python
from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)
best_val_loss = float("inf")
history = []

for epoch in range(1, 31):
    train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )
    val_metrics = evaluate(model, val_loader, criterion, device)
    scheduler.step()

    record = {
        "epoch": epoch,
        "lr": optimizer.param_groups[0]["lr"],
        "train": train_metrics,
        "val": val_metrics,
    }
    history.append(record)
    print(record)

    if val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "config": {"lr": 1e-3, "batch_size": 128},
        }, output_dir / "best.pt")
```

保存 `state_dict` 比保存整个 Python 模型对象更可控，但加载时必须先用相同结构
实例化模型。

## 8. 加载、测试与推理

```python
checkpoint = torch.load(
    output_dir / "best.pt", map_location=device, weights_only=True
)
model = SmallCNN(num_classes=10).to(device)
model.load_state_dict(checkpoint["model_state"])

test_metrics = evaluate(model, test_loader, criterion, device)
print(test_metrics)

classes = ("plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
model.eval()
with torch.inference_mode():
    images, _ = next(iter(test_loader))
    logits = model(images.to(device))
    probabilities = logits.softmax(dim=1)
    confidence, prediction = probabilities.max(dim=1)
    print(classes[prediction[0].item()], confidence[0].item())
```

只有展示给用户或计算概率型指标时才需要 softmax；求 `argmax` 时 logits 与
softmax 的最大位置相同。

## 9. 随机种子与复现

```python
import os
import random
import numpy as np

def seed_everything(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(42)
```

固定种子提高可重复性，但不同硬件、库版本、并行算法仍可能产生差异。完全确定性
有时降低性能，需按项目要求设置。科研报告应记录环境而不是承诺跨平台逐位一致。

## 10. 配置、日志和训练曲线

至少保存：

- 数据版本和划分；
- 模型与初始化/预训练来源；
- batch size、epoch、优化器、学习率和调度器；
- 增强、随机种子、代码提交；
- 每轮训练/验证 loss 与指标；
- 最佳 checkpoint 和选择规则；
- 硬件、软件版本、耗时与异常。

```python
import json

with (output_dir / "history.json").open("w", encoding="utf-8") as f:
    json.dump(history, f, indent=2, ensure_ascii=False)
```

```python
import matplotlib.pyplot as plt

epochs = [r["epoch"] for r in history]
plt.plot(epochs, [r["train"]["loss"] for r in history], label="train")
plt.plot(epochs, [r["val"]["loss"] for r in history], label="validation")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "loss_curve.png", dpi=160)
plt.close()
```

## 11. 推荐调试顺序

遇到模型不学习时，按成本从低到高检查：

1. 检查一个 batch 的形状、范围、dtype、标签；
2. 可视化样本及标签；
3. 用 dummy input 检查输出形状和有限值；
4. 检查损失是否与任务匹配；
5. 尝试让模型过拟合 16～64 个样本；
6. 检查梯度是否为 `None`、0、NaN 或极大；
7. 暂时关闭复杂增强、调度和混合精度；
8. 与一个最简单 baseline 对比；
9. 再调整学习率、模型容量和正则化。

“小数据过拟合测试”很重要：如果模型连几十个样本都记不住，通常存在代码、数据
或优化问题，而不是泛化问题。

## 12. 常见错误速查

| 现象 | 优先检查 |
|---|---|
| device mismatch | 模型、输入、标签是否在同一设备 |
| 交叉熵报 dtype 错误 | 标签是否为 `torch.long` |
| loss 为 NaN | 输入/标签、学习率、除零、log、梯度爆炸 |
| 准确率约 10% 不变 | 标签映射、参数是否更新、输出层、学习率 |
| 验证结果每次明显变化 | 是否有随机增强，是否忘记 `eval()` |
| 训练很好验证很差 | 泄漏排查、过拟合、划分差异、增强与正则化 |
| 加载模型失败 | 架构是否相同，类别数和 key 是否匹配 |

## 自测题

1. `Dataset` 和 `DataLoader` 分别负责什么？
2. 为什么训练 loader 打乱而验证 loader 通常不打乱？
3. `model.eval()` 与 `torch.inference_mode()` 能否互相替代？
4. 为什么应保存验证集最佳 checkpoint，而不是用测试集挑选？
5. 为什么 epoch loss 要按样本数加权累计？
6. 如果模型无法过拟合 32 个样本，应先加数据增强还是排查实现？

完成本章后，应能独立解释并写出数据加载、训练、验证、checkpoint、最终测试和
单图推理流程。
