# Python 图像数据集检查 Demo

这是 Phase 1 的小型 Python 项目。程序读取 CSV 标注和图片，检查文件是否
完整、图片是否可读、方向标签是否正确，并生成 JSON 报告和可视化结果图。

## 项目结构

```text
python-demo/
├── data/
│   ├── annotations.csv
│   ├── images/
│   └── README.md
├── src/
│   ├── analyzer.py
│   └── main.py
├── results/                 # 运行后生成
├── .dockerignore
├── Dockerfile
├── requirement.txt
└── README.md
```

数据包含 60 张 demo 图片：横图、方图、竖图各 20 张。标签描述的是图片
形状，不是图片内容。

## 程序功能

- 读取并校验 `annotations.csv`；
- 检查图片缺失、无法读取和重复标注；
- 根据宽高判断 `landscape`、`square` 或 `portrait`；
- 使用 NumPy 计算宽、高和宽高比的统计量；
- 生成 `results/dataset_report.json`；
- 生成 `results/dataset_overview.png`。

## 方法一：在本地运行

需要 Python 3.10 或更高版本。在当前目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python src/main.py
```

也可以显式指定路径：

```bash
python src/main.py \
  --image-dir data/images \
  --annotations data/annotations.csv \
  --output-dir results
```

## 方法二：使用 Docker 运行

构建镜像：

```bash
docker build -t phase1-python-demo .
```

运行容器，并把生成结果保存到本机 `results` 目录：

```bash
mkdir -p results
docker run --rm \
  -v "$(pwd)/results:/app/results" \
  phase1-python-demo
```

如果只想快速检查容器能否运行，也可以执行：

```bash
docker run --rm phase1-python-demo
```

这种方式生成的文件位于临时容器内，容器退出后不会保留。

## 输出说明

正常运行时，终端输出类似：

```text
Analyzed 60 readable images.
Found 0 problem(s).
Report: results/dataset_report.json
Figure: results/dataset_overview.png
```

结果图包含类别数量、图片尺寸和宽高比分布。程序返回码为：

- `0`：全部图片通过检查；
- `1`：输入文件、CSV 格式或参数存在错误；
- `2`：程序完成运行，但发现数据问题。

## 环境与依赖

- Python 3.10+
- NumPy：统计计算
- Pillow：读取与验证图片
- Matplotlib：生成结果图
- Docker（可选）：提供可复现的 Python 3.12 运行环境

## 已知限制

- 当前只接受 CSV 表头 `filename,label`；
- 当前标签只支持 `landscape`、`portrait` 和 `square`；
- demo 标签只表示方向，不表示图片中的物体类别。
