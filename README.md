# 手写数字识别与垃圾分类课程设计

本项目面向课程设计报告与实验复现，主线是先理解 LeNet5 + MNIST 的入门流程，再把迁移学习和 Fine-Tune 思想用于 26 类垃圾分类图像识别。代码使用 MindSpore，环境采用 Windows + Docker Desktop + WSL2 + NVIDIA GPU passthrough，避免在 Windows 原生环境中手动配置 CUDA 和 MindSpore GPU。

## 1. 环境方案

推荐链路：

1. Windows 安装 NVIDIA 显卡驱动，驱动需支持 WSL2 CUDA。
2. 安装 WSL2 和 Docker Desktop，并在 Docker Desktop 中启用 WSL2 backend。
3. 用 CUDA 基础镜像验证 Docker 能看到主机 GPU。
4. 进入 MindSpore GPU 容器运行训练脚本。

GPU 验证命令：

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
```

MindSpore GPU 镜像优先使用：

```bash
docker pull swr.cn-south-1.myhuaweicloud.com/mindspore/mindspore-gpu-cuda11.6:2.0.0
```

如果该镜像无法拉取，可尝试 Docker Hub 旧版镜像：

```bash
docker pull mindspore/mindspore-gpu:1.0.0
docker pull mindspore/mindspore-gpu:runtime
```

说明：MindSpore 官方 FAQ 仍提示 Windows + GPU 原生支持不完善，建议走 WSL + Docker；Docker Hub 上 `mindspore/mindspore-gpu` 标签较老，CUDA 11.6 镜像通常使用华为云 SWR 地址更容易对应到 MindSpore 2.0.0。

## 2. 项目结构

```text
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── data/
│   └── garbage/              # 解压后的垃圾分类数据集，按类别建文件夹
├── checkpoints/              # best checkpoint
├── logs/                     # 训练 CSV 日志
├── results/                  # 类别索引、评估结果、曲线图
├── reports/
│   └── report_outline.md     # 中文报告大纲
└── src/
    ├── dataset.py
    ├── model.py
    ├── train.py
    ├── eval.py
    ├── finetune.py
    ├── lora.py
    ├── plot_curves.py
    └── utils.py
```

## 3. 数据集整理

优先使用课程数据集官方划分。把原始数据整理到 `data/garbage_official/`，目录格式如下：

```text
data/garbage_official/
├── train/
│   ├── cardboard/
│   └── ...
└── test/
    ├── cardboard/
    └── ...
```

这种方式会直接使用官方 `train` 作为训练集，官方 `test` 作为验证/测试集，报告里也应写成“采用官方训练集和测试集划分”。

如果数据集没有官方划分，也可以解压到 `data/garbage/`，目录必须是 ImageFolder 格式：

```text
data/garbage/
├── cardboard/
│   ├── 0001.jpg
│   └── ...
├── glass/
├── metal/
└── ...
```

如果课程数据集类别名是中文，也可以直接使用中文文件夹名。脚本会自动识别两种结构：若发现 `train/` 和 `test/`，则使用官方划分；否则按类别分层随机划分训练集和验证集，默认 `val_ratio=0.2`。

查看类别和样本统计：

```bash
docker compose run --rm mindspore-gpu python -c "from src.dataset import print_dataset_summary; print_dataset_summary('data/garbage_official')"
```

预处理包含：

- `Resize(224, 224)`
- `RandomHorizontalFlip`
- ImageNet 均值方差 Normalize
- `--strong_aug` 时额外启用颜色扰动和随机旋转

## 4. 启动容器

构建：

```bash
docker compose build
```

进入交互容器：

```bash
docker compose run --rm mindspore-gpu bash
```

验证 MindSpore：

```bash
docker compose run --rm mindspore-gpu python -c "import mindspore; mindspore.run_check()"
```

项目目录通过 `./:/workspace` 挂载，因此 Windows 目录中的代码、数据、日志和 checkpoint 会同步出现在容器内。

## 5. 训练命令

冻结微调，只训练分类头：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode freeze
```

全量微调，所有层参与训练：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode full --lr 1e-4
```

LoRA 微调，在 MobileNetV2 的 1x1 pointwise conv 中加入低秩分支，并正常训练分类头：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode lora --lr 1e-3 --lora_rank 4 --lora_alpha 8
```

使用预训练 checkpoint：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode freeze --pretrained checkpoints/pretrained.ckpt
```

一次运行三种微调：

```bash
docker compose run --rm mindspore-gpu python src/finetune.py --data_dir data/garbage_official --pretrained checkpoints/pretrained.ckpt
```

评估：

```bash
docker compose run --rm mindspore-gpu python src/eval.py --data_dir data/garbage_official --ckpt checkpoints/best_full.ckpt --mode full
```

绘制曲线：

```bash
docker compose run --rm mindspore-gpu python src/plot_curves.py --log logs/train_full.csv
```

## 6. 三种微调策略

冻结微调：

- 原理：加载预训练 backbone，只训练最后的分类头。
- 冻结层：`features` 中的卷积、BN 和倒残差模块。
- 训练层：`classifier`。
- 优点：训练快，显存占用低，小数据集上不容易过拟合。
- 风险：如果垃圾分类与预训练数据差异较大，准确率上限可能较低。

全量微调：

- 原理：所有参数都参与反向传播。
- 冻结层：无。
- 训练层：backbone + classifier。
- 优点：适应新数据集能力最强。
- 风险：训练时间和显存更高，小数据集上要注意学习率和过拟合。

LoRA 微调：

- 原理：冻结原始权重，在部分线性映射旁边加入低秩可训练分支 `B(A(x)) * alpha / rank`。
- 冻结层：原始卷积和 Dense 主分支。
- LoRA 位置：MobileNetV2 倒残差模块中的 1x1 pointwise conv。
- 训练层：`lora_a`、`lora_b` 和分类器。
- 优点：可训练参数少，通常比只训练分类头更灵活。

每次训练会在 `logs/train_{mode}.csv` 和 `results/summary_{mode}.json` 中记录可训练参数量、训练时间、GPU 显存、验证准确率等信息。

## 7. 改进实验建议

在其他超参数保持一致时，先做一个简单、容易解释的改进：加强数据增强。

基线：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode full --lr 1e-4
```

改进：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode full --lr 1e-4 --strong_aug
```

可能有效的原因：垃圾图片拍摄角度、光照和背景变化较大，颜色扰动、随机旋转和翻转能提升模型对这些变化的鲁棒性，降低对训练集中固定拍摄条件的记忆。

## 8. 拓展实验：预训练权重与学习率衰减

下载 MobileNetV2 预训练 checkpoint：

```bash
docker compose run --rm mindspore-gpu python scripts/download_pretrained.py --source mindvision_imagenet --out checkpoints/pretrained_mobilenetv2.ckpt
```

如果该地址下载失败，可尝试 MindSpore 官方 OpenImage lite CPU/GPU checkpoint：

```bash
docker compose run --rm mindspore-gpu python scripts/download_pretrained.py --source official_openimage_cpu_gpu --out checkpoints/pretrained_mobilenetv2_openimage.ckpt
```

使用预训练权重并启用余弦学习率衰减：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode full --epochs 30 --batch_size 16 --lr 1e-4 --lr_schedule cosine --min_lr 1e-6 --warmup_epochs 2 --pretrained checkpoints/pretrained_mobilenetv2.ckpt
```

使用预训练权重并启用阶梯学习率衰减：

```bash
docker compose run --rm mindspore-gpu python src/train.py --data_dir data/garbage_official --mode full --epochs 30 --batch_size 16 --lr 1e-4 --lr_schedule step --step_size 10 --gamma 0.5 --pretrained checkpoints/pretrained_mobilenetv2.ckpt
```

说明：不同 MindSpore 版本和模型库的 MobileNetV2 参数名可能不完全一致。本项目默认只按参数名加载预训练权重，并在日志中输出 `pretrained_report`。如果报告中显示加载参数很少，说明 checkpoint 与本项目自写模型结构不完全兼容，需要换用另一个 checkpoint 或进一步做参数名映射。`--pretrained_strategy shape` 仅用于排查，不建议作为正式实验结果。

## 9. 实验记录表

| 策略 | 冻结层 | LoRA 位置 | 可训练参数量 | 训练时间 | 显存占用 | 验证准确率 |
|---|---|---|---:|---:|---:|---:|
| 冻结微调 | backbone | 无 | 待填 | 待填 | 待填 | 待填 |
| 全量微调 | 无 | 无 | 待填 | 待填 | 待填 | 待填 |
| LoRA 微调 | 原始 backbone 主分支 | 1x1 conv | 待填 | 待填 | 待填 | 待填 |

| 实验 | 改动 | 验证准确率 | 说明 |
|---|---|---:|---|
| 基线 | 默认增强 | 待填 | 待填 |
| 改进 | `--strong_aug` | 待填 | 待填 |

## 10. 参考来源

- MindSpore 安装 FAQ：<https://www.mindspore.cn/docs/en/stable/faq/installation.html>
- Docker Hub MindSpore GPU：<https://hub.docker.com/r/mindspore/mindspore-gpu>
- NVIDIA CUDA WSL 指南：<https://docs.nvidia.com/cuda/wsl-user-guide/index.html>
