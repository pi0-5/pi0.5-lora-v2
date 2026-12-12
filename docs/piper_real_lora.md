# Piper 实机数据 π0.5 LoRA 微调

实机训练入口为 `pi05_piper_real_lora`。模型读取腕部 RGB、六轴弧度、夹爪开口米数和示教任务文本。空相机视图加掩码。关节训练目标转换为相对当前关节角的增量，夹爪保持绝对开口。离线推理输出绝对关节角与夹爪开口。

## 1. 整理采集数据

用更新后的采集器录制红、蓝各 25 条成功示教。每种任务用统一指令，指令里写清色块颜色和放置目标。把批次目录整体复制到训练机，保留每集的 `episode.json`、`frames_aligned.csv` 和 `rgb/`。转换只接收成功且合格的轨迹。第一次可以用每种颜色至少两条合格轨迹跑通流程。

## 2. 准备训练环境

在有 NVIDIA GPU 的 Linux 训练环境中进入包含 `pyproject.toml` 的 OpenPI 根目录。若从 Windows 使用 WSL，可从 `/mnt/e` 找到本项目并复制到 Linux 用户目录。以下命令在 Bash 中执行。

```bash
nvidia-smi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv run python -c 'import jax; print(jax.devices())'
```

确认 JAX 能看到 GPU。首次运行需要下载基础模型权重和 tokenizer。显存不足时先尝试在训练命令末尾加 `--batch-size=2`。训练建议使用项目锁定的依赖。

## 3. 转换数据集

红蓝各两条时，用四条合格示教训练。`PIPER_RAW` 指向直接包含这四个 `episode_*` 子目录的批次目录。为这次转换选择新的 `HF_LEROBOT_HOME`。

```bash
export PIPER_RAW="$HOME/data/pi05_capture_batch01"
export HF_LEROBOT_HOME="$HOME/data/lerobot_piper_batch01_all4"
uv run scripts/convert_piper_real.py --raw-dir "$PIPER_RAW" --fps 10 --holdout-per-task 0 --seed 42
```

把 `PIPER_RAW` 换成复制后的实际目录。检查输出中的 `4 source episodes` 和红蓝两种任务名称。该模式只生成 `zhiku/piper_real_train`，训练结束后可直接跳过第 5 步。训练 loss 可用于检查训练流程，也可观察模型对这四条示教的拟合情况。

红蓝各 25 条时，可把转换参数改成 `--holdout-per-task 5`，每色留 5 条，总计 40 条训练、10 条验证。每次改变划分或转换失败后重试时，用新的 `HF_LEROBOT_HOME`。脚本会拒绝覆盖已有数据集。

转换从对齐 CSV 读取已筛选的图像和状态，选取最靠近 10 Hz 网格的真实帧。缺帧处切段，少于 11 个连续观测的片段剔除，整条没有可用片段时会报出目录。用下一条入选观测的关节和夹爪生成动作标签，所以动作跨度以转换帧率为准。默认模型预测 10 步，约 1 秒。启用留出时，归一化统计和训练只读取训练集，验证脚本须使用和转换时相同的原始批次、帧率、留出数量和种子。

## 4. 计算训练集统计并启动 LoRA

在同一终端执行，确保 `HF_LEROBOT_HOME` 仍指向刚转换的目录。

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_piper_real_lora
uv run scripts/train.py pi05_piper_real_lora --exp-name=piper_real_batch01_all4
```

检查统计输出位于 `assets/pi05_piper_real_lora/zhiku/piper_real_train`，训练日志有有限的 loss，且实验目录下出现带数字步数的 checkpoint。默认 1000 步用于先验证流程。更换训练数据后重新计算统计。中断后可用相同实验名和训练参数加 `--resume`。新实验使用新名称。

## 5. 在验证轨迹上做离线推理（启用留出时）

下面以另一次实验 `piper_real_batch01_holdout5` 为例。该实验须先按第 3、4 步用 `--holdout-per-task 5` 转换数据、重新计算统计，并以该名称训练。

```bash
ls checkpoints/pi05_piper_real_lora/piper_real_batch01_holdout5
uv run scripts/eval_piper_real.py --raw-dir "$PIPER_RAW" --fps 10 \
  --holdout-per-task 5 --seed 42 \
  --checkpoint checkpoints/pi05_piper_real_lora/piper_real_batch01_holdout5/999
```

把 `999` 替换为实际保存的步数目录。结果分别给出红蓝任务的关节平均绝对误差（度）和夹爪平均绝对误差（毫米）。每条示教在本任务统计里权重相同。可用相同验证集比较不同 checkpoint。误差衡量模型对留出示教动作的拟合，实机抓取和放置成功率需要另行测试。
