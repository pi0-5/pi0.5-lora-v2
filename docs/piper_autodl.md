# 在 AutoDL 上用四条 Piper 示教微调 π0.5

把 `openpi_piper_autodl_full.zip` 从 Windows 拖到 VS Code Remote‑SSH 左侧的 `/root/autodl-tmp/piper_train/`。在服务器终端运行下面的命令，解压后会生成 `openpi/` 目录。

```bash
cd /root/autodl-tmp/piper_train
python3 -m zipfile -e openpi_piper_autodl_full.zip .
cd openpi
```

压缩包包含项目代码、`--holdout-per-task 0` 补丁和底模续传脚本。你采集的四条示教、转换后的 LeRobot 数据、归一化统计及底模权重需要从原电脑上传或按下文生成。

## 准备环境

下面的命令在服务器的 `openpi` 目录运行。项目锁定 Python 3.11 环境和 JAX 0.5.3 的 CUDA 12 依赖。

```bash
export HF_LEROBOT_HOME=/root/autodl-tmp/piper_train/dataset
export OPENPI_DATA_HOME=/root/autodl-tmp/piper_train/cache

nvidia-smi
command -v uv >/dev/null || python3 -m pip install uv
GIT_LFS_SKIP_SMUDGE=1 uv sync --locked &&
uv run python -c 'import jax; print(jax.devices("gpu"))'
```

## 放好训练数据

- 如果有原始示教，把四个 `episode_*` 目录直接放到 `openpi/data/` 下，然后运行下面的转换命令。看到 `4 source episodes` 表示四条合格示教都已分到训练集。
- 如果已经上传转换好的数据，确认目录是 `/root/autodl-tmp/piper_train/dataset/zhiku/piper_real_train/`，可以直接跳到计算统计。

```bash
uv run scripts/convert_piper_real.py --raw-dir "$PWD/data" --fps 10 --holdout-per-task 0
```

只需计算一次归一化统计。如果已经把本机算好的统计放在 `openpi/assets/pi05_piper_real_lora/zhiku/piper_real_train/`，可以直接复用。

```bash
uv run scripts/compute_norm_stats.py --config-name pi05_piper_real_lora
```

## 启动训练

如果手边有已下载的底模，把 `params` 文件夹放到 `piper_train/cache/openpi-assets/checkpoints/pi05_base/` 下。有 tokenizer 缓存时，把 `paligemma_tokenizer.model` 放到 `piper_train/cache/big_vision/`。缓存缺失时 OpenPI 会尝试下载相应文件。底模下载遇到中断时，等原进程退出后，可以运行 `uv run python resume_pi05_base.py` 续传或校验底模。

以下按 32 GB GPU 配置。若使用空闲的 24 GB RTX 4090，可以从 `--batch-size=1` 和显存比例 `0.95` 开始。

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py pi05_piper_real_lora \
  --exp-name=piper_real_batch01_all4_cloud --batch-size=2
```

步数开始走并出现 `loss` 后，训练已经启动。权重保存在 `checkpoints/pi05_piper_real_lora/piper_real_batch01_all4_cloud/`。中断后，用同样的命令加 `--resume`，可以从已有 checkpoint 继续。
