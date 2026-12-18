# MTR-detect

基于时序掩码预测残差的 AI-generated video detection。先离线提取视频特征，再使用 Transformer 或线性插值/外推预测被遮盖特征，用真实和生成视频的预测残差训练二分类头。Transformer 模式先用真实视频训练预测器；插值模式跳过该阶段。

```text
视频 → 冻结的特征编码器 → 缓存 tokens [T, D]
     → 时间位置掩码 → 时序预测器 → 被遮盖位置的预测残差
     → 有符号残差均值 + 绝对残差均值 [2D] → real / fake
```

本文说明当前代码的实际行为。配置不会自动从特征提取阶段传递到训练阶段；切换特征时，需要同步修改训练/测试配置。

## 1. 切换特征：先确定 T 和 D

- `F`：`extract.num_frames`，从原视频采样的图像帧数。
- `T`：缓存 `tokens.shape[0]`，检测器实际处理的时序长度。
- `D`：缓存 `tokens.shape[1]`，编码器输出特征维度。

下表按当前提取配置的 `F=8` 列出默认值。DINOv3 的维度以实际下载模型的 `config.json` 为准，表中是当前检测配置使用的 1024 维。

| 特征 | 提取方式 | 默认尺寸 | 缓存后缀 | 默认 `[T, D]` | `model.predictor.dim` | `model.classifier.input_dim` |
| --- | --- | --- | --- | --- | --- | --- |
| DINOv3（当前 1024 维配置） | 每帧 CLS | 224×224 | `.dino.pt` | `[8, 1024]` | 1024 | 2048 |
| V-JEPA 2 ViT-L | 整段视频编码，按 tubelet 做空间均值池化 | 256×256 | `.vjepa.pt` | `[4, 1024]` | 1024 | 2048 |
| I-JEPA ViT-H/14 | 每帧独立编码，patch 均值池化 | 224×224 | `.ijepa.pt` | `[8, 1280]` | 1280 | 2560 |

V-JEPA 的 `T = F / tubelet_size`；当前模型的 `tubelet_size=2`。DINOv3 和 I-JEPA 的 `T=F`。V-JEPA 的每个输出位置已包含整段视频的上下文，不能理解为独立的单帧特征。

### 必须满足的依赖关系

```text
dataset.root                         = 对应特征缓存根目录
dataset.<用途>.cache_suffix           = 对应特征后缀
model.predictor.dim                  = D
model.classifier.input_dim           = 2 × D
model.classifier.output_dim          = 2
mask.num_frames                      = 训练/验证缓存的 T
test.num_frames                      = 测试缓存的 T
model.predictor.max_frames           >= 实际输入的 T（仅 transformer）
model.predictor.hidden_dim % nhead   = 0（仅 transformer）
0 < test.mask_length < test.num_frames
```

两种预测器都遵守相同的 D、T 和分类头维度约束。插值模式只读取 `type` 和 `dim`，不使用 `hidden_dim`、`num_layers`、`nhead`、`max_frames`、`dropout`。

`classifier.input_dim` 取决于预测器的 **dim**，不是其 **hidden_dim**，也不乘以时序长度 T。时序残差已经在池化时取均值。

例如，在 Transformer 模式下，I-JEPA 可以使用 `dim=1280, hidden_dim=1024, nhead=8`：预测器自动进行 `1280 → 1024 → 1280` 投影，分类头输入仍是 `2560`。分类头自己的 `hidden_dim=512` 也可以保持不变。

### 已提取好 V-JEPA / I-JEPA 后如何配置

仓库已提供三份完整、独立的检测配置：

- [config_dinov3.yaml](configs/config_dinov3.yaml)：DINOv3，默认 `[8,1024]`。
- [config_vjepa.yaml](configs/config_vjepa.yaml)：V-JEPA ViT-L，默认 `[4,1024]`。
- [config_ijepa.yaml](configs/config_ijepa.yaml)：I-JEPA ViT-H/14，默认 `[8,1280]`。

三份配置已设置对应后缀、维度、掩码长度，当前默认 `model.predictor.type: interpolation`，并使用 `/root/workspace/outputs/{dinov3,vjepa,ijepa}/interpolation/` 下各自独立的日志、checkpoint、测试和分析目录。DINOv3 保留原配置中的缓存路径，V-JEPA / I-JEPA 默认使用对应提取配置的输出目录；运行前核对 `dataset.root` 是否与实际缓存位置一致。原 `configs/config.yaml` 已由这三份配置替代；提取 YAML 不能直接用来启动训练。

| 需要修改的参数 | V-JEPA ViT-L，F=8 | I-JEPA ViT-H/14，F=8 |
| --- | --- | --- |
| `dataset.root` | 实际 V-JEPA 缓存目录 | 实际 I-JEPA 缓存目录 |
| 各用途的 `cache_suffix` | `.vjepa.pt` | `.ijepa.pt` |
| `model.predictor.dim` | 1024 | 1280 |
| `model.predictor.hidden_dim` | 可保留 1024 | 可保留 1024 |
| `model.classifier.input_dim` | 2048 | 2560 |
| `mask.num_frames` | 4 | 8 |
| `test.num_frames` | 4 | 8 |
| `test.mask_length` | 2（遮盖一半） | 4（遮盖一半） |
| `model.predictor.max_frames` | 可保留 16 | 可保留 16 |
| `train.output_dir`、日志与测试/分析路径 | 使用独立的 V-JEPA 实验目录 | 使用独立的 I-JEPA 实验目录 |

`cache_suffix` 必须放在下面 **五个用途各自的字典内**，不是直接放在 `dataset` 下。以 V-JEPA 为例：

```yaml
dataset:
  root: /root/disk2048/cache/AIGVDBench-vjepa  # 改成实际缓存路径
  predictor_train:
    split: train
    sources: [real]
    cache_suffix: .vjepa.pt
  classifier_train:
    split: train
    sources: [real, T2V_Open-Sora]
    cache_suffix: .vjepa.pt
  predictor_val:
    split: val
    sources: [real]
    cache_suffix: .vjepa.pt
  classifier_val:
    split: val
    sources: [real, T2V_Open-Sora]
    cache_suffix: .vjepa.pt
  test:
    split: test
    sources: null
    cache_suffix: .vjepa.pt
```

I-JEPA 将上面五处后缀改为 `.ijepa.pt`，并修改根目录及表中维度。没有指定后缀时默认 `.dino.pt`，不会自动识别 V-JEPA / I-JEPA。

若提取时使用了非默认参数，应读取缓存实际形状，而不是照抄上表：

```python
import torch

payload = torch.load("实际路径/video.mp4.ijepa.pt", map_location="cpu", weights_only=True)
print(payload["tokens"].shape)  # [T, D]
```

缓存根目录的 `manifest.json` 记录提取设置。`spec.num_frames` 是输入 F；V-JEPA 另有 `spec.output_frames` 表示输出 T。缓存 `entry.num_frames` 和 `entry.fps` 是**原视频**总帧数与 FPS，不能用来设置 `mask.num_frames`。

## 2. 安装与运行

使用 Python 3.10 或更新版本。提取器使用 Linux 的 `fcntl`；当前训练和测试入口要求 CUDA，训练使用 NCCL。

```bash
pip install -r requirements.txt
```

GPU 环境应安装匹配 CUDA 的 PyTorch / torchvision。模型通过本地 Hugging Face 目录加载，需包含 `config.json`、`model.safetensors`，或 safetensors 分片索引及全部分片；程序不会自动下载模型。

```bash
# 按需要选择一种提取器；已完成提取可跳过
GPUS=0 CONFIG=configs/extract_dinov3.yaml bash scripts/extract_dinov3.sh
GPUS=0 CONFIG=configs/extract_vjepa.yaml bash scripts/extract_vjepa.sh
GPUS=0 CONFIG=configs/extract_ijepa.yaml bash scripts/extract_ijepa.sh

# 确认实际缓存路径后，以 V-JEPA 为例；其他特征切换 CONFIG 即可
GPUS=0,1 CONFIG=configs/config_vjepa.yaml bash scripts/train.sh
GPUS=0,1 CONFIG=configs/config_vjepa.yaml bash scripts/test.sh
CONFIG=configs/config_vjepa.yaml bash scripts/analyze.sh
```

| 环境变量 | 作用 |
| --- | --- |
| `CONFIG` | 选择一份完整 YAML。训练/测试/分析默认 `configs/config_dinov3.yaml`；各提取脚本默认对应的 `extract_*.yaml`。不支持自动合并或继承配置。 |
| `GPUS` | GPU 编号，如 `0` 或 `0,2`；每张卡启动一个进程。当前训练/测试脚本默认 `0,1,2,3`，提取默认 `0`，建议显式设置。分析不需要 GPU。 |
| `PYTHON` | 指定 Python 可执行程序，默认 `python`。 |
| `OMP_NUM_THREADS` | 提取/训练/测试的 OpenMP 线程数，默认 1。 |

脚本先切换到仓库根目录，因此相对配置/输出路径按仓库根目录解析。分布式启动参数 `RANK`、`LOCAL_RANK`、`WORLD_SIZE` 由 torchrun 设置，无需手写。

## 3. 特征提取配置 `extract_*.yaml`

实际文件为 [extract_dinov3.yaml](configs/extract_dinov3.yaml)、[extract_vjepa.yaml](configs/extract_vjepa.yaml)、[extract_ijepa.yaml](configs/extract_ijepa.yaml)。下列字段均位于顶层 `extract` 下。

| 参数 | 作用与依赖 |
| --- | --- |
| `video_root` | 原始视频根目录，结构为 `split/{real,fake}/source/video.ext`。 |
| `model_dir` | 本地编码器目录。DINOv3 / V-JEPA / I-JEPA 分别要求 `model_type` 为 `dinov3_vit` / `vjepa2` / `ijepa`。决定 D、patch 大小及 V-JEPA 的 tubelet 大小。 |
| `output_dir` | 特征缓存根目录；后续 `dataset.root` 应指向这里或完整迁移后的缓存目录。不同模型/预处理设置使用独立目录。 |
| `log_file` | 提取事件日志，rank 0 写入，追加模式。 |
| `revision` | 数据集版本标识，转成字符串写入缓存签名；不是 Hugging Face 模型 revision。原始视频内容改变后应更新此标识并使用新缓存目录。 |
| `sampling_fps` | 从视频开头按此频率采样，必须是有限正数。不会修改原视频 FPS；可能重复采到同一原始帧。 |
| `num_frames` | 输入图像帧数 F，正整数。短视频重复末帧；V-JEPA 要求能被 tubelet 大小整除。决定下游 T。 |
| `resize` | 正整数；先将短边缩放至该值，再中心裁剪成同尺寸正方形。V-JEPA 要求是模型 patch 大小的倍数（当前 16），I-JEPA 当前要求是 14 的倍数。I-JEPA 启用位置编码插值。 |
| `sources.train` | 训练 split 要提取的来源列表；`null` 为全部来源，`[]` 跳过该 split。 |
| `sources.val` | 验证 split 的来源选择，语义同上。 |
| `sources.test` | 测试 split 的来源选择，语义同上。三个 split 键都必须存在。 |
| `batch_size` | 每进程每批的视频数，不是帧数。DINOv3 / I-JEPA 一批模型输入通常有 `batch_size × F` 张图像。 |
| `num_workers` | 每进程用于视频读取、解码和预处理的 DataLoader worker 数，0 表示在主进程读取。 |
| `amp` | 是否启用 float16 autocast；CPU 提取必须设为 `false`。落盘特征始终为 float32。 |
| `overwrite` | `false` 时校验已有缓存后跳过；`true` 时重新提取所选视频。不会绕过根目录 manifest 的兼容性校验，也不会删除未选中的旧文件。 |
| `skip_bad_videos` | `true` 时记录并跳过解码/特征计算失败的视频；批次编码失败会逐视频重试。最终写入 `skipped_videos.json`。`false` 时直接报错。模型加载和缓存兼容性错误不会被此选项忽略。 |

固定的预处理行为：RGB、从开头固定 FPS 采样、短视频重复最后一帧、短边缩放后中心裁剪、ImageNet mean/std 归一化。这些模式没有 YAML 开关。采样索引为 `min(原始帧数-1, round(i × 原始FPS / sampling_fps))`，其中 `i=0,...,F-1`；最后采样时刻约为 `(F-1)/sampling_fps` 秒。

调整 FPS 不改变 T 或 D，但会改变时间间隔和特征内容。调整 resize 通常不改变输出 D，但改变图像内容和计算量。它们都需要重新提取，不能只改训练 YAML。

### 缓存结构与兼容性

```text
缓存根目录/
├── manifest.json
├── skipped_videos.json
├── train/real/real/video.mp4.ijepa.pt
├── train/fake/T2V_Open-Sora/video.mp4.ijepa.pt
├── val/...
└── test/...
```

每个 `.pt` 保存 `tokens`、`signature`、`entry`。签名包含模型配置/权重哈希、提取方式、帧数、FPS、尺寸、AMP 和数据版本。更换这些设置时，应使用新 `output_dir`；`overwrite: true` 不能强行复用不兼容的目录。

训练加载器检查样本身份、二维形状、float32 和有限数值，但**不会自动读取 manifest 配置模型，也不会检查每个样本的 signature 是否一致**。不要手工混合不同模型或预处理得到的缓存，即使它们 T、D 相同。同一批数据必须有相同的 `[T,D]`，当前没有变长补齐。

## 4. 检测配置 `configs/config_{dinov3,ijepa,vjepa}.yaml`

三份检测配置使用相同的字段结构，下述说明适用于全部三份。

### 4.1 数据集 `dataset`

| 参数 | 作用与约束 |
| --- | --- |
| `root` | 特征缓存根目录，不是原始视频目录，也不是单个 split 目录。 |
| `predictor_train` | Transformer 预测器训练数据配置，必须只有真实视频；插值模式不读取。 |
| `predictor_val` | Transformer 预测器验证数据配置，必须只有真实视频；插值模式不读取。 |
| `classifier_train` | 分类头训练数据配置，必须同时包含真实和生成视频。 |
| `classifier_val` | 分类头验证数据配置，必须同时包含真实和生成视频。 |
| `test` | 测试数据配置；后续 AUC 分析要求测试输出中同时有真实和生成视频。 |

上述五个用途均包含：

| 子参数 | 作用与约束 |
| --- | --- |
| `split` | 读取的目录名，仅支持 `train`、`val`、`test`。 |
| `sources` | 来源目录名列表，如 `[real, T2V_Open-Sora]`；`null` 表示所有来源。名称是 `source` 层的目录名，不是泛指标签。所选来源必须存在匹配缓存。训练/测试中 `[]` 会报无数据错误，不具有提取阶段的“跳过”含义。 |
| `cache_suffix` | 可选，默认 `.dino.pt`，也支持 `.vjepa.pt`、`.ijepa.pt`。五个用途分别设置。 |

标签根据目录确定：`real=0`，`fake=1`。分类训练使用有放回的加权采样，期望真假各占一半，并均衡各生成来源；不是保证每个 batch 严格各半。验证/测试遍历各自选定的数据。

### 4.2 时序预测器 `model.predictor`

| 参数 | 作用与依赖 |
| --- | --- |
| `type` | `transformer` 或 `interpolation`。当前三份配置默认插值；旧配置/checkpoint 缺少该字段时按 Transformer 处理。 |
| `dim` | 输入及预测输出维度，必须等于缓存 D。 |
| `hidden_dim` | Transformer 内部宽度。可以与 D 不同，代码自动增加输入/输出线性投影；与 D 相同时使用 Identity。 |
| `num_layers` | TransformerEncoder 层数，应为正整数。 |
| `nhead` | 每层注意力头数，应为正整数，必须整除 `hidden_dim`。不要求整除 `dim`。 |
| `max_frames` | 可学习位置编码的容量，必须覆盖输入 T；不负责采样、截断或补齐。修改此值会改变 checkpoint 参数形状。 |
| `dropout` | Transformer dropout 概率，取值范围 `[0,1]`；eval 时关闭。 |

`hidden_dim`、`num_layers`、`nhead`、`max_frames`、`dropout` 仅作用于 `transformer`。这里的预测器独立于 V-JEPA / I-JEPA 预训练模型内部的 predictor；V-JEPA 提取时设置 `skip_predictor=True`。

插值模式使用等间隔的缓存 token 下标作为时间坐标，只读取可见位置的特征：

- 遮盖位置 t 两侧都有可见位置时，选最近的左、右位置 a、b，计算 `x[a] + (t-a)/(b-a) × (x[b]-x[a])`。
- 只有右侧可见时，用最前面的两个可见位置按同一公式向前外推；只有左侧可见时，用最后两个可见位置向后外推。
- 只有一个可见位置时，所有遮盖位置使用该特征作常量延拓；全遮盖则报错。
- 非连续/随机掩码同样支持；可见位置原样返回，不使用被遮盖的真实特征作为锚点。

插值预测器没有可训练参数，不创建预测器优化器、DDP 或预测器训练/验证 DataLoader。只训练分类头，`predictor_epochs` 和 `predictor_lr` 均被忽略，可保留以便切回 Transformer。无需重新提取特征，但更换预测器后必须重新训练分类头。

```yaml
model:
  predictor:
    type: interpolation  # 切回学习式预测器时改成 transformer
    dim: 1280            # I-JEPA；DINOv3/V-JEPA ViT-L 为 1024
```

上面是字段示例，不是完整配置。切换模式时同时选择独立的 `train.output_dir`、`test.checkpoint` 及测试/分析路径，避免覆盖其他实验。

### 4.3 残差池化与分类头 `model`

| 参数 | 作用与依赖 |
| --- | --- |
| `pooling` | 当前仅支持 `mean_abs_concat`。对被遮盖位置的残差 `prediction - tokens` 分别计算有符号均值与绝对值均值，拼成 2D 维向量。 |
| `classifier.input_dim` | 必须为 `2 × predictor.dim`。 |
| `classifier.hidden_dim` | 两层 MLP 中间层宽度，默认 512，可独立设置。 |
| `classifier.dropout` | MLP 中 GELU 后的 dropout 概率，范围 `[0,1]`。 |
| `classifier.output_dim` | 必须为 2，输出 `[real, fake]` logits；测试取 softmax 后的 fake 概率。 |

### 4.4 训练/验证掩码 `mask`

| 参数 | 作用与约束 |
| --- | --- |
| `num_frames` | 输入特征时序长度 T，整数且至少为 2。V-JEPA 应填输出 tubelet 数，而不是输入 F。 |
| `strategies` | 候选掩码策略列表；每个样本按权重随机选择一个策略。两个训练阶段及验证均使用此列表。 |
| `strategies[].name` | 策略名，支持下表五种。 |
| `strategies[].weight` | 有限非负权重，自动归一化；0 表示不采样该策略，但仍会检查该条目的参数。总权重必须大于 0。 |
| `strategies[].mask_ratio` | 遮盖比例，必须在 `(0,1)`。实际数量 `K=round(T × mask_ratio)`，要求 `1 <= K < T`。 |
| `strategies[].side` | 仅 `edge_block` 使用：`start`、`end`、`both`。`both` 表示随机选择开头或结尾之一，并非同时遮盖两端。 |
| `strategies[].base_size` | 仅 `uniform_random` 使用；每个随机块的长度，正整数，必须同时整除 T 和 K。 |

| 策略 | 行为 | 额外字段 |
| --- | --- | --- |
| `edge_block` | 从开头或结尾遮盖连续 K 个位置 | `side` |
| `middle_block` | 在内部随机选连续 K 个位置，两侧至少各保留一个可见位置；要求 `K <= T-2` | 无 |
| `block` | 在任意合法起点遮盖连续 K 个位置，可包含边界 | 无 |
| `random` | 随机选择 K 个不重复位置 | 无 |
| `uniform_random` | 随机选择不重叠的 `base_size` 长块，总遮盖 K 个位置；相邻块可能连成更长的块 | `base_size` |

每个策略只接受规定字段，不要给 `middle_block` 加 `side` 等无关字段。当前权重 2:3:0 对应 40% 边缘块、60% 内部块、不使用随机块。验证每个 epoch 重置掩码 RNG，固定相同分布式设置下的验证掩码，以便比较 loss。

### 4.5 训练 `train`

| 参数 | 作用与依赖 |
| --- | --- |
| `log_file` | rank 0 训练日志路径，追加写入。 |
| `seed` | 模型初始化、训练采样与掩码随机种子的基础值；不同 rank 使用相应偏移。 |
| `predictor_epochs` | Transformer 预测器阶段 epoch 数，至少 1；仅真实数据，优化遮盖位置的特征 MSE。插值模式忽略，可设为 0。 |
| `classifier_epochs` | 分类阶段 epoch 数，至少 1；预测器被冻结，仅优化分类交叉熵。 |
| `predictor_lr` | Transformer 预测器 AdamW 学习率；插值模式忽略。 |
| `classifier_lr` | 分类头 AdamW 学习率。 |
| `weight_decay` | 两阶段 AdamW 的权重衰减。 |
| `batch_size` | 每 GPU/进程的视频数，训练和验证共用；满批训练时全局 batch 约为该值乘 GPU 数。 |
| `num_workers` | 每进程 DataLoader worker 数，训练/验证共用。 |
| `output_dir` | checkpoint 输出目录，建议每种特征、每组实验独立设置。 |

Transformer 模式总训练轮数为两个阶段 epoch 数之和。输出包括 `predictor_best.pt`、`predictor_last.pt`、`classifier_best.pt`、`classifier_last.pt`，best 按各阶段的最低验证 loss 选择，并非按 AUC。

Transformer 模式的第二阶段沿用第一阶段**最后一轮**预测器，不会自动重新加载 `predictor_best.pt`。分类阶段 checkpoint 包含实际使用的预测器和分类头权重，以及训练配置。当前没有训练断点恢复、学习率调度或训练 AMP 的配置开关；`extract.amp` 只作用于提取。

插值模式总轮数仅为 `classifier_epochs`，只输出 `classifier_best.pt` 和 `classifier_last.pt`。checkpoint 的配置记录预测器种类，`predictor` 状态字典为空，这是正常情况。测试会按保存的种类恢复插值预测器。

### 4.6 测试 `test`

| 参数 | 作用与依赖 |
| --- | --- |
| `checkpoint` | 包含预测器和分类头的 checkpoint，通常是对应实验的 `classifier_best.pt`；不能使用只有预测器的 checkpoint。 |
| `output_dir` | 输出 `scores.csv` 的目录。 |
| `log_file` | rank 0 测试日志，追加写入。 |
| `batch_size` | 每 GPU/进程的测试视频数，与训练 batch 可不同。 |
| `num_workers` | 每测试进程的 DataLoader worker 数。 |
| `num_frames` | 测试缓存 T，必须与实际特征匹配，Transformer 模式还要求不超过 checkpoint 预测器的位置容量。 |
| `mask_length` | 连续遮盖长度 L，整数且 `0 < L < T`。按所有合法起点测试，共 `T-L+1` 个窗口。 |

测试不使用 `mask.strategies`，也不会自动从 `mask_ratio` 计算 L。通常让 L 与训练的 `round(T × mask_ratio)` 一致，但代码不强制相等。V-JEPA 默认 `T=4,L=2` 产生 3 个分数；I-JEPA 默认 `T=8,L=4` 产生 5 个。

**测试模型结构及预测器种类从 checkpoint 内的 `config.model` 读取，不使用当前 YAML 的 `model` 来重建结构。** 测试数据选择及窗口参数仍来自当前 YAML。切换编码器后，需要训练对应的检测器并修改 `test.checkpoint`；即使 D 相同，也不应把 DINO 检测器直接当作 V-JEPA 检测器使用。

输出列为 `basename,split,source,label,score_<start>_<end>,...`，下标从 0 开始、包含末端。窗口下标对应缓存 token，V-JEPA 下标不是原始视频帧号。代码要求 `(basename, split, source)` 唯一，同一来源不同子目录的同名视频会触发重复身份错误。

### 4.7 指标分析 `analyze`

| 参数 | 作用与依赖 |
| --- | --- |
| `csv` | 要分析的测试结果，应指向对应 `test.output_dir/scores.csv`。 |
| `output_dir` | 输出 `per_source.csv` 的目录。 |
| `log_file` | 分析日志路径，追加写入。 |

对每个视频取全部窗口 fake 概率的算术平均；每个生成来源与 CSV 中全部真实视频共同计算 ROC AUC，最后对各来源 AUC 做等权宏平均。宏平均不是把所有生成视频合并后算出的整体 AUC。分析不再读取模型或缓存，CSV 必须同时包含真实和生成样本。

## 5. 参数变动后需要同步什么

| 改动 | 需要同步的内容 |
| --- | --- |
| 更换特征编码器/权重 | 新缓存目录；检查 D、T；更新五处后缀、预测器 dim、分类头 input_dim；重新训练；隔离 checkpoint、测试及分析路径。 |
| 修改提取帧数 F | 重新提取；按编码器计算 T；更新 `mask.num_frames`、`test.num_frames`，检查 `max_frames`、mask 比例和测试长度。 |
| 修改提取 FPS / resize / AMP / 数据版本 | 新缓存目录并重新提取；检查模型尺寸约束。即使形状不变，也应使用匹配该特征设置训练的检测器。 |
| 切换 `predictor.type` | 无需重提特征；重新训练检测器，隔离输出路径并选择对应 checkpoint。仅改测试 YAML 的 type 不会改变旧 checkpoint 的预测器。 |
| 修改 `predictor.hidden_dim`（仅 Transformer） | 检查能被 nhead 整除；重训检测器。不需要重提特征，也不需要因此修改分类头 input_dim。 |
| 修改预测器层数/头数/位置容量或分类头结构 | 重新训练相应模型；修改当前 YAML 不会改变旧 checkpoint 的结构。 |
| 修改训练输出目录 | 同步 `test.checkpoint`，检查各阶段日志和结果路径。 |
| 修改测试输出目录 | 同步 `analyze.csv`，避免分析到旧实验结果。 |
| 修改 batch size / worker 数 | 无需重提已有特征或改变维度；影响资源使用和速度。训练 batch 改变会影响优化过程。 |

路径依赖链：

```text
extract.output_dir → dataset.root
train.output_dir/classifier_best.pt → test.checkpoint
test.output_dir/scores.csv → analyze.csv
analyze.output_dir/per_source.csv → 最终 AUC 表
```

## 6. 进度条与日志

提取显示缓存检查进度和编码 batch 进度；训练显示每个 epoch 的训练/验证 batch 及当前 loss；测试显示推理 batch；分析显示 CSV 读取和来源 AUC 计算进度。多进程提取/训练/测试仅 rank 0 显示其本地进度条，日志中的汇总统计则在相应流程中跨进程聚合。

模型加载、模型文件哈希、checkpoint 保存及进程间结果汇总没有独立进度条。提取失败记录见缓存根目录的 `skipped_videos.json`，重跑会重写该文件，不是历史累计列表。
