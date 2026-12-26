# ASC-UNet

[中文](#中文) | [English](#english)

## 中文

ASC-UNet 是一种用于 CT 图像肾脏及肾肿瘤分割的网络，基于 nnU-Net v2（2.6.2）实现。在 nnU-Net 三维 U 形卷积网络的基础上，它增加了两个模块：

- **上下文分支（Mamba）**：以图像块为中心截取 4 倍下采样的大范围低分辨率体积，用双向 Mamba 扫描建模。分支在辅助分割损失的监督下，经零初始化投影注入编码器。
- **层级病灶注意力（HSLA，Transformer）**：依据解码器的层级先验，选出病灶与肾实质候选 token，用自注意力建模二者的关系，再通过交叉注意力回写到解码器特征。

仓库还包含对比模型（nnU-Net、U-Mamba Bot、SegMamba、SwinUNETR）、全部消融变体的训练器，以及交叉验证统计脚本。所有模型使用相同的训练协议：500 轮，checkpoint_final，验证时不使用 TTA。

### 目录结构

```
nnunetv2/ascunet/                                   ASC-UNet 及对比模型的实现
    nets/asc_unet.py                                ASC-UNet 网络
    nets/umamba_bot.py, segmamba.py, swinunetr.py   对比模型
    data/context.py, data/loader.py                 低分辨率上下文的生成、裁剪与数据加载
    inference/predictor.py                          带上下文的滑窗推理
    scripts/precompute_context.py                   离线预计算上下文
    mamba_utils.py                                  Mamba 封装
nnunetv2/training/nnUNetTrainer/variants/ascunet/   各模型及消融变体的训练器
evaluation/cv_stats.py                              5 折交叉验证统计
scripts/run_kits23.sh                               KiTS23 完整流程
tests/                                              单元测试（CPU 可运行）
```

其余源码沿用 nnU-Net v2.6.2（commit `8c4184d`）。本仓库更新了包信息（`pyproject.toml`），将上游 README 和许可证分别移至 `documentation/nnunet_readme.md` 和 `LICENSE.nnUNet`，并移除了上游 CI 配置及其使用的示例 CT 数据。

### 安装

需要 Python ≥ 3.10、PyTorch 和支持 CUDA 的 GPU。我们的实验环境为 PyTorch 2.9.1 + CUDA 12.8 + cuDNN 9.19，单卡 RTX 4090。注意：PyTorch 2.9.0 的 fp16 三维卷积存在明显的性能退化，建议使用 2.9.1 及以上版本，并配合 cuDNN ≥ 9.15。

```bash
pip install -e .
pip install mamba-ssm==2.3.2.post1 causal-conv1d==1.6.2.post1 --no-build-isolation   # Mamba CUDA 内核
pip install monai --no-deps                                                          # 仅 SwinUNETR 需要
```

### 数据

本仓库不包含任何数据。请从 KiTS23 官方仓库下载：<https://github.com/neheller/kits23>

```bash
git clone https://github.com/neheller/kits23
cd kits23 && pip install -e . && kits23_download_data
```

下载后的数据位于 `kits23/dataset`。官方评估命令 `kits23_compute_metrics` 也随该包一起安装。KiTS23 数据的使用须遵守其自身的许可协议。

### 使用

先按 nnU-Net 的说明设置 `nnUNet_raw`、`nnUNet_preprocessed` 和 `nnUNet_results` 三个环境变量（见 `documentation/setting_up_paths.md`）。完整流程如下：

```bash
bash scripts/run_kits23.sh /path/to/kits23/dataset
```

也可以分步执行：

```bash
python -m nnunetv2.dataset_conversion.Dataset220_KiTS2023 /path/to/kits23/dataset -d 220
nnUNetv2_plan_and_preprocess -d 220 -c 3d_fullres --verify_dataset_integrity
nnUNetv2_precompute_context -d 220 -c 3d_fullres -np 4          # 预计算低分辨率上下文
nnUNetv2_train 220 3d_fullres 0 -tr nnUNetTrainerASCUNet        # 训练折 0
nnUNetv2_predict_asc -i IMAGES -o OUTPUT -d 220 -c 3d_fullres \
    -tr nnUNetTrainerASCUNet -f 0 -chk checkpoint_final.pth --disable_tta
```

ASC-UNet 模型必须用 `nnUNetv2_predict_asc` 推理。nnU-Net 原生的 `nnUNetv2_predict` 不会输入上下文，结果是错误的。

| 训练器 | 模型 |
|---|---|
| `nnUNetTrainerBench` | nnU-Net |
| `nnUNetTrainerBench_UMambaBot` | U-Mamba Bot |
| `nnUNetTrainerBench_SegMamba` | SegMamba |
| `nnUNetTrainerBench_SwinUNETR` | SwinUNETR |
| `nnUNetTrainerASCUNet` | ASC-UNet |
| `nnUNetTrainerASCUNet_noCtx` | 去除上下文分支 |
| `nnUNetTrainerASCUNet_noHSLA` | 去除 HSLA |
| `nnUNetTrainerASCUNet_CtxConv_noHSLA` | 纯卷积变体（卷积金字塔上下文，无 HSLA） |
| `nnUNetTrainerASCUNet_CtxConv` | 上下文分支改用卷积金字塔 |
| `nnUNetTrainerASCUNet_HSLAMamba` | HSLA 自注意力改用双向 Mamba |
| `nnUNetTrainerASCUNet_noAux` | 去除上下文辅助监督 |
| `nnUNetTrainerASCUNet_noZeroInit` | 去除零初始化 |
| `nnUNetTrainerASCUNet_noMirrorSync` | 去除镜像同步 |

### 评估

每折训练结束后，验证集预测保存在 `fold_X/validation`。用官方指标评估：

```bash
kits23_compute_metrics $nnUNet_results/Dataset220_KiTS2023/<trainer>__nnUNetPlans__3d_fullres/fold_X/validation
```

全部模型完成后，用下面的命令汇总 5 折结果。输出包括逐折和合并的 Dice / SD、与 ASC-UNet 的病例级配对检验（bootstrap 置信区间、Wilcoxon 检验、Holm 校正）以及肾外假阳性分析（精确 McNemar 检验）：

```bash
python evaluation/cv_stats.py --results $nnUNet_results/Dataset220_KiTS2023 --gt /path/to/kits23/dataset --out cv_stats
```

### 预训练权重

权重即将开放。

### 测试

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests
```

### 许可与致谢

ASC-UNet 的原创部分采用 [MITNC-1.0（MIT + No Claude）](LICENSE) 许可。仓库中来自 [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) 的代码和文档仍采用 [Apache-2.0](LICENSE.nnUNet) 许可。

对比模型参考了 [U-Mamba](https://github.com/bowang-lab/U-Mamba)、[SegMamba](https://github.com/ge-xing/SegMamba) 和 [MONAI](https://github.com/Project-MONAI/MONAI) 的 SwinUNETR，Mamba 使用 [mamba_ssm](https://github.com/state-spaces/mamba)。感谢 [KiTS23](https://kits-challenge.org/kits23/) 挑战赛提供的数据。

---

## English

ASC-UNet is a network for kidney and kidney tumor segmentation in CT, built on nnU-Net v2 (2.6.2). It extends nnU-Net's 3D U-shaped CNN with two modules:

- **Context branch (Mamba)**: a large, low-resolution volume (4× downsampled) centred on the image patch is modelled with bidirectional Mamba scans. The branch is trained with an auxiliary segmentation loss and is injected into the encoder through zero-initialised projections.
- **Hierarchy-stratified lesion attention (HSLA, Transformer)**: lesion and kidney parenchyma candidate tokens, selected with the decoder's hierarchical prior, are related by self-attention. The result is written back to the decoder features through cross-attention.

The repository also contains the trainers of the compared models (nnU-Net, U-Mamba Bot, SegMamba, SwinUNETR) and of all ablation variants, plus the cross-validation statistics. All models share the same training protocol: 500 epochs, checkpoint_final, no TTA at validation.

### Repository structure

```
nnunetv2/ascunet/                                   ASC-UNet and the compared models
    nets/asc_unet.py                                ASC-UNet network
    nets/umamba_bot.py, segmamba.py, swinunetr.py   compared models
    data/context.py, data/loader.py                 low-resolution context: generation, cropping, data loading
    inference/predictor.py                          sliding window inference with context
    scripts/precompute_context.py                   offline context precomputation
    mamba_utils.py                                  Mamba helpers
nnunetv2/training/nnUNetTrainer/variants/ascunet/   trainers of all models and ablation variants
evaluation/cv_stats.py                              5-fold cross-validation statistics
scripts/run_kits23.sh                               complete KiTS23 pipeline
tests/                                              unit tests (run on the CPU)
```

The remaining source code comes from nnU-Net v2.6.2 (commit `8c4184d`). We updated the package metadata (`pyproject.toml`), moved the upstream README and license to `documentation/nnunet_readme.md` and `LICENSE.nnUNet` respectively, and removed the upstream CI configuration and its example CT scan.

### Installation

You need Python ≥ 3.10, PyTorch and a CUDA GPU. Our experiments ran with PyTorch 2.9.1, CUDA 12.8 and cuDNN 9.19 on a single RTX 4090. Note that PyTorch 2.9.0 has a severe slowdown for fp16 3D convolutions; use 2.9.1 or later together with cuDNN ≥ 9.15.

```bash
pip install -e .
pip install mamba-ssm==2.3.2.post1 causal-conv1d==1.6.2.post1 --no-build-isolation   # Mamba CUDA kernels
pip install monai --no-deps                                                          # SwinUNETR only
```

### Data

No data is included in this repository. Download KiTS23 from the official repository: <https://github.com/neheller/kits23>

```bash
git clone https://github.com/neheller/kits23
cd kits23 && pip install -e . && kits23_download_data
```

The data ends up in `kits23/dataset`. The same package installs the official evaluation command `kits23_compute_metrics`. Use of the KiTS23 data is subject to its own license.

### Usage

First set `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` as described in `documentation/setting_up_paths.md`. To run the complete pipeline:

```bash
bash scripts/run_kits23.sh /path/to/kits23/dataset
```

Or step by step:

```bash
python -m nnunetv2.dataset_conversion.Dataset220_KiTS2023 /path/to/kits23/dataset -d 220
nnUNetv2_plan_and_preprocess -d 220 -c 3d_fullres --verify_dataset_integrity
nnUNetv2_precompute_context -d 220 -c 3d_fullres -np 4          # low-resolution context
nnUNetv2_train 220 3d_fullres 0 -tr nnUNetTrainerASCUNet        # train fold 0
nnUNetv2_predict_asc -i IMAGES -o OUTPUT -d 220 -c 3d_fullres \
    -tr nnUNetTrainerASCUNet -f 0 -chk checkpoint_final.pth --disable_tta
```

ASC-UNet models must be run with `nnUNetv2_predict_asc`. nnU-Net's own `nnUNetv2_predict` gives the network no context, so its predictions are wrong.

| Trainer | Model |
|---|---|
| `nnUNetTrainerBench` | nnU-Net |
| `nnUNetTrainerBench_UMambaBot` | U-Mamba Bot |
| `nnUNetTrainerBench_SegMamba` | SegMamba |
| `nnUNetTrainerBench_SwinUNETR` | SwinUNETR |
| `nnUNetTrainerASCUNet` | ASC-UNet |
| `nnUNetTrainerASCUNet_noCtx` | without the context branch |
| `nnUNetTrainerASCUNet_noHSLA` | without HSLA |
| `nnUNetTrainerASCUNet_CtxConv_noHSLA` | CNN only (conv pyramid context, no HSLA) |
| `nnUNetTrainerASCUNet_CtxConv` | conv pyramid instead of Mamba in the context branch |
| `nnUNetTrainerASCUNet_HSLAMamba` | bidirectional Mamba instead of self-attention in HSLA |
| `nnUNetTrainerASCUNet_noAux` | without the auxiliary context loss |
| `nnUNetTrainerASCUNet_noZeroInit` | without zero initialisation |
| `nnUNetTrainerASCUNet_noMirrorSync` | context not mirrored together with the patch |

### Evaluation

After each fold, the validation predictions are in `fold_X/validation`. Evaluate them with the official metrics:

```bash
kits23_compute_metrics $nnUNet_results/Dataset220_KiTS2023/<trainer>__nnUNetPlans__3d_fullres/fold_X/validation
```

Once all models are trained, summarise the 5 folds with the command below. The output contains per-fold and pooled Dice / SD, the paired per-case comparison with ASC-UNet (bootstrap confidence intervals, Wilcoxon test, Holm correction) and the extra-renal false positive analysis (exact McNemar test):

```bash
python evaluation/cv_stats.py --results $nnUNet_results/Dataset220_KiTS2023 --gt /path/to/kits23/dataset --out cv_stats
```

### Pretrained weights

The weights will be released soon.

### Tests

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests
```

### License and acknowledgements

Original ASC-UNet contributions are licensed under [MITNC-1.0 (MIT + No Claude)](LICENSE). Code and documentation from [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) remain under [Apache-2.0](LICENSE.nnUNet).

The compared models follow [U-Mamba](https://github.com/bowang-lab/U-Mamba), [SegMamba](https://github.com/ge-xing/SegMamba) and the SwinUNETR of [MONAI](https://github.com/Project-MONAI/MONAI); Mamba comes from [mamba_ssm](https://github.com/state-spaces/mamba). We thank the [KiTS23](https://kits-challenge.org/kits23/) challenge for the data.
