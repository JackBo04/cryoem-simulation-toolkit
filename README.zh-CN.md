# Cryo-EM 仿真工具集

从三维密度图生成二维投影，比较对比度传递函数（CTF）、噪声和掩膜半径对同一视角的影响。

[**快速开始**](#快速开始) · [实验报告](EXPERIMENT_REPORT.md) · [数据集文档](cryoem_aspire/DATASET_DOCUMENTATION.md) · [English](README.md)

[![无包络和三组 B 因子下的二维 CTF 及对应的一维频率剖面](images/ctf_simple_comparison.png)](images/ctf_simple_comparison.png)

*由左至右依次为无包络、B = 30、60、100 Å²。B 越大，外圈越淡。绿色曲线在 4 Å 分辨率处保留了约 39% 的原始 CTF 振幅。*

## 快速开始

在 macOS 或 Linux 下进入仓库根目录，激活 Python 虚拟环境后运行以下命令。这个例子只需 NumPy 和 Matplotlib，无需密度图或 GPU。`sed` 会把[脚本中的绝对输出路径](ctf_check_simple.py#L91)替换为本地文件名，仓库中的源码保持不变。

```bash
python -m pip install numpy matplotlib
sed 's|/mnt/data/.*/ctf_simple_comparison.png|ctf_simple_comparison.png|' ctf_check_simple.py \
  | MPLBACKEND=Agg python -
```

打开当前目录下的 `ctf_simple_comparison.png` 即可对照上图。包络函数为 $E(k) = \exp(-Bk^2/4)$。在终端输出中找到 **k = 0.25 Å⁻¹** 这一行，B = 60 Å² 对应的包络值应为 **0.392**。

## 生成投影

仓库包含脚本和[结果图](images/)，原始密度图和生成的投影栈需另行准备。可从 [EMDB](https://www.ebi.ac.uk/emdb/) 按编号查找密度图。各脚本保留了实验时的绝对路径，运行前请改为本地路径并新建独立的输出目录，避免覆盖同名文件。

| 方法 | 在快速开始的基础上补装 | 需要设置的路径 |
| --- | --- | --- |
| [Numba 空间域投影](cryo_em_projection.py) | `scipy mrcfile numba` | 主程序中的 `volume_path` 和 `save_path` |
| [ASPIRE 仿真](cryoem_aspire/) | `scipy mrcfile scikit-image aspire` | 对应脚本里的 `MAP_FILE` 和 `OUTPUT_DIR` |
| [PyTorch 傅里叶切片](cryoem_fourier/cryoem_fourier.py) | `scipy mrcfile scikit-image torch` | `Config.DATA_DIR`、`Config.MRC_FILE` 和 `Config.OUTPUT_DIR` |

每种方法可单独运行。以下命令均从仓库根目录执行。

```bash
# CPU 投影，输出包含投影和采样角度的 .npz 文件
python cryo_em_projection.py

# 分别保存干净投影、施加 CTF 的投影和加噪后的投影
python cryoem_aspire/generate_base_projections.py

# 比较 EMD-54951 的不同掩膜半径
python cryoem_aspire/generate_radius_scan_corrected.py

# PyTorch 自动选择 CUDA 或 CPU
python cryoem_fourier/cryoem_fourier.py
```

**Numba 投影**采用半球采样和三线性插值，输出尺寸固定为 256 × 256。程序记录三个欧拉角，当前投影核使用其中的 Rot 和 Tilt。图像边缘采用半径 110 像素、过渡宽度 15 像素的圆形软掩膜，默认背景灰度为 0.52。

**PyTorch 版本**若找不到输入文件，会改用合成体数据。分析结果前请核对控制台提示。输出包括 `noisy_test.mrcs`、`masked_test.mrcs` 和 `ground_truth.star`。另有[简化版实现](cryoem_fourier/cryoem_simple.py)和[傅里叶切片说明](cryoem_fourier/README.md)。

## ASPIRE 半径扫描

[基础投影脚本](cryoem_aspire/generate_base_projections.py)分别保存 `clean_projections.mrcs`、`ctf_projections.mrcs` 和 `noisy_projections.mrcs`。可先查看[两组密度图的投影对比](images/emd_45747_diagnostic.png)，再对照下表选择半径扫描脚本。

| 数据与脚本 | 图像尺寸 | 像素大小（Å/px） | 默认半径（px） |
| --- | ---: | ---: | --- |
| [EMD-54951](cryoem_aspire/generate_radius_scan_corrected.py) | 360 × 360 | 0.740 | 72、80、88、96、104、112、120、128 |
| [EMD-45747](cryoem_aspire/generate_emd45747_dataset.py) | 400 × 400 | 1.031 | 90、110、130、150、170 |
| [EMD-8194](cryoem_aspire/generate_emd8194_dataset.py) | 520 × 520 | 0.582 | 90、110、130、150 |

三组扫描均使用 300 kV 加速电压、2.7 mm 球差、0.1 振幅对比度、1.0–2.0 μm 欠焦范围、60 Å² 的 B 因子和 0.05 的信噪比。掩膜从半径 R 开始，在 15 像素内用余弦窗将投影平滑过渡到背景噪声。

[实验报告](EXPERIMENT_REPORT.md)记录了 EMD-54951 的 13 组半径，其中 112 px 用作基准，138 和 148 px 用于考察掩膜外的离域信号。[当前脚本](cryoem_aspire/generate_radius_scan_corrected.py#L44)默认运行 8 组，最大为 128 px。另见[加窗掩膜对比脚本](cryoem_aspire/generate_apodized_masks.py)。

**输出与空间**　每个半径对应一个 `r{R}_noise_masked.mrcs` 文件。图像栈按 `(N, H, W)` 排列，数据类型为 float32。以 10,000 张 360 × 360 的投影为例，单个栈约占 5.18 GB，程序运行时会同时保留多个数组。导入前请检查 `particles.star` 中的 `particles.mrcs` 占位文件名是否与目标图像栈匹配，并核对像素大小。

[实验设计](cryoem_experiment_plan.md) · [ASPIRE](https://github.com/ComputationalCryoEM/ASPIRE-Python) · [RELION](https://relion.readthedocs.io/) · [cryoSPARC](https://cryosparc.com/)
