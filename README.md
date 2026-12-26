# Cryo-EM Simulation Toolkit

Simulate cryo-EM projections from 3D density maps and compare how the contrast transfer function (CTF), noise and mask radius affect the same particle view.

[**Quick start**](#quick-start) · [Experiment report](EXPERIMENT_REPORT.md) · [Dataset notes](cryoem_aspire/DATASET_DOCUMENTATION.md) · [中文说明](README.zh-CN.md)

[![Four CTF maps with matching frequency profiles, from no envelope to B = 100 Å²](images/ctf_simple_comparison.png)](images/ctf_simple_comparison.png)

*As the B-factor increases, the outer rings fade. At 4 Å resolution, the green curve (B = 60 Å²) retains about 39% of the original CTF amplitude.*

## Quick start

Reproduce the figure above with NumPy and Matplotlib. This example needs no input map or GPU.

From the repository root on macOS or Linux, run the following in a Python virtual environment. The `sed` command redirects the [plotting script’s output](ctf_check_simple.py#L91) to the current directory and leaves the source file unchanged.

```bash
python -m pip install numpy matplotlib
sed 's|/mnt/data/.*/ctf_simple_comparison.png|ctf_simple_comparison.png|' ctf_check_simple.py \
  | MPLBACKEND=Agg python -
```

Open `ctf_simple_comparison.png` and check the printed row for **k = 0.25 Å⁻¹**. The envelope $E(k) = \exp(-Bk^2/4)$ gives **0.392** at B = 60 Å².

## Projection methods

| Task | Entry point | Output |
| --- | --- | --- |
| Generate clean views on the CPU | [Numba projector](cryo_em_projection.py) | A compressed NumPy archive with 256 × 256 projections and sampled angles |
| Compare clean, CTF-filtered and noisy views | [ASPIRE base projections](cryoem_aspire/generate_base_projections.py) | Three aligned `.mrcs` stacks · [View examples](images/emd_45747_diagnostic.png) |
| Compare mask radii | [ASPIRE radius scan](cryoem_aspire/generate_radius_scan_corrected.py) | One noise-filled stack per radius, sample masks and `particles.star` |
| Run Fourier slicing on CUDA or CPU | [PyTorch projector](cryoem_fourier/cryoem_fourier.py) | Noisy and masked stacks with `ground_truth.star` |

**Before generating stacks**, supply a local density map and replace the scripts’ absolute input and output paths. This repository includes scripts and [figures](images/). It does not include the maps or generated stacks. Use a fresh output directory because several scripts overwrite existing files.

## Mask experiments

The ASPIRE radius scans preserve the center of each projection and blend it into background noise across a 15-pixel edge. These are the settings in the current scripts.

| Map and script | Image size | Å per pixel | Mask radii in pixels |
| --- | ---: | ---: | --- |
| [EMD-54951](cryoem_aspire/generate_radius_scan_corrected.py) | 360 × 360 | 0.740 | 72, 80, 88, 96, 104, 112, 120, 128 |
| [EMD-45747](cryoem_aspire/generate_emd45747_dataset.py) | 400 × 400 | 1.031 | 90, 110, 130, 150, 170 |
| [EMD-8194](cryoem_aspire/generate_emd8194_dataset.py) | 520 × 520 | 0.582 | 90, 110, 130, 150 |

The [experiment report](EXPERIMENT_REPORT.md) describes 13 radii for EMD-54951. The [current configuration](cryoem_aspire/generate_radius_scan_corrected.py#L44) runs eight. At the default 10,000 views, one 360 × 360 float32 stack occupies about 5.18 GB.

<details>
<summary><strong>Dependencies and local paths</strong></summary>

Install the packages for the method you plan to use, in addition to the quick start dependencies.

| Method | Additional packages | Paths to set |
| --- | --- | --- |
| Numba | `scipy mrcfile numba` | `volume_path` and `save_path` in the main block |
| ASPIRE | `scipy mrcfile scikit-image aspire` | `MAP_FILE` and `OUTPUT_DIR` in the chosen script. Create the directory first. |
| PyTorch | `scipy mrcfile scikit-image torch` | `Config.DATA_DIR`, `Config.MRC_FILE` and `Config.OUTPUT_DIR` |

The PyTorch script falls back to a synthetic volume if it cannot find the input map. Check the console before interpreting its output. For ASPIRE runs, check that the STAR image names point to the stack you want to import.

</details>

[Experiment plan](cryoem_experiment_plan.md) · [Fourier slice method](cryoem_fourier/README.md) · [ASPIRE](https://github.com/ComputationalCryoEM/ASPIRE-Python) · [EMDB](https://www.ebi.ac.uk/emdb/)
