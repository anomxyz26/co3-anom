## Installation

### 1. Environment Setup

Create and activate the conda environment:

```bash
conda create -n Co3 python=3.11.8
conda activate Co3
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

download and install xformers which is compatible for your own environment in https://download.pytorch.org/whl/xformers/
Then try command below
```
pip install xformers-0.0.26+cu118-cp311-cp311-manylinux2014_x86_64.whl
```

## Quick Start

### 1. Basic Usage

Run the example script:

```bash
cd scripts
bash run_sample_co3.sh
```

### 2. Custom Generation


### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | str | - | Multi-concept prompt (concept1+concept2+full_prompt) |
| `prompt_orig` | str | - | Original full prompt |
| `concept` | str | - | Concept definitions |
| `guidance_scale` | float | 0.8 | CFG guidance scale (0.0-1.0 for CFG++) |
| `n_timesteps` | int | 50 | Number of denoising timesteps |
| `resolution_h` | int | 1024 | Image height |
| `resolution_w` | int | 1024 | Image width |
| `seeds` | List[int] | [5994, 1688, ...] | Random seeds for generation |

### Latent Correction Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `perform_latent_correction` | bool | True | Enable latent correction |
| `corrector_algo` | str | "co3-hybrid" | Algorithm: co3-resampling, co3-corrector, co3-hybrid |
| `num_latent_corrector_steps` | int | 5 | Steps per correction |
| `num_resampling_steps` | int | 3 | Number of resampling steps |
| `num_ts_to_correct` | int | 10 | Timesteps to apply correction |
| `lmda` | float | 0.9 | Correction strength |
| `modulate_comp_weights` | bool | True | Adaptive concept weighting |
| `beta` | float | 0.8 | Exponential factor |

### Advanced Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_cfgpp` | bool | True | Use CFG++ instead of standard CFG |
| `sd_version` | str | "xl" | Stable Diffusion version |
| `negative_prompt` | str | "" | Negative prompt |

