# MaskMean

**MaskMean: Analyzing mask-wise score averaging for road anomaly segmentation**

![MaskMean framework. An anomaly detector and SAM process the same image independently. The smallest overlapping mask gets each pixel, then each region receives its mean anomaly score.](docs/fig-framework.png)

The input photo in Figure 1 is a cropped and resized version of [*Donkeys of Morocco*](https://commons.wikimedia.org/wiki/File:Donkeys_of_Morocco.JPG) by [Makary](https://commons.wikimedia.org/wiki/User:Makary), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). We used the RoadAnomaly version to generate the masks and score maps.

MaskMean averages anomaly scores within regions obtained from automatic SAM masks. Smaller masks take priority where proposals overlap. Pixels outside all masks keep their original scores. Because the partition depends only on the image, all detectors can reuse it.

[한국어 실행 안내](docs/quickstart-ko.md) · [First experiment](docs/first-run.md) · [Data and models](docs/inputs.md) · [Run the full study](docs/repeat.md) · [Individual experiments](docs/experiments.md) · [Archive and validation](docs/archive.md)

## Start here

Run the commands from the repository root. You can start with any of the three paths.

| Goal | What you supply | What you get |
|---|---|---|
| [1. Check the paper on CPU](#1-check-the-paper-on-cpu) | Python 3.11 | Tables 1–7, analytical Figures 4–6 and a record of each table value |
| [2. Run one GPU experiment](#2-run-one-gpu-experiment) | Ten labeled AT images, SAM-H and RbA | Fresh masks, scores and a Base vs. MaskMean comparison |
| [3. Run the full study](#3-run-the-full-study) | Five datasets, 16 checkpoints and the RbA configuration | Local measurements, uncertainty estimates, controls, figures, timing and tables |

```bash
git clone https://github.com/hon121215/MaskMean.git
cd MaskMean
```

Use authorized access if the repository is private. Keep the study data and model weights on your machine. The GPU paths use released models for inference. No detector training is required.

## 1. Check the paper on CPU

This path needs no images, weights, or CUDA. It reads the numeric records in `results/`. For Linux or macOS with Python 3.11, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m maskmean demo
python -m paper.reproduce --plots
python -m unittest discover -s tests -v
```

In Windows PowerShell, use `py -3.11 -m venv .venv` and replace `python` in the last four commands with `.\.venv\Scripts\python.exe`. No activation is needed.

Expect `7 tables matched at printed precision (600 numeric cells)`. Open `runs/paper/table1.csv` through `table7.csv`, `figure4.pdf` through `figure6.pdf` and `diagnostics.json`. The file `cells.csv` identifies the source of every value. Of the 600 cells, 544 are experimental results, 52 describe hardware measurements, and four are published S2M values in Table 4. Those four are always reference values. This check never runs the detectors or reads new GPU outputs.

## 2. Run one GPU experiment

Start with RbA on the ten SMIYC AnomalyTrack validation images. To run the whole study directly, prepare these same inputs and the extra files in [section 3](#3-run-the-full-study), start the container once, then use the full setup commands.

### Prepare the first inputs on the host

```bash
mkdir -p data vendor/weights/rba
```

1. Save [Validation_Dataset.zip](https://drive.google.com/file/d/12YJq48XkCxQHjN3CmLc-zM5dThSak4Ta/view) as `data/Validation_Dataset.zip`. Keep it zipped. The command below extracts the ten AT pairs and skips unrelated images. If you already have the original extracted folders, skip the extraction command.
2. Download [SAM ViT-H](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) and the [RbA Swin-L Mapillary + COCO archive](https://github.com/NazirNayal8/RbA/releases/download/model-weights/swin_l_1dl_rba_ood_map_coco.zip). Extract the ZIP under `vendor/weights/rba/`. Keep its original YAML and model in the same directory.

After extraction the input paths should look like this.

```text
data/RoadAnomaly21/images/0.png … 9.png
data/RoadAnomaly21/labels_masks/0.png … 9.png
vendor/weights/sam_vit_h_4b8939.pth
vendor/weights/rba/swin_l_1dl_rba_ood_map_coco/config.yaml
vendor/weights/rba/swin_l_1dl_rba_ood_map_coco/model_final.pth
```

To check the data and weights before GPU setup, use the CPU environment to run `python -m paper.prepare_primary data/Validation_Dataset.zip --scope first` followed by `python -m paper.preflight first`. The GPU runner also checks the inputs.

### Start the GPU container once

Use Bash on Linux x86-64 or WSL2 with a Linux filesystem, Git, Docker and NVIDIA GPU support. Verify that Docker can access the GPU. The tested image supplies CUDA 12.1 development tools. The full setup also installs CUDA 11.8 build tools for UEM and uses a PyTorch CUDA 12.8 wheel for FlowCLAS. Choose a compatible host driver. The test GPU was an RTX 3060 with 12 GiB. This test does not establish a minimum GPU size for every input.

```bash
mkdir -p data vendor/weights runs
docker run -d --name maskmean-lab --gpus all --shm-size=2g \
  --mount "type=bind,src=$PWD/data,dst=/study/data" \
  --mount "type=bind,src=$PWD/vendor/weights,dst=/study/vendor/weights" \
  --mount "type=bind,src=$PWD/runs,dst=/study/runs" \
  -w /study nvidia/cuda:12.1.1-devel-ubuntu22.04 sleep infinity
git archive HEAD | docker exec -i maskmean-lab tar -xf -
docker exec -it maskmean-lab bash
```

The shell now opens in `/study`. The mounts are writable for data extraction, OpenCLIP preparation and experiment outputs. The container has the committed source code, separate environments, and access to the three mounted directories. Use real files or links that resolve inside those mounts. Keep `runs/` on a filesystem supporting symlinks. The container runs as root, so files it creates on Linux may belong to root. Run the following commands **inside the container**.

```bash
nvidia-smi
bash scripts/bootstrap-linux.sh first
bash scripts/setup.sh first
vendor/env/sam/bin/python -m paper.prepare_primary data/Validation_Dataset.zip --scope first
bash scripts/run.sh first at01
```

The scripts install Python and CUDA dependencies, fetch the [pinned sources](protocol/upstream.csv), compile Detectron2 and deformable attention, validate the inputs, and run SAM-H, RbA and exact evaluation. Installation needs network access. Only use trusted upstream weights. The scripts keep the input data and predictions local.

### Read the result

Open `runs/at01/metrics.csv` on the host or in the container. Each row pools all ten images. Scores are percentages. `mean` is MaskMean with the small-first partition.

| Row | Paper AP / FPR₉₅ | RTX 3060 AP / FPR₉₅ | RTX 3060 attained recall |
|---|---:|---:|---:|
| `base` | 81.39 / 31.70 | 81.39 / 31.67 | 95.000 |
| `mean` | 82.22 / 15.65 | 82.22 / 15.65 | 95.085 |

Two independent runs of this example produced identical metrics on the test machine. A third run with a freshly downloaded validation ZIP, SAM-H weights and RbA release matched those metrics and mask statistics exactly. Base FPR₉₅ was 0.03 percentage points below the manuscript value at printed precision. See `runs/at01/masks.csv` for differences in mask counts and coverage and `runs/at01/inputs/{masks,scores}/` for your actual arrays. Use a **new run ID** such as `at02` to rerun from scratch.

Type `exit` to leave the container. From the host, use `docker exec -it maskmean-lab bash` to return. If you previously ran `docker stop maskmean-lab`, run `docker start maskmean-lab` first. Keep the container to reuse the installed software. The mounted results remain on the host.

## 3. Run the full study

### Complete the data directory

The full extraction command reads the same [validation bundle](https://drive.google.com/drive/folders/1eQhmPbKSZrN1AsieY9KFchfll7XC1_SF?usp=share_link). Each extracted dataset needs a matching `labels_masks/<id>.png` for every image. The spelling `RoadObsticle21` is intentional.

| Dataset | Count | Example input |
|---|---:|---|
| SMIYC AT | 10 | `data/RoadAnomaly21/images/0.png` |
| SMIYC OT | 30 | `data/RoadObsticle21/images/0.webp` |
| FS Static | 30 | `data/fs_static/images/0.jpg` |
| RoadAnomaly | 60 | `data/RoadAnomaly/images/0.jpg` |
| Street Obstacle Sequences (SOS) | 200 | Download [sos.zip](https://doi.org/10.5281/zenodo.7144906) to `data/sos.zip` |

`paper.prepare_primary` extracts only the four primary splits. `paper.prepare_sos` selects ten evenly spaced annotated frames per sequence across 20 sequences. It checks 800 files against [the SOS manifest](protocol/sos.csv). Keep SOS separate from the 130 primary images used for the four-dataset averages and AP decomposition.

### Complete the weights directory

Keep SAM-H and RbA from section 2. The following paths are **relative to `vendor/weights/`**. Save each file under the specified local name. A Google Drive link can open a preview page. Use its download control and keep the original binary file. Only the OpenCLIP initialization needs conversion. Use the corresponding provider's terms and access procedures. The [weight manifest](protocol/weights.csv) lists file sizes and hashes.

| Model | Download | Required local name |
|---|---|---|
| SAM-B | [ViT-B](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) | `sam_vit_b_01ec64.pth` |
| MobileSAM | [TinyViT](https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt) | `mobile_sam.pt` |
| Mask2Anomaly | [Shared SMIYC, Fishyscapes and RoadAnomaly checkpoint](https://drive.google.com/file/d/1MyXGDL51A9CXK_Sh7huGtcJ4EB8nqci-/view), 369,864,869 bytes | `best_contrastive.pth` |
| UNO | Rename `model_0001999_uno.pth` from [K+2 with ADE20K negatives](https://drive.google.com/file/d/1ablD-t34MXcP-oSSzSq0-TNz0AxKtp_m/view?usp=sharing) | `uno_ade20k.pth` |
| UEM D-D | [D-D](https://github.com/NazirNayal8/UEM-likelihood-ratio/releases/download/model-weights/d_d.ckpt) and [linear-segmentor](https://github.com/NazirNayal8/UEM-likelihood-ratio/releases/download/model-weights/linear-segmentor) | `uem/d_d.ckpt` and `uem/linear-segmentor.ckpt` |
| UEM backbone | [DINOv2 ViT-B/14 with registers](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) | `dinov2_vitb14_reg4_pretrain.pth` |
| UGainS | [NLS `rude0fhk.ckpt`](https://omnomnom.vision.rwth-aachen.de/data/ugains/rude0fhk.ckpt) | `ugains_rude0fhk.ckpt` |
| PanOoS | Rename the [panorama `model_final.pth`](https://drive.google.com/file/d/1SnJxVJYuRsqrL9IU2daMFfzPSxt_4ybB/view?usp=drive_link) | `pos_public_panorama.pth` |
| PanOoS initialization | [OpenCLIP ConvNeXt-L 320](https://huggingface.co/laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/resolve/654d0f80ff73c58e7281a3ca7dc425589049e2e1/open_clip_model.safetensors) | `open_clip_model.safetensors` → `open_clip_init.pt` via `paper.prepare_pos` |
| FlowCLAS | [Cityscapes model](https://drive.google.com/file/d/1fib2SWMH6oLMj7jerdiYuHh39Ka31Ldd/view) and [REIN backbone](https://drive.google.com/file/d/1MauDl9xCiW0nW_nt8i4odf00vkWzjLEv/view) | `best_cityscapes.ckpt` and `rein_dinov2l_city.pth` |
| FlowCLAS backbones | [DINOv2 ViT-L/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) and [SAM 2.1 Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `dinov2_vitl14_pretrain.pth` and `sam2.1_hiera_large.pt` |

### Build and run inside the container

Start the [GPU container](#start-the-gpu-container-once) from section 2 if you skipped the first experiment. Allow space for the five Python environments (about 23 GiB in the test), the 16 model files (14.63 GB), CUDA, package caches, datasets and generated arrays. Full-resolution sorting and exact bootstrap draws can require substantial host RAM and time. Use a single visible GPU for comparable timings. On a multi-GPU machine replace `--gpus all` with `--gpus device=0` when creating the container.

```bash
bash scripts/bootstrap-linux.sh full
bash scripts/setup.sh full
vendor/env/pos/bin/python -m paper.prepare_pos
vendor/env/sam/bin/python -m paper.prepare_primary data/Validation_Dataset.zip
vendor/env/sam/bin/python -m paper.prepare_sos data/sos.zip --root data
vendor/env/sam/bin/python -m paper.preflight full
bash scripts/run.sh full study01
```

If the four primary directories are already in place, skip `prepare_primary`. `paper.prepare_pos` verifies the official OpenCLIP input, converts its 543 tensors on CPU, and checks the resulting file against the paper fingerprint. Keep space for both copies. A renamed `.bin` or `.safetensors` file fails this check. An existing valid `open_clip_init.pt` is reused. If the selected SOS files are already extracted under `data/street_obstacle_sequences/`, skip `prepare_sos`. Expect 16 verified checkpoints plus `config.yaml` and five validated counts of 10, 30, 30, 60 and 200. Setup creates environments for SAM/evaluation, RbA and related models, UEM, PanOoS and FlowCLAS. The runner chooses the interpreter for each step.

To split the work into stages, **replace the last command** above with the following. Keep the same run ID throughout and complete each stage before proceeding.

```bash
bash scripts/run.sh generate study01
bash scripts/run.sh evaluate study01
bash scripts/run.sh controls study01
bash scripts/run.sh measure study01
bash scripts/run.sh tables study01
bash scripts/run.sh audit study01
```

| Under `runs/study01/` | What to check |
|---|---|
| `inputs/` | Newly generated masks and native score maps, stored separately from raw inputs |
| `primary/`, `sos/`, `distance/`, `risk/` | Pooled metrics, 16 AP decompositions, SOS and distance diagnostics |
| `examples/`, `audit/` | Figures 2–3 and 4–6, respectively |
| `spatial/`, `operators/`, `overlap/`, `sensitivity/`, `matched/`, `transfer/` | Controlled comparisons, including UGainS and the two RA transfer experiments |
| `exact/`, `histogram/`, `timing/` | Paired resampling and 13 fresh timing configurations |
| `local_tables/comparison.csv` | Each cell in `table1.csv` through `table7.csv`, annotated by source and match at printed precision |
| `audit/summary.json`, `audit/metric_differences.csv`, `audit/run_check.csv` | Strict comparison, AP/FPR₉₅ differences in percentage points, and detailed diagnostics |

### Interpret a difference or recover a run

- **Input error**. Match the paths above exactly, including the RbA YAML, and rerun `paper.preflight`. A matching filename elsewhere cannot substitute for the adapter path.
- **Setup error**. Inspect the first failing build. Retry `bash scripts/setup.sh STAGE` using `sam`, `rba`, `extras`, `uem`, `pos` or `flow`. Use `MAX_JOBS=2 bash scripts/setup.sh rba` if compilation exhausts host RAM. UEM builds its CUDA operator before installing its requirements. Keep the five environments separate.
- **Interrupted run**. Use a new ID to regenerate all inputs. To reuse verified partial outputs, see [per-stage commands](docs/repeat.md). Later stages can be repeated for an existing full run.
- **Audit result**. Only the final audit uses exit `0` for agreement within `1e-7`, `1` for a completed comparison with differences and `2` for an incomplete comparison. Read the new `summary.json` before interpreting a nonzero status. A failure earlier in the run is a separate error. Tables are written before the audit. The strict check also covers curve coordinates and score counts, which can change even when rounded metrics agree.

**Validation scope.** The official source files matched the expected hashes for all 16 checkpoints after preparation. Re-evaluation from the original predictions and labels matched 544 experimental table cells. Fresh GPU runs covered AT with all four primary detectors and RA with both transfer models, plus smaller checks on the other splits. Some metrics differed by 0.01–0.03 percentage points at printed precision. The new GPU runs cover a subset of the 330 images and mask configurations. See [validation details](docs/archive.md) for the boundaries of each check.

## Use MaskMean on one image

The postprocessor and exact evaluation depend only on NumPy. Scores are floating-point arrays with higher values indicating stronger anomaly evidence. Masks are binary arrays in generator order.

```python
import numpy as np
from maskmean import maskmean, evaluate

scores = np.array([[0.2, 0.9, 0.5, 0.1]], dtype=np.float32)
masks = np.array([[[1, 1, 1, 0]], [[0, 1, 1, 0]]], dtype=bool)
refined = maskmean(scores, masks)
np.testing.assert_allclose(refined, [[0.2, 0.7, 0.7, 0.1]])
gt = np.array([[0, 1, 1, 255]], dtype=np.uint8)
print(evaluate(refined, gt))
```

For an NPZ with `score` (H × W), `masks` (N × H × W) and optional `gt` or `quality`, run the following.

```bash
python -m maskmean apply input.npz --out runs/output.npz
```

The output contains the updated `score` and the disjoint region map `ids`. Label 0 means uncovered. See [maskmean/core.py](maskmean/core.py) for aggregation, [maskmean/evaluation.py](maskmean/evaluation.py) for exact metrics and [maskmean/bootstrap.py](maskmean/bootstrap.py) for paired resampling.

## Primary results

Values are percentages. Each dataset contributes equally to the average. FPR₉₅ uses the first threshold at which recall reaches or exceeds 95%.

| Detector | Base AP ↑ | MaskMean AP ↑ | Base FPR₉₅ ↓ | MaskMean FPR₉₅ ↓ |
|---|---:|---:|---:|---:|
| M2A | 89.59 | 91.36 | 4.60 | 3.49 |
| RbA | 88.68 | 87.42 | 9.81 | 4.99 |
| UNO | 88.95 | 89.71 | 3.41 | 2.55 |
| UEM D-D | 93.14 | 96.27 | 5.08 | 2.90 |

Across the 130 primary images, FPR₉₅ fell in all 16 detector–dataset comparisons and pooled AP rose in 12. [The FS Static image 7 example](docs/figure4.png) shows why a better within-image ranking can coincide with a smaller contribution to pooled AP.

The held-out Street Obstacle Sequences (SOS) evaluation uses 200 frames from 20 sequences. Its distance analysis follows the same obstacles across views. At 1% pooled road-pixel FPR, far-band recall fell for all four detectors. The paper treats these operating points and AP as separate outcomes.

## Repository map

| Path | Contents |
|---|---|
| [scripts/](scripts/) | Install the environments, run the first experiment or launch each study stage |
| [environments/](environments/) | Additional pinned dependencies for the RbA and FlowCLAS stacks |
| [maskmean/](maskmean/) | Postprocessing, proposal generation, score adapters, metrics and CLI |
| [paper/](paper/) | Offline reporting, full-resolution evaluation, controlled comparisons and plots |
| [protocol/](protocol/) | Exact splits, resampling multiplicities, upstream revisions and checkpoint fingerprints |
| [results/](results/) | Numeric observations, summaries and explicitly identified reference values |
| [tests/](tests/) | Numerical tests, generated fixtures and the printed-cell reference |

Use each dataset and model under its provider's terms. For attribution, see [upstream projects](protocol/upstream.csv) and [the data and model guide](docs/inputs.md).
