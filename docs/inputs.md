# Data, masks and detector inference

Use the numeric archive first if you only need to inspect a result. This guide covers full-resolution execution. Assume commands run from the repository root. Shell loops use Bash. The data and vendor roots can be on a separate drive.

## 1. Match the study inputs

| CLI key | Data | Images | Local folder in `data/` |
|---|---|---:|---|
| `SMIYC_AT` | SegmentMeIfYouCan AnomalyTrack validation | 10 | `RoadAnomaly21` |
| `SMIYC_OT` | SegmentMeIfYouCan ObstacleTrack validation | 30 | `RoadObsticle21` |
| `FS_Static` | Fishyscapes Static | 30 | `fs_static` |
| `RA` | RoadAnomaly | 60 | `RoadAnomaly` |
| `SOS` | Street Obstacle Sequences | 200 | `street_obstacle_sequences` |

For a first run on ten images, see [RbA on SMIYC AT](first-run.md). Get the [anomaly validation bundle](https://drive.google.com/drive/folders/1eQhmPbKSZrN1AsieY9KFchfll7XC1_SF?usp=share_link) used for the four primary sets. See [Mask2Anomaly's validation data instructions](https://github.com/shyam671/Mask2Anomaly-Unmasking-Anomalies-in-Road-Scene-Segmentation), [SegmentMeIfYouCan](https://segmentmeifyoucan.com/) and [Fishyscapes](https://fishyscapes.com/). Save `Validation_Dataset.zip` in `data/` and run `python -m paper.prepare_primary data/Validation_Dataset.zip` with the CPU or SAM interpreter. To extract only AT, add `--scope first`. The helper discards unrelated folders and checks every selected pair. When manually extracting, place the four split folders directly under `data/` without the `Validation_Dataset/` prefix. The OT folder spelling matches the bundle. Keep the original filenames and extensions. The 30 FS images include ten without valid positive pixels. Use all 30 for pooled evaluation.

```text
data/
  RoadAnomaly21/
    images/0.png
    labels_masks/0.png
  RoadObsticle21/images/0.webp
  RoadObsticle21/labels_masks/0.png
  fs_static/images/0.jpg
  fs_static/labels_masks/0.png
  RoadAnomaly/images/0.jpg
  RoadAnomaly/labels_masks/0.png
```

[primary.csv](../protocol/primary.csv) fixes the file order, size, image SHA-256, normalized label-array SHA-256 and pixel counts. Keep the lexicographic order when applying the archived draw matrices. Label 0 denotes normal, 1 anomaly and 255 ignored. RA label 2 is also mapped to 1. The label hash covers the normalized 2D uint8 array in C order.

Get `sos.zip` from [Zenodo record 7144906](https://doi.org/10.5281/zenodo.7144906). This archive's MD5 is `31f87cc93d93ada73cd39ca86af84b6f`. The helper checks the member list against [sos.csv](../protocol/sos.csv), validates the RGB, semantic, instance and depth file hashes for all 200 frames and extracts only the RGB, semantic, instance and depth files for those frames.

```bash
python -m paper.prepare_sos /path/to/sos.zip --root data
for d in SMIYC_AT SMIYC_OT FS_Static RA SOS; do
  python -m maskmean verify --root data --dataset "$d"
done
```

The 20 sequences contain 1,129 annotated frames. Given `n` sorted annotations in one sequence, take zero-based indices `floor(j * (n-1) / 9)` for `j=0,...,9`. Preserve leading zeros. Semantic IDs 0, 254 and 255 mean road, obstacle and ignored. The SOS split is evaluated separately, without changing detector or SAM settings.

## 2. Supply caches or generate them

The launcher creates these same subdirectories under `runs/RUN_ID/inputs/`. The manual CPU path accepts your own aligned outputs. Use native float32 scores before any visualization, normalization or color mapping. Use the model's original anomaly direction. A higher number must indicate a more anomalous pixel. Scores must be finite at **all** pixels. Mask means include ignored pixels and the evaluator excludes them afterwards.

```text
data/
  scores/rba/SMIYC_AT/0.npy
  scores/rba/SOS/sequence_004/000456.npy
  masks/h32/SMIYC_AT/0.npz
  masks/h32/SOS/sequence_004/000456.npz
```

Each `.npy` has shape `(H,W)`. Each `.npz` accepts `masks` of shape `(N,H,W)` in original proposal order, with 0/1 or Boolean values. Store `quality` of shape `(N,)` for quality-first. The built-in exporter packs each flattened mask with NumPy `packbits` and stores `packed` and `shape` instead of `masks`. Both formats are supported without pickle. For a resolved small-first partition, store only `ids` in the NPZ. The array must be an aligned nonnegative integer map with zero for uncovered pixels. Use compact region labels. Reconstructing raw proposals or changing overlap order is impossible from these labels. Keep the original proposal cache for alternate orders and Figure 3. The loader validates shapes during postprocessing. Use separate root folders when changing input preparation or checkpoints.

```python
from maskmean.io import samples

item = samples("data", "protocol", "SMIYC_AT")[0]
# Supply arrays from your own inference pipeline.
item.save_score("rba", score)
item.save_masks("h32", masks, quality=predicted_iou)
```

Old `guided` proposal files at the UGainS inference resolution of 1024 × 2048 can be used directly. The reader warns once and applies nearest-neighbor resizing to match the RGB dimensions before partitioning. It leaves the source intact. Other mismatched shapes, SAM proposals and preassigned ID maps still require pixel alignment. New UGainS exports already use the image dimensions.

## 3. Use pinned upstream models

The CPU requirements cover analysis and plotting. GPU inference depends on several incompatible upstream projects. Use a separate environment for each provider as needed, with this checkout on the Python path. Install the upstream inference dependencies, including native CUDA extensions where required. Only load trusted code and checkpoints. Some official scripts expose inference through their evaluation loop. The adapters select the corresponding definitions or score-producing statements from the local checkout.

[upstream.csv](../protocol/upstream.csv) lists the Git commits. This helper checks out named projects under `vendor/src/`. It does not install packages or download model weights. Running it again checks existing checkouts and leaves local changes in place.

```bash
python -m paper.upstream SAM Mask2Anomaly RbA UNO UEM Detectron2 --vendor vendor
# Optional control experiments
python -m paper.upstream MobileSAM UGainS POS FlowCLAS DINOv2-FlowCLAS SAM2 --vendor vendor
```

The [README](../README.md#complete-the-weights-directory) lists the model downloads and required local names. `python -m paper.preflight full` verifies the five splits, 16 checkpoints and the RbA configuration together. `python -m maskmean weights --weights vendor/weights --require-all` checks the same model layout independently. Without `--require-all` it checks recognized weights it finds. Use `paper.preflight first` when testing only AT.

| Provider | Checkpoint or configuration | Adapter notes |
|---|---|---|
| [SAM](https://github.com/facebookresearch/segment-anything) | `sam_vit_h_4b8939.pth`, optionally `sam_vit_b_01ec64.pth` | Full RGB image, original resolution masks |
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | `mobile_sam.pt` | TinyViT registry key `vit_t` |
| [M2A](https://github.com/shyam671/Mask2Anomaly-Unmasking-Anomalies-in-Road-Scene-Segmentation) | `best_contrastive.pth` | ResNet-50, native refinement and horizontal flip |
| [RbA](https://github.com/NazirNayal8/RbA) | `rba/swin_l_1dl_rba_ood_map_coco/{model_final.pth,config.yaml}` | Swin-L, upstream input transforms and `get_RbA` |
| [UNO](https://github.com/matejgrcic/Open-set-M2F) | `uno_ade20k.pth` | ADE20K, official DenseOODDetectionEvaluatorUNO score |
| [UEM D-D](https://github.com/NazirNayal8/UEM-likelihood-ratio) | `uem/d_d.ckpt`, `uem/linear-segmentor.ckpt` | Keep `dinov2_vitb14_reg4_pretrain.pth` at the weight root. The UEM stage prepares its Hub cache |
| [UGainS](https://github.com/kumuji/ugains) | SAM-H and, for NLS, `ugains_rude0fhk.ckpt` | Build upstream deformable attention and pointnet2 operators |
| [PanOoS](https://github.com/MengfeiD/PanOoS) | `pos_public_panorama.pth`, `open_clip_init.pt` | Use released CLIP initialization and the project's `ckpts/clip_1dl_rba_ood_map_coco/config.yaml` |
| [FlowCLAS](https://github.com/TRAILab/FlowCLAS) | `best_cityscapes.ckpt`, `rein_dinov2l_city.pth`, `dinov2_vitl14_pretrain.pth` and `sam2.1_hiera_large.pt` | Use the released Cityscapes environment with DINOv2 and SAM 2.1. The adapter creates a local backbone symlink on Linux. |

### Setup and environment selection

Use `bash scripts/bootstrap-linux.sh full` and `bash scripts/setup.sh full` in the [development container](../README.md#start-the-gpu-container-once). The former runs apt and creates the Python installations. The latter creates the isolated environments. For manual commands use the interpreter in the last column instead of `python`. The launcher does this for you.

| Setup stage | Stack and dependencies | Interpreter |
|---|---|---|
| `sam` | Python 3.11, PyTorch 2.1.2 + cu121, SAM, CPU evaluation | `vendor/env/sam/bin/python` |
| `rba` | Python 3.11, PyTorch 2.1.2 + cu121, Detectron2, RbA extensions, WebP and OOD metrics | `vendor/env/rba/bin/python` |
| `extras` after `rba` | M2A, UNO, MobileSAM, UGainS deformable attention and pointnet2 | `vendor/env/rba/bin/python` |
| `uem` | Python 3.11, PyTorch 2.2.0 + cu118, local attention operator, SAM and MobileSAM | `vendor/env/uem/bin/python` |
| `pos` after `rba` | RbA native libraries with local timm 1.0.9, OpenCLIP 2.24.0 and protobuf 6.33.6 | `vendor/env/pos/bin/python` |
| `flow` | Python 3.10, PyTorch 2.7.1 + cu128, timm 1.0.20, FlowCLAS, DINOv2 and SAM 2.1 | `vendor/env/flow/bin/python` |

For the first example, use `first` in place of `full` for both scripts. For an individual installation retry, use `bash scripts/setup.sh uem` or the relevant stage name after bootstrapping. `MAX_JOBS` defaults to 4. On a preconfigured Ubuntu host, `setup.sh` can use `python3.11` and `python3.10` on PATH and the toolkits at `CUDA121_HOME` and `CUDA118_HOME`. The container is the tested path.

- **UEM D-D** uses the released `linear-segmentor` file renamed to `uem/linear-segmentor.ckpt` alongside `uem/d_d.ckpt`. The build uses CUDA 11.8 and the NVIDIA wheel headers for `cusparse.h` before installing the upstream requirements. The `MultiScaleDeformableAttention` package comes from that local build. Place `dinov2_vitb14_reg4_pretrain.pth` directly under `vendor/weights/`. [paper.uem_cache](../paper/uem_cache.py) prepares the exact DINOv2 Python sources at revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` in a dedicated Hub directory and links the checkpoint. Run `vendor/env/uem/bin/python -m paper.uem_cache` to restore this setup. FlowCLAS uses its own checkout revision.
- **PanOoS** uses the original panorama model and the [pinned OpenCLIP safetensors file](https://huggingface.co/laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/resolve/654d0f80ff73c58e7281a3ca7dc425589049e2e1/open_clip_model.safetensors). Save the latter as `vendor/weights/open_clip_model.safetensors` and run `vendor/env/pos/bin/python -m paper.prepare_pos`. The adapter needs the PyTorch serialization used during evaluation. The converter verifies the original source and the final `open_clip_init.pt`. It refuses to overwrite a conflicting file. Keep both files until validation finishes.
- **UGainS** needs the RbA score maps for `ugains_rba`. The `ugains_nls` run exports the NLS scores used in the independent comparison. Both use SAM-H. For timing, the RbA and UEM environments include both SAM and MobileSAM.
- **FlowCLAS** uses the Cityscapes checkpoint, REIN backbone, ViT-L/14 and SAM 2.1. All four files belong at the weight root. Do not install its PyTorch, NumPy or timm versions in the RbA environment.

## 4. Generate and check proposals

```bash
python -m maskmean weights --weights vendor/weights
python -m maskmean masks --root data --dataset SMIYC_AT --weights vendor/weights --masks h32 --image 0
python -m paper.check_masks --root data --dataset SMIYC_AT --image 0
```

Append `--device cpu` for a CPU smoke test. Remove `--image 0` to process the complete split. By default cached masks are reused. Pass `--overwrite` when deliberately regenerating them. A proposal count match alone cannot establish pixel-level identity. [generator_masks.csv](../results/generator_masks.csv) contains original counts and covered fractions for 1,170 primary image–generator pairs.

```bash
for d in SMIYC_AT SMIYC_OT FS_Static RA SOS; do
  python -m maskmean masks --root data --dataset "$d" --masks h32 --weights vendor/weights
done
```

The default generates masks on a 32 × 32 point grid, with 32 prompts processed per batch. The predicted IoU and stability thresholds are 0.88 and 0.95. Other settings follow the pinned upstream automatic generator defaults. The [nine presets](../maskmean/sam_settings.json) are read by [generate.py](../maskmean/generate.py).

## 5. Export native scores

Run a separate process for each model and split. The commands write `data/scores/`. Existing score files at the same paths are replaced. The detector adapters require CUDA. Each uses its own upstream preprocessing. Scores are bilinearly aligned at the input resolution where necessary.

```bash
# Repeat in the appropriate environment for m2a, rba, uno and uem_dd.
model=rba
for d in SMIYC_AT SMIYC_OT FS_Static RA SOS; do
  python -m maskmean infer --root data --vendor vendor --provider "$model" --dataset "$d"
done
```

Use the [experiment recipes](experiments.md) after the input checks. See [validation scope](archive.md#validation-scope) for measured examples and limits on the fresh GPU tests.
