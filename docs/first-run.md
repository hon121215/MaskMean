# RbA on SMIYC AT

This walkthrough follows the [container setup and input links in the README](../README.md#2-run-one-gpu-experiment). Run the commands below in the container from `/study`. Place the validation ZIP, two checkpoints and the configuration at the paths in the README. Skip `prepare_primary` if AT is already extracted.

## 1. Check the software and inputs

```bash
bash scripts/bootstrap-linux.sh first
bash scripts/setup.sh first
vendor/env/sam/bin/python -m paper.prepare_primary data/Validation_Dataset.zip --scope first
vendor/env/sam/bin/python -m paper.preflight first
```

Expect a successful check of two weights, `config.yaml` and ten labeled pairs. The model check verifies the paths that the adapters actually use. A correct file under an extra ZIP extraction folder will fail. The manifest in [primary.csv](../protocol/primary.csv) identifies the exact image bytes and the label array after decoding.

## 2. Run from the ten images

```bash
bash scripts/run.sh first at01
```

The command creates a run folder with its own masks and score arrays. It uses the pinned SAM-H automatic generator, a 32 × 32 point grid and batches of 32. RbA uses its own upstream preprocessing. The evaluator resolves overlaps using smaller original proposals first and averages native scores over the resulting regions. It preserves every uncovered score. Label 255 is ignored during evaluation.

To inspect each step, the following is the **manual alternative** using a different folder. Use it if you need to rerun a single stage. The `mkdir` command should create a fresh folder.

```bash
mkdir -p runs
mkdir runs/manual01
mkdir runs/manual01/inputs
ln -s "$PWD/data/RoadAnomaly21" runs/manual01/inputs/RoadAnomaly21
out=runs/manual01
root=$out/inputs
sam=vendor/env/sam/bin/python
rba=vendor/env/rba/bin/python
"$sam" -m maskmean masks --root "$root" --dataset SMIYC_AT --weights vendor/weights --masks h32
"$sam" -m paper.check_masks --root "$root" --dataset SMIYC_AT --out "$out/masks.csv"
"$sam" -m maskmean geometry --root "$root" --dataset SMIYC_AT --out "$out/geometry"
"$rba" -m maskmean infer --root "$root" --vendor vendor --dataset SMIYC_AT --provider rba
"$sam" -m maskmean evaluate --root "$root" --dataset SMIYC_AT --provider rba --attribution --out "$out"
```

The score exporter replaces the specified detector's previous output at the same paths. The mask exporter skips existing masks unless given `--overwrite`. When comparing environments, use a new output ID for each experiment.

## 3. Inspect mask coverage and Figure 5

The original and test runs produced 801 proposals each. A total of 776 regions contained at least one labeled pixel. Eight of ten images had differences in at least one mask statistic. See `delta_covered_pixels` in `runs/at01/masks.csv`. This is a change in total covered area. It does not count every pixel whose assignment changed.

```bash
vendor/env/sam/bin/python - <<'PY'
from maskmean.diagnostics import BINS, fraction_histogram
from maskmean.io import read

counts = fraction_histogram(read("runs/at01/geometry/regions.csv"))
print("Regions with labels", counts[:, 0].sum())
for title, x in zip(("Regions", "Covered anomaly pixels"), counts[:, :2].T):
    print(title, dict(zip(BINS, (100 * x / x.sum()).round(3).tolist())))
PY
```

| Figure 5 on AT | 0 | (0, .1] | (.1, .5] | (.5, .9] | (.9, 1) | 1 |
|---|---:|---:|---:|---:|---:|---:|
| Regions (%) | 63.7 | 9.0 | 0.6 | 0.6 | 7.7 | 18.3 |
| Covered anomaly pixels (%) | 0 | 0.3 | <0.1 | 0.1 | 63.4 | 36.2 |

Each column groups regions by their anomaly fraction among labeled pixels. The second row counts the fraction of all covered anomaly pixels in each group.

## 4. Compare the pooled metrics

```bash
cat runs/at01/metrics.csv
```

| Method | Paper AP / FPR₉₅ (%) | Fresh RTX 3060 AP / FPR₉₅ (%) | Attained recall (%) |
|---|---:|---:|---:|
| `base` | 81.39 / 31.70 | 81.39 / 31.67 | 95.000 |
| `mean` | 82.22 / 15.65 | 82.22 / 15.65 | 95.085 |

These metrics rank all valid pixels from the ten images together. At the selected threshold, all tied scores enter together. See `prev_recall`, `recall` and `block_pos` to inspect the jump. The `base_curve.csv` and `mean_curve.csv` files hold the high-recall curves, and the two `*_attribution.csv` files report per-image contributions.

The project was tested on a fresh Ubuntu 22.04 GPU container. Two complete runs of the launcher gave identical metric and mask-statistic CSVs on that system. A third run with newly downloaded data and checkpoints reproduced both files. The change in Base FPR₉₅ was already present in RbA's native scores. Check the detector configuration and preprocessing first if Base differs. If only MaskMean differs, compare proposal coverage, assignment order and generator settings. [Validation details](archive.md#validation-scope) record the broader checks.
