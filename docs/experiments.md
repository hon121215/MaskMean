# Experiment recipes

For stages that coordinate these commands and export your own tables and plots, see [Repeating the MaskMean experiments](repeat.md).

For a first run with one detector, see the [AT walkthrough](first-run.md). For all comparisons, run these commands from the checkout after following the [input guide](inputs.md). `data` and `vendor` are example local paths. Commands write results below `runs/`. Choose a different output folder for each configuration. All comparisons reuse the same fixed image order and bootstrap draws. For `bash scripts/run.sh generate study01` outputs, substitute `--root runs/study01/inputs` for `--root data`. Use [the interpreter for each model](inputs.md#setup-and-environment-selection) for inference and timing, and the SAM interpreter for evaluation.

## Tables 1, 3 and 7 · Primary evaluation

```bash
python -m paper.rerun --root data --split primary --out runs/primary
python -m paper.rerun --root data --split primary --providers rba --bootstrap exact --out runs/rba-exact
python -m paper.rerun --root data --split primary --providers rba --bootstrap histogram --out runs/rba-binned
```

The first command processes all four providers and all four primary datasets, and computes the image-level AP attribution. The other two show how to rerun the paired bootstrap for a single detector. Omit `--providers rba` to process all four. The pooled file contains AP, FPR₉₅, attained recall, the previous threshold's rates, tie-block sizes and the number of distinct scores. The arithmetic mean gives equal weight to datasets. Unrounded results drive every difference and mean.

For one split, including the UEM Gaussian comparison and the leave-one-out diagnostic, use

```bash
python -m maskmean evaluate --root data --dataset FS_Static --provider rba --operators base mean --attribution --leave-one-out --out runs/fs-rba
python -m maskmean evaluate --root data --dataset SMIYC_AT --provider uem_dd --operators gaussian mean --bootstrap exact --out runs/at-gauss
```

The first operator is the reference when using `--bootstrap`. For the second command, `mean_minus_gaussian.json` reports the paired difference interval in percentage points. To combine four paired experiments, supply all four draw files in the same dataset order on both sides.

```bash
python -m maskmean contrast \
  --left runs/rba-exact/rba/{SMIYC_AT,SMIYC_OT,FS_Static,RA}/mean_draws.npy \
  --right runs/rba-exact/rba/{SMIYC_AT,SMIYC_OT,FS_Static,RA}/base_draws.npy \
  --out runs/rba-exact/contrast.json
```

### Metric conventions

- At each distinct threshold include **all ties**. AP is the sum of the recall increments multiplied by precision after admitting each group. FPR₉₅ uses the first group that brings recall to at least 95%. No interpolation is applied here.
- For each positive image and each distinct anomaly score, compute precision with local pixels only, after adding other images' positives, after adding their negatives and with all pixels. The two cross-image terms average marginal changes over both entry orders. Weight by positive tie counts divided by all positives. This yields `pooled AP = W + C_A + C_N`. Subtract the two variants term by term. An image without anomalies still contributes normal pixels to global precision.
- The primary histogram bootstrap uses 262,144 target bins defined by equally spaced score ranks, merges duplicate boundaries and resamples whole images. The exact routine operates at all distinct positive levels with multiplicity weights. It never samples individual pixels. The two methods use 2,000 identical draws per split. Percentile CIs are exploratory, conditional on sampled scenes and unadjusted for multiple comparisons.
- Exact bootstrap cost grows with the number of distinct positive scores. Run one provider and split at a time when constrained by RAM. Consider setting `OPENBLAS_NUM_THREADS=2` and `OMP_NUM_THREADS=2`. For a fast point estimate leave off `--bootstrap`. Global sorting of full-resolution pixels can require several GB of host memory.

## Table 2 · Spatial, operator and ordering controls

```bash
python -m paper.controls spatial --root data --out runs/spatial
python -m paper.controls operators --root data --out runs/operators
python -m paper.controls overlap --root data --out runs/overlap
```

Each command accepts `--provider rba` or another single provider. The outputs include per-dataset `scores.csv` and equal-dataset `averages.csv`. The CLI supports individual controls as well.

| Control | Implementation |
|---|---|
| Gaussian | OpenCV 7 × 7, σ = 1, reflected edges |
| SLIC | RGB to Lab, compactness 10, ten iterations, connectivity, no pre-smoothing, 1,000 requested segments or one per nonempty SAM region |
| SLIC covered | Intersect SLIC segments with the SAM union, keep uncovered native scores |
| Region rule | Mean, median, maximum, 75th and 90th percentiles, blends with weight 0.25, 0.50 or 0.75 on the mean, and the 20-bin mode control |
| Ordering | Small-first, large-first or decreasing predicted IoU followed by decreasing original area. Preserve generator order for exact ties. |
| Offset | Subtract the minimum native score over the detector–dataset pair before addition |
| Matched ties | Place MaskMean's ordered block sizes on the native ranking and snap cuts to the nearest native score boundary, with lower index winning exact ties |

`mean` and `add` use stable row-major float32 means on fixed masks. `mean64` and `add64` reproduce an earlier accumulator used in NLS, spatial and offset controls, with a float64 weighted sum cast to float32. The 20-bin rule chooses the first most populated bin. It averages values in `[lo, hi)` and replaces values strictly below `lo` or above `hi`, preserving the archived edge convention.

## Table 4 · Controlled comparisons and transfer

Generate RbA scores and the default automatic masks first. In the UGainS environment, export retained proposals and both guided score maps.

```bash
for d in SMIYC_AT SMIYC_OT FS_Static RA; do
  python -m maskmean infer --root data --vendor vendor --provider ugains_rba --dataset "$d"
  python -m maskmean infer --root data --vendor vendor --provider ugains_nls --dataset "$d"
done
python -m paper.controls matched --root data --out runs/matched
python -m paper.matched --root data --out runs/matched-exact
```

- UGainS uses 50 farthest-point prompts, threshold −0.15 with upstream fallback −15, IoU suppression at 0.7 and no camera mask. Detector inputs use 1024 × 2048 and SAM uses 512 × 1024. Bilinear interpolation restores scores and nearest-neighbor interpolation restores retained masks.
- `ugains_rba` stores the fused score and `guided` proposals. `ugains_nls` also exports `nls` for independent image-only replacement. Within each mask source, both operators use the same small-first partition. Addition sums the native and regional scores only at covered pixels.
- The two dense reconstructions use all automatic proposals before assignment. Rank by mean RbA score, suppress overlaps above 0.7 IoU and sum retained means per pixel. For the sum alone, leave uncovered pixels at zero. For the fused reconstruction, replace zero sums with −1 before adding the native score. This follows the [zero-score setting](https://github.com/kumuji/ugains/blob/82c0c6dee0e5f264316afc154fcbc5fb9e228b9d/ugains/conf/model/sam_sampling.yaml#L9) and [fusion step](https://github.com/kumuji/ugains/blob/82c0c6dee0e5f264316afc154fcbc5fb9e228b9d/ugains/models/sam_sampling.py#L349-L353) in the guided UGainS implementation. The dense versions are controlled reconstructions using the same RbA inputs and SAM-H proposals as MaskMean. Use the reference PyTorch CPU sort for exact ordering of tied proposal scores.
- `paper.matched` computes seven paired contrasts on AP and FPR₉₅ for four datasets and their average. The 2 × 2 interaction is the difference between the automatic and guided replacement effects.
- S2M is a published reference from Zhao et al., *Segment Every Out-of-Distribution Object* (CVPR 2024). The RPL+CoroCL row contains AuPRC and FPR₉₅ for AT and OT only. Unreported cells stay blank.

For RoadAnomaly transfer, run each provider in its own environment. POS uses the public panoramic weights. FlowCLAS uses the official Cityscapes detector with its SAM 2.1 correction and batch size two, then applies the same image-only MaskMean partition.

```bash
python -m maskmean infer --root data --vendor vendor --provider pos --dataset RA
python -m maskmean infer --root data --vendor vendor --provider flowclas --dataset RA
python -m paper.controls transfer --root data --out runs/transfer
python -m maskmean evaluate --root data --dataset RA --provider flowclas --bootstrap exact --out runs/flowclas-ci
```

## Table 5 · SAM sensitivity and fresh timing

```bash
for cfg in h32 h16 h64 h_iou84 h_iou92 h_stab90 h_stab98 sam_b mobile; do
  for d in SMIYC_AT SMIYC_OT FS_Static RA; do
    python -m maskmean masks --root data --weights vendor/weights --dataset "$d" --masks "$cfg"
  done
done
python -m paper.controls sensitivity --root data --out runs/sensitivity
```

For the cost experiment use a fresh process per provider and variant. The timing environment must also have the corresponding SAM package installed. Repeat for `m2a`, `rba`, `uno` and `uem_dd`. Only RbA has a separate UGainS timing run.

```bash
for cfg in base h32 mobile ugains; do
  python -m maskmean time --root data --vendor vendor --provider rba --masks "$cfg" --out "runs/timing/rba/$cfg"
done
```

The paper used a shared RTX 6000 Ada. The program performs two warmups, selects the first, middle (rounded down) and last item of each ordered split, then runs three passes for 36 synchronized measurements. Durations include RGB decoding through postprocessing and exclude initialization and output writing. Report the median, 95th percentile and maxima of allocated and reserved GPU memory in GiB. Expect timing differences across systems. See `paper.tables.timing` for aggregation.

## Table 6 · Held-out sequences

```bash
python -m paper.rerun --root data --split SOS --bootstrap exact --out runs/sos
for m in m2a rba uno uem_dd; do
  python -m maskmean distance --root data --provider "$m" --out "runs/distance/$m"
  python -m maskmean mixed --root data --provider "$m" --dataset SOS --out "runs/risk/$m"
done
```

Resample whole sequences and use the same draw for both methods. Within each object, rank views from far to near. The normalized midrank is the number of larger depth codes plus half the number of equal codes, divided by the object's observation count. Assign the resulting ranks to thirds. Each of the 26 objects contributes to every band.

At 1% pooled road-pixel FPR, interpolate the fraction of the boundary tie needed for **each method**. Fix this operating point across bands and resamples. Compute view recall, average within object and band, then average objects equally. This distance statistic differs from FPR₉₅. `mixed` estimates how well region score dispersion discriminates regions whose anomaly mean falls. Its AUROC requires labels. It is a diagnostic, not a deployment gate.

## Figures and regional diagnostics

```bash
python -m paper.examples --root data --figure 2
python -m paper.examples --root data --figure 3
python -m maskmean geometry --root data --dataset FS_Static --out runs/geometry/FS
python -m maskmean mixed --root data --provider rba --dataset FS_Static --out runs/mixed/FS
python -m paper.reproduce --plots
```

The [workflow in the README](../README.md) summarizes Figure 1. Figure 2 uses AT 4, OT 16, FS 4, RA 43 and sequence 004 frame 456. Regenerated panels use shared native display quantiles per pair. Figure 3 uses FS 23 and 26. Its best-mask selection uses GT for analysis only. IoU is computed before cropping on valid pixels. Layout, crops and color scaling may differ from the manually composed panels.

The `paper.reproduce --plots` command always draws Figures 4–6 from the archived threshold counts, region counts and high-recall coordinates. It does not consume new evaluation outputs. To draw all three panels from the latest run, use `python -m paper.check_run --primary runs/primary --root data --plots`. The [AT walkthrough](first-run.md) demonstrates recomputing one row of Figure 5 from new masks. For new computations, `evaluate --attribution` on RbA and FS exports image 7 threshold counts. `geometry` exports component and region data, and `evaluate` writes 201 target-recall points from 90% to 100%. The threshold selected for each point admits a full tied group, so attained recall can jump. The plots omit connecting segments across these gaps.
