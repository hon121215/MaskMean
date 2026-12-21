# What the offline check reproduces

Run `python -m paper.reproduce --plots` from the repository root. This command works without external data and never contacts an inference server. It uses the numeric files in [results](../results/) and the splits in [protocol](../protocol/). For a fresh experiment use [the rerun commands](experiments.md).

## How to trace a value

Open `runs/paper/cells.csv` and filter by table, row and metric. The `value` column retains the available precision. The `printed` column applies the precision of that cell in the manuscript. The `source` field distinguishes archived observations, aggregated results, reported values and published values.

[tests/paper.json](../tests/paper.json) records the numeric cells in manuscript order and serves only as an expected output. [paper/tables.py](../paper/tables.py) constructs the rows. [paper/reproduce.py](../paper/reproduce.py) compares them. [paper/SHA256SUMS](../paper/SHA256SUMS) checks the original inputs before calculation. Changes to the source data require deliberate revalidation.

| Table | Cells | Inputs under `results/` and calculations |
|---|---:|---|
| 1 | 112 | `FPR95_tie_diagnostics.csv` provides pooled AP, FPR₉₅ and attained recall. The last two columns are equal-weight averages. |
| 2 | 120 | `spatial.csv`, `regional_operators.csv` and `assignment_detection_exact_archived.csv` supply split-level results. The 1,000-segment SLIC row is computed from the 16 entries in `slic1000_metrics.csv`. |
| 3 | 96 | `cross_image_AP_per_image.csv` gives the 960 positive-image records for four providers and two variants. The script computes image means, sums weighted contributions and subtracts Base from MaskMean. |
| 4 | 102 | `matched_ugains_dense.csv`, `nls.csv` and `transfer.csv` provide dataset-specific comparisons. Four S2M cells come from *Segment Every Out-of-Distribution Object* (CVPR 2024, pp. 3910–3920), using RPL+CoroCL. `matched_2x2_exact_CI.csv` supplies 70 paired contrasts for checking the text. |
| 5 | 78 | `timing_all_fresh.csv` contains 432 observations. `generator_performance.csv` covers nine proposal settings. The code recalculates the separate UGainS summary from 36 records in `ugains_separate_runs.csv` and checks `separate_timing.csv`. |
| 6 | 60 | `sos_point_and_threshold_check.csv` provides point estimates. Sequence intervals are recomputed from `paired_draws.npz` and checked against `sos_external_clustered.csv`. `sos_objects.csv` and `sos_thresholds.csv` allow recalculation of all band deltas and their sequence intervals. |
| 7 | 32 | `FPR95_tie_diagnostics.csv` provides counts of distinct valid scores in each pooled distribution. |

**Coverage.** The audit covers 596 empirical cells and four published S2M values. [reported_only.csv](../results/reported_only.csv) contains only those external references. S2M follows its original score source and protocol. Blank cells for unreported measurements and formatting are excluded from the 600.

## Secondary outputs

| Output | Interpretation |
|---|---|
| `diagnostics.json` | AP and FPR₉₅ sign counts, distinct score reductions, FS best IoU, image 7 contributions, paired contrast checks, CI endpoint comparisons |
| `sos_distance.csv` | Object-balanced recall and paired sequence intervals at 1% road FPR, with the interpolated boundary fraction fixed per method |
| `sos_dispersion.csv` | Label-based AUROC for detecting a lower anomaly mean from regional score dispersion, with sequence intervals. The file reports the number of defined bootstrap draws. |
| `fs_shifts.csv` | Standardized anomaly score shifts in mixed FS regions covering more than 1% of the image |
| `image_variability.csv` | Sample standard deviations, median changes and leave-one-image-out ranges |
| `component_summary.csv` | Component counts, coverage, overlap and boundary F1. A GT boundary is eligible only with a valid 3 × 3 neighborhood. Undefined boundaries are excluded. |
| `sensitivity.csv` | Four-dataset averages over SAM settings, fixed-partition addition, offset addition and matched ties |

## Rebuilding the uncertainty estimates

[intervals.py](../paper/intervals.py) recomputes 182 percentile intervals, with 2,000 draws per estimate. Each array contains only numeric AP and FPR₉₅ measurements or paired differences. Resampling weights remain available separately in [protocol](../protocol/).

| File in `runs/paper/` | Computation |
|---|---|
| `primary_intervals.csv` | Exact and rank-binned estimates for the same 50 comparisons, including UEM versus Gaussian. For each method the four-dataset mean is taken within a draw before finding its percentiles. |
| `sos_intervals.csv` | Eight paired intervals using the 20 sequences as sampling units. |
| `matched_intervals.csv` | 70 paired RbA contrasts computed from the five fixed or guided configurations on matched draws. |
| `transfer_intervals.csv` | Four paired changes on RA for POS and FlowCLAS. |
| `sos_distance.csv` | Twelve additional intervals from object and boundary counts, with thresholds fixed across resamples. |

`paired_draws.npz` stores 2,000 × 2 MaskMean-minus-comparator changes in percentage points for primary and SOS comparisons. `comparison_draws.npz` contains five series per primary split in the order used by `paper.matched.changes` and one series of changes per RA transfer model. The first row in each of these series is the point estimate, followed by the draws. The program checks reconstructed endpoints against the independent summary files. To regenerate the draws from pixel scores, follow the [full study guide](repeat.md).

## Figures

- Figure 4 uses `fs7_counts.npz`. For each descending within-image positive level, `counts` is the current tie's positive count. Arrays `a,b` count the image's cumulative positives and negatives. Arrays `c,d` count cumulative positives and negatives from all other images. The code verifies the curves against the image-level attribution records.
- Figure 5 uses `regions.csv`. Each nonempty region with at least one labeled pixel contributes once. Compute `p = nA / (nA + nN)` and divide counts by all evaluable regions or all covered anomaly pixels within a dataset. These distributions are checked against `region_anomaly_fraction.csv`.
- Figure 6 uses `high_recall_curves.csv`. Coordinates in that file are fractions. A near-duplicate from the floating-point grid is consolidated in favor of the exact 0.95 target. The figure uses attained recall on the x-axis. The script checks each marked operating point against the full pooled record.

## Validation scope

The following checks distinguish the numeric archive, re-evaluation of the original experiment and independent GPU inference. The archived observations remain unchanged. No GPU result below is substituted for a manuscript value.

### CPU and prior predictions

- The Windows and Linux CPU checks regenerated all seven tables (600 numeric cells), Figures 4–6, the AP identities and the interval checks. See `runs/paper/cells.csv` for the source of each value.
- The study's saved native predictions, masks or assigned IDs and labels covered all 130 primary images and 200 SOS frames. They are local research inputs. Only the aggregated records and manifests are distributed. Comparing the recomputed results with the archive gave 145 groups and 215,028 values within the default absolute tolerance of `1e-7`. This includes all 16 decompositions, 960 per-image attribution records with positives, both image 7 curves, the regional fractions, 32 high-recall curves, SOS distance and dispersion.
- The six control suites gave 504 configurations and 1,008 matching AP/FPR₉₅ values. The bootstrap comparison covered 46 settings × 2,000 draws × 2 metrics, including exact and histogram calculations for the primary and Gaussian comparisons. All 184,000 changes agreed within tolerance.
- The local table builder matched all 544 experimental cells at printed precision using the original prediction inputs. The four cited S2M cells are transcribed, and the 52 latency and memory cells depend on the device.

### Fresh inference

The validation machine used a GeForce RTX 3060 with 12 GiB, driver 610.88 and Ubuntu 22.04 in a CUDA 12.1.1 development container. The original timings came from a shared RTX 6000 Ada. These experiments checked the inference adapters, datasets and execution order on a different GPU. They do not isolate each source of numerical variation.

| Fresh computation | Checks and observations |
|---|---|
| SAM-H and RbA on all ten AT images | Two independent launches in a clean setup matched each other. An independent download of the validation bundle, SAM-H and the RbA release produced the same results in a third run. Base AP/FPR₉₅ was 81.39/31.67 and MaskMean was 82.22/15.65. |
| Four main detectors on AT | 12 of 16 AP/FPR₉₅ values matched the paper at two decimals. See the rows below for every difference. |
| PanOoS and FlowCLAS on all 60 RA images | 7 of 8 values matched. Both models retained the direction of change in each metric. |
| Additional checks | All four primary detectors produced finite scores at the expected resolution for one image each from OT, FS Static, RA and SOS. Nine SAM settings ran on AT image 0. Both UGainS variants, MobileSAM and the two transfer adapters also passed separate sample checks. |
| 13 timing configurations | Each had 36 measured observations after warmup. At printed precision, 26/26 memory cells and 0/26 latency cells matched the manuscript. |

| Dataset | Provider and output | Metric | Paper (%) | Fresh (%) |
|---|---|---|---:|---:|
| AT | RbA Base | FPR₉₅ | 31.70 | 31.67 |
| AT | UNO MaskMean | AP | 92.00 | 92.01 |
| AT | UEM D-D MaskMean | AP | 95.50 | 95.51 |
| AT | UEM D-D MaskMean | FPR₉₅ | 5.44 | 5.45 |
| RA | FlowCLAS Base | FPR₉₅ | 3.18 | 3.19 |

The [unrounded comparison](validation/fresh_metrics.csv) contains all 12 Base/MaskMean rows. `paper.check_run` measures numerical differences at full precision. In a separate diagnostic we replaced only AT with fresh masks and predictions and retained the original results elsewhere. The audit found 5,119 changes above tolerance. Of these, 4,710 were high-recall coordinates. Of 80 AP/FPR₉₅ entries, 76 still matched at displayed precision. This diagnostic mixes sources to check the reporting code. It is not a full new inference run.

### Input checks and limitations

- We downloaded the original validation ZIP and verified all 130 selected RGB/label pairs. For SOS we verified the 800 files of the 200 selected frames against the official ZIP. The remaining annotated frames are outside the protocol.
- All 16 checkpoints and the RbA YAML were verified against fresh upstream downloads. We hashed the entire contents of 13 files as they streamed from the providers, verified the SAM-H file and the extracted RbA model, and converted all 543 tensors from the pinned OpenCLIP safetensors release. The converted file matched the original initialization byte for byte. The first GPU example used newly downloaded inputs. Other GPU checks also used local copies with matching hashes. Provider access and release files can change.
- With new SAM-H proposals, the total AT count was 801, and 776 regions had labeled pixels. Eight images differed on at least one statistic. The largest absolute change in covered area was 2,473 pixels. The AT percentages in Figure 5 still matched at printed precision.
- Of 130 older guided files, 100 required resizing. The in-memory compatibility path produced exactly the same region IDs as explicitly realigning the files before partitioning. It does not modify the saved proposals.
- The full-study launcher is available for independent experiments. The validation covers the full original-input re-evaluation and the fresh subsets above. A fresh four-detector inference sweep of all 330 images and a new nine-setting sweep of all 130 primary images remain untested as a single run. Timing should be reported for the hardware actually used.
