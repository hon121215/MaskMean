# Repeating the MaskMean experiments

## Run or resume the launcher

Follow the [README](../README.md) for the complete installation, downloads and launch. Use `bash scripts/run.sh full study01` to run all stages. For long jobs, run one stage at a time and check each exit code. The automatic order is `generate`, `evaluate`, `controls`, `measure`, `tables` and `audit`. Each command takes the same run ID.

If generation stops, the first option is to start again with a new ID. To keep expensive partial outputs, first verify which methods finished. The generation stage creates `runs/study01/inputs/` and links only the five original data directories. It refuses to reuse an existing run ID. Individual `paper.pipeline` jobs can resume work inside that directory. For example, to retry the UEM exports after correcting a missing dependency, run the following from `/study`.

```bash
vendor/env/uem/bin/python -m paper.pipeline scores --provider uem_dd   --root runs/study01/inputs --out runs/study01 --vendor vendor
```

Run any remaining generation jobs from section 2 using the same `--root` and `--out` overrides, including guided and transfer exports. Use [the matching interpreter](inputs.md#setup-and-environment-selection) for each. To continue after generation, use `bash scripts/run.sh evaluate study01` and the later stages. A repeated stage can replace its earlier outputs. Read the final audit only after rebuilding all stages affected by an input change.

## Manual commands without the launcher

Start at the root of the checkout. These examples use `data/` for both inputs and caches, `vendor/` for installed upstream code and weights and `runs/` for outputs. Override those locations consistently. The low-level commands below do not choose the interpreter for you. To inspect only the bundled records use `python -m paper.reproduce --plots`.

## 1. Check the inputs

Follow [data and model preparation](inputs.md). Prepare the five datasets and the models first. The extraction commands below can be skipped if the corresponding images and labels already exist. The last command verifies dataset and adapter paths including the RbA YAML. Use `python -m paper.preflight first` for the ten-image run. The release contains no third-party checkpoints, original road images, pixel labels or native predictions.

```bash
python -m paper.prepare_primary data/Validation_Dataset.zip
python -m paper.prepare_sos data/sos.zip --root data
vendor/env/pos/bin/python -m paper.prepare_pos
python -m paper.preflight full
```

The evaluation uses 10 AT, 30 OT, 30 FS Static and 60 RA images. The independent SOS evaluation uses ten annotated frames in **each of 20 sequences**. For a sequence of `n` annotated frames, the zero-based indices are `j * (n - 1) // 9` for `j = 0,...,9`. Frame selection is independent of obstacle area. The sampler checks the manifest before extraction. Image order also fixes the columns in the resampling files.

## 2. Generate masks and native scores

Use the appropriate upstream environment for each command. Build the extensions as described in [the installation guide](inputs.md). Add `--dry-run` to any `paper.pipeline` stage to see its commands without running them. The low-level `paper.pipeline` command starts tasks in fresh processes using the active Python interpreter. It never installs packages, downloads checkpoints or selects a GPU for you.

```bash
# SAM-H. The primary split and SOS share the fixed h32 configuration.
python -m paper.pipeline masks
# SAM-H sensitivity and SAM-B on the primary split
python -m paper.pipeline extra-masks
# MobileSAM
python -m paper.pipeline mobile

# Switch to the environment for each detector before running its command.
python -m paper.pipeline scores --provider m2a
python -m paper.pipeline scores --provider rba
python -m paper.pipeline scores --provider uno
python -m paper.pipeline scores --provider uem_dd

# UGainS with RbA scores, then with its own NLS scores
python -m paper.pipeline guided
# Transfer on the 60 RA images
python -m paper.pipeline transfer-scores --provider pos
python -m paper.pipeline transfer-scores --provider flowclas
```

The mask exporter skips existing files. The score exporter writes the selected detector's scores again. Keep each run isolated. [sam_settings.json](../maskmean/sam_settings.json) defines all nine presets, including the seed and number of prompts per batch. Generated proposals retain upstream order and predicted IoU. Only the standard small-first analysis can use a preassigned ID map. Alternative assignment rules, raw overlap diagnostics and dense reconstructions require the original masks.

## 3. Evaluate the fixed configuration

Switch to the CPU evaluation environment in [the README](../README.md). Sorting and bootstrapping full-resolution arrays can use substantial RAM and time. For an initial test try [the ten-image walkthrough](first-run.md). A single detector can be evaluated using [the individual commands](experiments.md).

```bash
python -m paper.pipeline primary
python -m paper.pipeline sos
python -m paper.pipeline distance
python -m paper.pipeline risk
python -m paper.pipeline figures
```

The SOS stage runs the exact 2,000-draw sequence bootstrap. For point estimates only, run `python -m paper.rerun --root data --split SOS --out runs/sos`. This faster option suffices for the audit. Run the full SOS stage before constructing Table 6.

| Output | What it checks |
|---|---|
| `primary/pooled.csv`, `primary/averages.csv` | Table 1 and Table 7. The average gives equal weight to the four datasets. |
| `primary/decomposition.csv` | Table 3. The change in pooled AP equals the sum of the three components for each pair. |
| `sos/pooled.csv`, `sos/intervals.csv` | Table 6. Every frame in a sequence receives the same bootstrap multiplicity. |
| `distance/*/distance.csv` | Table 6. Recall by relative distance at 1% pooled road-pixel FPR. The thresholds stay fixed across bands. |
| `risk/*/dispersion.json` | The dispersion analysis on 398 mixed regions in SOS. |
| `examples/` | Figures 2 and 3, using local images, labels, predictions and original proposals. |
| `audit/` | Figures 4–6 from the new outputs, comparison details in `run_check.csv`. |

`paper.check_run` compares the new outputs with the archived observations. It checks pooled scores, all 16 AP decompositions, the 960 image attribution records, the SOS results, both FS image 7 curves, the regional fractions and all 32 high-recall curves. Each curve has 201 targets. At 95% target recall the marked point uses the first complete tied group reaching that target. Read FPR₉₅ from the metric output. The y-axis of Figure 6 is precision.

After the final stage below, check `audit/summary.json`. Exit 0 means agreement at the default absolute tolerance of `1e-7` in each field’s native units. Exit 1 from the audit means it finished with differences. Exit 2 means the comparison could not complete. Look for the first failing command if no new summary exists. `metric_differences.csv` gives the signed local-minus-reference change and the match at printed precision. `run_check.csv` reports strict differences by group. Replacing just the ten AT predictions and masks with a new GPU run gave 76/80 matching AP and FPR₉₅ values at two decimals. In that test, 4,710 of the 5,119 differences against the strict tolerance came from curve coordinates. A change of hardware or preprocessing can affect exact scores and mask coverage. The plot command uses the local arrays. The archive supplies comparison targets only.

## 4. Controls and uncertainty

```bash
python -m paper.pipeline controls
python -m paper.pipeline intervals
python -m paper.pipeline diagnostics
```

- The six control suites report data for Table 2, Table 4 and the accuracy columns of Table 5. They include the SLIC controls, region operators, overlap order, mask sensitivity, guided comparisons, dense reconstructions and transfer. See [the method-specific commands](experiments.md) for running a subset.
- The intervals stage runs exact and histogram resampling for the primary comparisons, UEM versus Gaussian, the paired RbA comparison and the two RA transfer systems. Each method uses the draws in [protocol](../protocol/). The four-dataset estimates average corresponding draws before computing percentiles. See `exact/intervals.csv`, `histogram/intervals.csv`, `gaussian/`, `matched-exact/matched.csv` and `transfer-ci/`.
- The diagnostics stage evaluates component geometry, leave-one-image-out changes and mixed FS regions. Its output folders are `geometry/`, `loo/` and `fs_mixed/`.

## 5. Measure latency and assemble local tables

Run each timing command in the appropriate detector environment with the SAM packages installed. The `measure-guided` command requires the UGainS and RbA dependencies together. The paper used a shared RTX 6000 Ada. Preserve the separate UGainS session when reporting these measurements.

```bash
python -m paper.pipeline measure --provider m2a
python -m paper.pipeline measure --provider rba
python -m paper.pipeline measure --provider uno
python -m paper.pipeline measure --provider uem_dd
python -m paper.pipeline measure-guided
# Back in the CPU evaluation environment
python -m paper.pipeline tables
python -m paper.pipeline audit
```

`runs/local_tables/table1.csv` through `table7.csv` use **local experiment outputs**. The program requires all six control suites, 13 timing configurations, primary and SOS estimates, SOS intervals and distance outputs. Missing measurements stop assembly. The only externally supplied cells are the four cited S2M observations in Table 4. The two unreported S2M splits remain blank. `comparison.csv` reports the raw value, rounded value, manuscript target and difference from that rounded target. Timing and memory occupy 52 cells, which are marked separately because they depend on hardware. The `match` column compares at the precision displayed in the manuscript.
