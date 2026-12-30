# Scripts of the study

These scripts rebuild the traces, tests and report for our six stacks. You do not need them to trace your own images; use the `vesselclear` command for that.

Run them from the repository folder. They expect `.venv` with the versions in `requirements.lock`, the original `.tif` stacks in `Vessel_samples_C57_WT_KO_3D_neuTube/`, and a CUDA GPU. Training also needs vesselFM's `vesselFM_all_ema.pt` in `third_party/weights/`. Everything is written to `outputs/`, which is not in git.

In the commands, `STACK` is one of `WT4_cd31_red_3`, `WT4_cd31_red_4`, `WT4_cd31_red_5`, `rhojko_CD31_1_Position1`, `rhojko_CD31_1_Position4`, `rhojko2_CD31_1_Position6`. Replace `GPU` with a GPU number, and run Python scripts with `.venv/bin/python`.

## Only rebuild the report

If `outputs/` is already there:

```
scripts/report/build.py
```

Add `--no-images` to skip the images, which take longest.

## 1. Training

Labels are made automatically: the original vesselFM and a first, rule-based tracer mark vessels and hairs. For each stack:

```
scripts/training/first_maps.py STACK
scripts/training/trace_stack.py STACK outputs/first_version/swc outputs/first_version/cache scripts/training/first_version.yaml
scripts/training/score_trace.py STACK outputs/first_version/swc
scripts/training/make_labels.py STACK
```

Then train three networks, each without the stacks it will trace. These commands also trace and score those stacks:

```
bash scripts/training/run_fold.sh f1 GPU 3000 outputs/final "WT4_cd31_red_3 rhojko2_CD31_1_Position6"
bash scripts/training/run_fold.sh f2 GPU 3000 outputs/final "WT4_cd31_red_4 rhojko_CD31_1_Position1 rhojko_CD31_1_Position4"
bash scripts/training/run_fold.sh f3 GPU 3000 outputs/final "WT4_cd31_red_5"
scripts/training/train_fold.py models/vesselclear_all.pt 3000 none     # the network for new images
```

Use 0 steps instead of 3000 to trace with networks that are already trained.

## 2. Validation

```
# known answers: real hairs pasted onto hair-free skin, and synthetic vessels
scripts/validation/pasted_hairs.py make WT4_cd31_red_4 rhojko_CD31_1_Position4 outputs/validation/pasted_hairs
scripts/validation/pasted_hairs.py make WT4_cd31_red_3 rhojko2_CD31_1_Position6 outputs/validation/pasted_hairs
scripts/validation/synthetic_vessels.py make WT4_cd31_red_4 rhojko_CD31_1_Position1 rhojko_CD31_1_Position4 outputs/validation/phantom
scripts/validation/synthetic_vessels.py make rhojko_CD31_1_Position4 WT4_cd31_red_4 none outputs/validation/phantom_ko
bash scripts/validation/known_answer.sh v1 GPU                              # first version
bash scripts/validation/known_answer.sh v2 GPU models outputs/final/swc     # current method

# trace even and odd slices separately; repeat with f2 and f3 for their stacks
bash scripts/validation/split_slices.sh models/vesselclear_f1.pt GPU outputs/validation/split outputs/final/swc WT4_cd31_red_3 rhojko2_CD31_1_Position6

# blinded visual check
scripts/validation/review_sheets.py STACK outputs/final/swc outputs/validation/review_final 7
scripts/validation/review_rates.py
```

`review_rates.py` holds the calls that were made on the sheets of this study. New sheets need new calls.

## 3. Analysis

```
bash scripts/analysis/neutube_auto.sh NEUTU_ENV       # neuTube's own automatic tracing
scripts/analysis/neutube_score.py outputs/neutube_auto outputs/final/swc outputs/final/cache outputs/neutube_auto/block.json block
scripts/analysis/ko_vs_wt.py outputs/final/swc outputs/final/cache outputs/ko_vs_wt
scripts/analysis/hair_control.py outputs/final/swc outputs/validation/pasted_hairs outputs/ko_vs_wt/hair_control.json
scripts/analysis/false_lines.py outputs/final/swc outputs/final/cache outputs/ko_vs_wt/false_adjust.json
```

## 4. Report

```
scripts/report/trace_lines.py STACK
scripts/report/summary.py
scripts/report/build.py
```
