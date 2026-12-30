# Phase 1 prompt: test vesselFM on our CD31 stacks

You are working in the `vesselclear/` project on a GPU server. Read `prompts/00_CONTEXT.md` completely first and follow its rules.

## Task
Find out whether vesselFM can segment all vessels in our six stacks, and how it behaves on hairs. Finish with a clear, evidence-based decision: use as is, fine-tune, or replace.

## Resources
- Code: https://github.com/bwittmann/vesselFM (GPL-3.0)
- Weights: https://huggingface.co/bwittmann/vesselFM (`vesselFM_all.pt`, `vesselFM_all_ema.pt`; separate **research and noncommercial** license)
- Paper: https://arxiv.org/abs/2411.17386 (CVPR 2025)

Read the current README, inference config and licenses before running, because they may have changed. Record the commit hash and weight checksums. When last checked, the EMA file's SHA-256 was `dc6595d8e0450e9991f18a6ea69de57e5bef958c47bc28c643d3c32b42a16e51`. Load weights with `weights_only=True`.

Known details (verify them):
- 3D MONAI DynUNet, one input and one output channel, 128^3 patches, sigmoid output, default threshold 0.5.
- Default preprocessing: clip to the 1st-99th percentile and scale to 0-1.
- The official script reads `.nii.gz` and resamples to isotropic spacing **from the header**. Our spacing is unknown, so write spacing (1,1,1) explicitly and control any resampling yourself.
- The model outputs only "vessel". It has no hair class.

## What was already tried
A partial pilot used the EMA weights on one WT4_cd31_red_4 region (z all, y 200:712, x 200:712; 25% patch overlap):

| Input | Voxels called vessel at 0.5 |
|---|---|
| Whole-crop 1-99% scaling | 10.61% |
| Per-slice normalization | 2.48% |
| Per-slice normalization, XY halved | 2.64% |

Accuracy was **not** evaluated, and the KO region was not completed. These numbers only show sensitivity to preprocessing.

## Steps

### 1. Setup and data check
Create the environment and check the GPU. Convert TIFF to NIfTI, and confirm axis order by overlaying each SWC on the converted volume. Median image intensity on the trace should be far above the same trace flipped in y or shifted by 25-60 voxels.

### 2. Reproduce the official pipeline
Run the official script unmodified on one crop. If you also write your own inference code, show that both agree on that crop.

### 3. Pilot on two regions
- R1: WT4_cd31_red_4, z all, y 200:712, x 200:712 (includes most of L1)
- R2: rhojko_CD31_1_Position4, z all, y 384:896, x 256:768 (hair-dense)

Compare a **small** grid; do not run every combination:
- weights: standard and EMA
- normalization: whole-volume percentile; per-slice percentile smoothed along z, with a minimum contrast range so empty deep slices are not amplified into noise
- XY downsampling: 1, 2, 4 (large vessels may need coarser scales)
- Z interpolation: 1, 2, 3 (tests plausible anisotropy)
- fusion of the best fine and best coarse scales
- threshold: save probabilities and sweep 0.1-0.9

Change one factor at a time from a sensible baseline, then test the best few together.

### 4. Baseline
Run a multi-scale Frangi or similar tubeness filter on the same regions. vesselFM is only useful if it beats this. Compare the methods **at matched recall**, not at arbitrary thresholds.

### 5. Full run
Choose one configuration from R1 and R2, freeze it, and run all six stacks with overlapping patches and smooth blending. Because R1 and R2 were used for tuning, report results both with and without those regions.

### 6. Evaluate
Write a tested, reusable module, `src/vesselclear/evaluate.py`. Phase 2 will use it too.

| Metric | Definition |
|---|---|
| Trace recall | Share of existing SWC length within 3 voxels of the prediction, **excluding** all "likely hair" and "unsure" segments. Also at 2 and 5 voxels, and by depth: slices 1-15, 16-30, 31-40, 41-50, 51-65, 66+ |
| Chance control | The same score after shifting the trace 25-60 voxels in XY, at least 8 random shifts. Report recall next to it, since over-prediction inflates recall |
| Hair pickup | Share of "likely hair" segment length covered by the prediction (lower is better). Report "unsure" separately |
| Large-vessel coverage | Share of the L1 paths inside the predicted mask at the correct depth; visual result for L2-L4 |
| Hollow error | Whether each large vessel becomes one centerline or two walls after skeletonization |
| Predicted amount | Vessel volume %, skeleton length and component count, by depth |

**Do not report precision or Dice against the SWCs.**

To estimate false positives, skeletonize the prediction and randomly sample 60 segments per stack, stratified by depth and by whether they match the existing trace. Build a review sheet with the raw image beside the overlay, and an empty CSV with choices `vessel / hair / other artifact / unsure`. You may add provisional calls in a separate column labeled `ai_provisional`. A human must complete the real one.

### 7. Visual report
For every test location in the context file, show the raw image, existing trace, prediction and overlay side by side. Use thin slabs (5-10 slices), not full-depth projections, which hide errors. Save a multi-channel TIFF per stack that opens in Fiji.

## Decision
These thresholds are proposed defaults, not published standards. Report the numbers even if a case is borderline.

| Decision | Criteria |
|---|---|
| **A. Use with cleanup** | Trace recall >= 90% at 3 voxels and well above chance; most of L1-L4 found as single vessels; hair pickup <= 10%; <= 10% false segments in human review |
| **B. Fine-tune** | Finds most vessels but picks up hairs, misses large/faint vessels, or fails on depth |
| **C. Replace** | Recall < 70%, or no clear gain over the baseline at matched recall |

Results between these rows default to B. High hair pickup alone means B, not C, because vesselFM was never trained to reject hairs.

## Deliverables
- `reports/phase1_report.md`: a one-paragraph answer first, then the results table, figures, failures and decision
- `outputs/phase1/`: probability maps, masks, overlays, metrics CSV, review sheet
- `configs/vesselfm_best.yaml` and one command that reproduces the final run
- tests for coordinate conversion and every metric

**STOP** after the report. Present the decision and wait for approval, and for the human review if possible, before starting Phase 2.
