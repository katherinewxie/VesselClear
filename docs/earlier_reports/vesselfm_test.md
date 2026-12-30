# Phase 1 report: vesselFM on the CD31 stacks

> **File paths in this report are historical.** The scripts and intermediate files it names were removed in the December 2026 cleanup. The scripts can be found in git at commit `dc95c61`.

> **Note, 28 December 2026:** the trace files called "neuTube" in this report are neuTube traces that a person corrected by hand, not raw neuTube output. The current report is `reports/html/index.html`, which also compares neuTube's own automatic tracing.

**Answer: decision B. Keep vesselFM as the vessel detector, but fine-tune it or add an artifact-removal stage; it cannot be used as is.** It covers 99% of the existing (non-hair) neuTube trace length in all six stacks, and visibly finds many deep, fine and large vessels that were never traced. But it also marks 97-100% of the listed hair length as vessel, marks muscle fibers in deep WT slices, and often breaks the centerlines of large vessels into meshes or double lines.

Human review of sampled segments has **not** been done. An AI visual check (provisional, not expert) put hair plus other artifacts at 7–14% of centerline length in four stacks, 27% in rhojko2 Position6 and 41% in rhojko Position4, with a further 8–25% unsure.

Samples, as confirmed by the project owner: mouse skin. WT4 is one wild-type sample at three positions. `rhojko` and `rhojko2` are two RhoJ knockout samples. Phase 2 results are in `phase2_report.md`.

## Results (frozen configuration, full stacks)

Recall = share of existing trace length within 3 voxels of the prediction, "likely hair" and "unsure" excluded. Chance = same score after 8 random 25-60 voxel shifts; it also rises when a method finds real untraced vessels.

| Stack | Recall (2 / 3 / 5 vox) | Chance (3) | Centerline recall (3) | Hair pickup (chance) | Unsure pickup | Volume % |
|---|---|---|---|---|---|---|
| WT4_cd31_red_3 | .98 / .99 / .99 | .33 | .91 | - | - | 3.79 |
| WT4_cd31_red_4 | .99 / .99 / 1.00 | .28 | .95 | - | - | 3.30 |
| WT4_cd31_red_5 | .98 / .99 / .99 | .28 | .94 | - | - | 4.60 |
| rhojko Position1 | .99 / .99 / 1.00 | .28 | .95 | .97 (.36) | .98 | 4.55 |
| rhojko Position4 | .98 / .99 / .99 | .33 | .93 | 1.00 (.41) | .98 | 5.54 |
| rhojko2 Position6 | .99 / .99 / .99 | .30 | .95 | .98 (.38) | .94 | 4.60 |

- **Without the tuning regions:** WT4_cd31_red_4 recall .99, chance .28; rhojko Position4 recall .99, chance .34, hair pickup 1.00. Unchanged.
- **By depth:** recall is .97-1.00 in every range, except .87 in slices 51-65 of rhojko Position4. That range holds only 96 voxels of trace. Deep recall rests on little trace everywhere, so it is weak evidence.

### Against the tubeness baseline, at matched recall
| Recall | Volume %, vesselFM | Volume %, filter | Hair pickup, vesselFM | Hair pickup, filter |
|---|---|---|---|---|
| .90 | 0.5-1.0 | 0.8-1.2 | .71-.90 | .48-.72 |
| .95 | 0.8-1.6 | 1.3-2.2 | .82-.98 | .72-.90 |
| .98 | 1.6-3.2 | 2.7-4.9 | .92-1.00 | .89-.99 |

Ranges are over stacks. vesselFM needs less volume in every stack at every recall, and its chance score is equal or lower. The filter picks up less hair at lower recall; that advantage disappears near .98. On bright traced vessels the gain is moderate. The larger gain is on large vessels, below.

### Test locations
| ID | Result |
|---|---|
| L1 | Mask covers .67 / .66 / .83 of the left, diagonal and upper paths (within 5 voxels: .88 / .97 / 1.00). The filter at the same 99% recall: .31 / .31 / .49. Centerline cuts: 71% single, 20% multiple, 9% missed. The left trunk is worst (51% single, 35% multiple) |
| L2 | Nearly the whole untraced tree is found. The trunk centerline is a ladder-like mesh, not one line |
| L3 | Large vessel and most fine vessels found; gaps in the upper part of the large vessel in slices 41-50 |
| L4 | Upper part found; lower part mostly missed in slices 49-56. Double lines. Muscle fibers marked beside it |
| F1 | Most fine vessels found, but broken into pieces; some of the faintest are missed |
| H1 | Hairs marked throughout, as clean separate rods |
| H2 | Same as H1; capillaries crossing the hairs are also found |

L1 paths are approximate hand-given lines, so "inside" understates true coverage. L2-L4, F1, H1 and H2 were judged by eye by an AI, not by an expert. Figures: `outputs/phase1/fig/loc_*.jpg`.

## Failures
1. **Hairs.** vesselFM has no hair class; no tested scale, weight or normalization avoided them.
2. **Muscle and haze.** Fibers in deep WT slices are marked as vessel. In WT4_cd31_red_5, 183k of 386k voxels of centerline lie below slice 65, mostly tangled skeleton inside a muscle region. Predicted length must not be read as vessel length.
3. **Large-vessel centerlines.** Holes in the mask turn into meshes and double lines. Filling before thinning is needed.
4. **Breaks** in faint, fine vessels, and small fragments on KO speckles.
5. **The hair list looks incomplete.** Some unlisted trace segments in rhojko Position4, slices 24-31, appear to run along hairs. These need an expert check.

## Method
- vesselFM commit `cfdca3d`, EMA weights, SHA-256 `dc6595d8...e51` (matches the published value).
- Traces align with the images: median intensity on the trace is 125-214, against 35-85 shifted in XY. SWC z is 0-based.
- Our inference reproduced the official script exactly on R1 (standard weights): 0 differing voxels.
- **Chosen on R1 and R2 only:** per-slice normalization; maximum of full resolution and (XY halved, Z doubled); threshold 0.5; objects under 200 voxels removed.
- **Why:** whole-volume normalization flooded R1 (11.7% of voxels against 2.3%). Standard and EMA weights were nearly equal. Full resolution finds fine vessels; the second scale raises R1 L1 coverage from .24 to .69. Adding a third scale (XY/4) raised it to .89 but cut centerline recall from .95 to .87 in R1, so it was left out. Its maps are saved: used only for wide vessels, it could help in Phase 2.
- Runtime about 40-50 s per stack on an RTX 2080 Ti class GPU, 2.2 GB GPU memory.

## Decision against the criteria
| Criterion for A | Result |
|---|---|
| Recall >= 90%, well above chance | Met (99% against 28-33%) |
| L1-L4 mostly found as single vessels | Partly: found, but often not as single centerlines |
| Hair pickup <= 10% | **Failed** (97-100%) |
| <= 10% false segments in human review | Not measured |

C does not apply: recall is far above 70% and there is a gain over the baseline at matched recall.

## Limits
- One WT mouse and probably two KO mice; no biological conclusions should be drawn.
- Existing traces are mostly shallow (slices 1-30) and incomplete, so recall says little about vessels nobody traced.
- Voxel size is unknown; all distances are in voxels.
- **License:** vesselFM weights, derivatives **and outputs** (so any SWC made from them) are limited to noncommercial research.

## Files and reproduction
- Human review: fill `human_call` (vessel / hair / other artifact / unsure) in `outputs/phase1/review/*.csv`, using the numbered panels in the matching `.jpg`. 60 segments per stack. Sampling is stratified, so weight by `stratum_length` when estimating rates. `ai_provisional` holds AI calls, summarised in `outputs/phase1/review_rates_ai_provisional.csv`; `human_call` is empty.
- Fiji: `outputs/phase1/fiji/*_overlay.tif` (image, mask, centerline, existing trace).
- Metrics: `outputs/phase1/metrics.csv`, `matched_recall.csv`; pilot: `outputs/phase1/pilot/`.
- `sato_95` in `metrics.csv` is the 95%-recall filter after small-object removal, which lowers its recall to .83-.89. Use `matched_recall.csv` to compare methods.
- Rerun: `GPUS="0 1 3" bash scripts/p1_run_all.sh`, config `configs/vesselfm_best.yaml`. This was rerun end to end: five stacks matched exactly, and rhojko2 Position6, run on a different GPU model, differed by at most 0.23%. The scales, weights and threshold are read from the config.
- `outputs/`, `third_party/` and `data/raw/` (links to `Vessel_samples_C57_WT_KO_3D_neuTube/`) are not tracked by git.
