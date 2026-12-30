# Phase 2 report: VesselClear traces, and small vessels in WT and RhoJ KO skin

> **File paths in this report are historical.** The scripts and intermediate files it names were removed in the December 2026 cleanup. The scripts can be found in git at commit `dc95c61`.

> **Note, 28 December 2026:** the trace files called "neuTube" in this report are neuTube traces that a person corrected by hand, not raw neuTube output. The current report is `reports/html/index.html`, which also compares neuTube's own automatic tracing.

> **Superseded.** These are results of the first version. See `version_0.2.md` for the current method and numbers.

All lengths, radii and depths are in voxels or slices. The voxel size is not known, so none of this converts to micrometers. No expert has reviewed the new traces.

## Result

- **New SWCs exist for all six stacks.** They recover 87–93% of the neuTube trace length (within 3 voxels; 9–11% expected by chance) and hold 2.5–4.8 times as much length.
- **Hair removal is good but incomplete.** Of the hair segments listed in `reference/KO_hair_traces.csv`, 24–45% of the length is still traced as vessel. The vesselFM mask alone covered 97–100% of it (mask coverage, a looser measure than centerlines).
- **Some of the new length is false.** In the top 20 slices below the surface, an AI visual check judged 10–23% of small-vessel length false in WT and 18–28% in KO.
- **Small vessels look about 14% sparser in KO after correcting for false lines, and 16% sparser in the neuTube traces. This is not evidence of a RhoJ effect.** There is one WT sample, one KO position is as dense as WT, and hair differs completely between the groups.

The Phase 2 targets were at least 90% recall and at least 95% of listed hair removed. Two of six stacks reach 90% recall. No KO stack reaches the hair target.

## Method

1. vesselFM (public weights, no training) runs at three image scales.
2. A detector finds hairs as long straight rods that drift steadily sideways from slice to slice. It needs clear evidence over a mirror-image control. It fired in all three KO stacks and in none of the WT stacks. Hair brightness is then subtracted before segmentation.
3. The mask is thinned to centerlines. Large vessels get one centerline each where possible, short spurs are pruned and gaps are joined where the image supports it.
4. Each segment is called vessel, hair or uncertain. Hair and uncertain segments go to separate SWCs, so nothing is dropped silently.
5. SWC cannot hold loops, so each loop is cut once and the missing link is listed in `*_loops.csv`.

## New traces against neuTube

| Stack | neuTube length | New length | neuTube length found, 3 voxels (2 / 5) | Chance | Listed hair still traced | Trees, neuTube / new | Loops, new |
|---|---|---|---|---|---|---|---|
| WT4_cd31_red_3 | 49,004 | 124,360 | 87% (81 / 92) | 11% | no hair | 39 / 36 | 1,126 |
| WT4_cd31_red_4 | 42,717 | 119,463 | 93% (88 / 96) | 9% | no hair | 28 / 55 | 881 |
| WT4_cd31_red_5 | 54,605 | 135,202 | 90% (85 / 94) | 10% | no hair | 34 / 55 | 1,130 |
| rhojko_CD31_1_Position1 | 40,183 | 193,202 | 88% (81 / 93) | 10% | 45% | 35 / 84 | 1,717 |
| rhojko_CD31_1_Position4 | 32,509 | 140,072 | 88% (82 / 93) | 9% | 24% | 35 / 202 | 828 |
| rhojko2_CD31_1_Position6 | 39,245 | 138,952 | 87% (81 / 92) | 9% | 25% | 36 / 126 | 907 |

- Listed hairs are left out of the recall score. Position1 has only 373 voxels of listed hair, so its 45% is a rough figure.
- Precision against the neuTube traces is not reported, because those traces are incomplete.
- **Compared with vesselFM alone:** its thinned centerlines recover slightly more (91–95%) but its mask covers 97–100% of listed hair, and its centerlines carry more total length (163,000–386,000).
- **By depth:** slices 1–15, 92–95% found; 16–30, 85–93%; 31–65, 54–89%. Below slice 65, 54% at best, with very little neuTube trace to test against.
- **Large vessels:** at the three check sites in WT4_cd31_red_4, 65–74% of cross-sections have one centerline, 19–31% have more than one, and 0–16% have none.

## Small vessels in matched dermal layers

**How regions were matched.** Each stack's tissue surface was estimated from its brightness profile, because the WT samples are tilted (surface at slices 0–16) and the KO samples are almost flat. The comparison uses the full field from 0 to 20 slices below that surface, and small vessels are those up to 4 voxels in radius. That band holds the dense capillary network in all six stacks. It was judged by eye to be upper dermis, not confirmed with a tissue marker.

![Small-vessel density](matched_layers.png)

*Small-vessel length per million tissue voxels. (a) One mark per position, 0–20 slices below the surface. Vertical lines are 95% ranges from the 40-point false-line check only. (b, c) Density by depth, averaged over positions within each sample. Shading marks the compared slices.*

| Position | New traces | Judged false (95% range) | New, corrected | neuTube |
|---|---|---|---|---|
| WT, position 3 | 2,214 | 23% (12–38) | 1,716 | 1,404 |
| WT, position 4 | 1,919 | 13% (5–26) | 1,679 | 1,488 |
| WT, position 5 | 1,858 | 10% (4–23) | 1,672 | 1,480 |
| KO 1 (`rhojko`), position 1 | 2,151 | 18% (9–32) | 1,775 | 1,298 |
| KO 1 (`rhojko`), position 4 | 1,849 | 28% (16–43) | 1,341 | 1,089 |
| KO 2 (`rhojko2`), position 6 | 1,843 | 28% (16–43) | 1,336 | 1,243 |
| **WT (1 sample)** | **1,997** | | **1,689** | **1,457** |
| **KO (mean of 2 samples)** | **1,922** | | **1,447** | **1,218** |
| **KO / WT** | **0.96** | | **0.86** | **0.84** |

Positions were averaged within each sample first, then samples within each group.

**What the traces show**
- **Density:** about equal before correction, and lower in KO after correction and in the neuTube traces.
- **Depth pattern:** WT has a taller density peak about 5–10 slices down in both sets of traces. In the neuTube traces both KO peaks are lower. The KO 1 peak is also about 3 slices shallower; the KO 2 peak is at the WT depth.
- **Branch points:** fewer in KO, at 0.73 of WT in slices 0–10 and 0.86 in slices 10–20. This is not corrected for false lines.
- **Vessel radius:** nearly the same. The median over all vessels is 2.8 in KO and 2.9 in WT in slices 0–10, and 2.7 and 2.9 in slices 10–20.

**How firm is it?**
- **Depth choice matters.** In the first 5 slices the direction reverses in both sets of traces. In slices 10–20 the uncorrected new traces give KO 6% higher, while neuTube gives 18% lower.
- **Hair affects the KO numbers.** In the upper 10 slices, 31–35% of KO small-vessel length lies inside hair masks that fill 10–14% of the volume. Leaving those areas out lowers KO further, to 0.67 of WT, but it may also discard real vessels around hairs.
- **No significance test was run.** With one WT sample, none would be valid.
- **Hair cycle is a likely confounder.** KO skin is full of hairs and WT has none detected. Skin vessels change with the hair cycle, so that alone could produce a difference of this size.

To test for a gene effect, you would need several animals per genotype, matched for age, body site and hair-cycle stage, with the voxel size recorded.

## Limits

- The false-line check used 40 random points per position, called by the same AI that built the tracer and not blinded to genotype. It covers small vessels in the top 20 slices only. The false rate deeper down is unknown.
- Settings were tuned on these same six stacks, and the hair rules on the same listed hairs used to score them. Expect somewhat worse results on new images.
- What remains wrong, by eye: hair edges in the top slices of KO, bright speckle joined into short lines, outlines of bright round structures in WT, and some double lines on large vessels.
- The SWCs pass format checks, but they have not been opened in neuTube or Fiji.

## Files

In `outputs/phase2/swc/`, for each stack: `<stack>.swc` (the trace), `_hair.swc`, `_uncertain.swc`, `_loops.csv`, `_graph.graphml` (network with loops intact), `_segments.csv`, `_overlay.tif` (for Fiji) and `_summary.json`.

- Image overlays, raw beside both traces: `outputs/phase2/fig/cmp_<stack>.jpg`
- False-line check sheets: `outputs/phase3/review/`. An expert can fill in `human_call`.
- Comparison tables: `outputs/phase3/matched_summary.csv` and `matched_layers.csv`

`outputs/` is not tracked by git.

## Run it on a new stack

```
.venv/bin/vesselclear trace INPUT.tif --output OUT.swc --save-qc
```

A 1024×1024×100 stack takes about 5–7 minutes and up to 6 GB of GPU memory. Add `--voxel-size X Y Z` when it is known. To repeat this report: `scripts/p2_segment.py`, `scripts/p2_all.sh`, `scripts/p3_compare.py`, `scripts/p3_review.py`, `scripts/p3_summary.py`. The false-line calls are recorded in `p3_summary.py` for this version of the traces; new traces need a new check.

**License:** the vesselFM weights are for noncommercial research only, and that covers these SWCs too.
