# VesselClear 0.2: method, validation, and vessel distribution in WT and RhoJ KO skin

> **File paths in this report are historical.** The scripts and intermediate files it names were removed in the December 2026 cleanup. The scripts can be found in git at commit `dc95c61`.

> **Note, 28 December 2026:** the trace files called "neuTube" in this report are neuTube traces that a person corrected by hand, not raw neuTube output. The current report is `reports/html/index.html`, which also compares neuTube's own automatic tracing.

This replaces the results in `version_0.1.md`, which describe the first version. Lengths, radii and depths are in voxels or slices, because the voxel size is not known. No expert has reviewed any trace, and the visual checks below were made by an AI.

## Summary

- **Hair removal works much better.** Of the hair length listed in `reference/KO_hair_traces.csv`, 4–10% is still traced, against 24–45% in the first version. Chance overlap is 4–5%.
- **Recall is kept against neuTube.** 87–92% of the neuTube length is found within 3 voxels (87–93% before; 7–9% expected by chance).
- **Total length fell by 24–61%.** It is now 1.7–3.2 times the neuTube length. Tests with a known answer show that most of what was removed was false.
- **Most additional vessels look real.** In a blinded check of 168 random additional pieces, 71% were judged vessel, 20% unsure and 10% false.
- **The cost is missed vessels.** On synthetic vessels recall fell from 88–89% to 72–74%. Faint vessels, and vessels inside hairs, are lost most.
- **Small vessels are 16% sparser in KO, but only 8% where hair is not in the way.** This is a description of three mice, not evidence of a RhoJ effect.

## Why the first version left hairs

It did try to remove them. It found hairs as long straight rods and subtracted their brightness. Three things went wrong:

1. **Some hairs were never detected.** Most of their missed parts were then traced as vessels.
2. **Subtraction left the two bright edges of each hair.** These are thin parallel lines, which is what a vessel wall looks like. Even where a hair was detected, 15–44% of it was still traced.
3. **Bright specks in deep slices were joined into short false lines.** These were not hairs, but they made up many of the "additional vessels".

## The method

1. **One network, two outputs.** vesselFM was fine-tuned to give a vessel probability and a hair probability for every voxel.
2. **Training on artifacts with a known answer.** Real hairs cut from the KO stacks are pasted onto hair-free WT images, and clusters of bright specks are added. The vessel label does not change, so the network learns that neither is a vessel.
3. **Three image scales**, so that capillaries and wide vessels are both covered.
4. **Centerlines, gap joining and radii.** Hair voxels are excluded before this step, so no edges are left behind.
5. **Every segment is called vessel, hair or uncertain.** Short isolated networks (under 100 voxels) and round, gland-like bodies go to `uncertain`. Nothing is dropped silently: each class has its own SWC.

**The training labels are automatic, not hand-corrected.** The network can therefore repeat errors of the first version. Hand-corrected blocks remain the best next improvement.

**Scores are from held-out stacks.** Three networks were trained, and each stack was traced by one that had not seen it. The release network (`models/vesselclear_all.pt`) was trained on all six, so it has no honest score of its own. Test it on a new stack before relying on it.

## Validation

### 1. Against neuTube

| Stack | neuTube length | First version | Now | Found again, first | Found again, now | Chance | Listed hair traced, first | Listed hair traced, now |
|---|---|---|---|---|---|---|---|---|
| WT, position 3 | 49,004 | 124,360 | 91,836 | 87% | 87% | 9% | – | – |
| WT, position 4 | 42,717 | 119,463 | 91,124 | 93% | 92% | 8% | – | – |
| WT, position 5 | 54,605 | 135,202 | 102,824 | 90% | 89% | 8% | – | – |
| KO 1, position 1 | 40,183 | 193,202 | 129,278 | 88% | 92% | 8% | 45% | 4% |
| KO 1, position 4 | 32,509 | 140,072 | 54,254 | 88% | 87% | 7% | 24% | 10% |
| KO 2, position 6 | 39,245 | 138,952 | 78,550 | 87% | 89% | 7% | 25% | 9% |

- KO 1 position 1 has only 373 voxels of listed hair, so its hair figures are rough.
- **Deep slices are weaker.** In KO 1 position 4, recall below slice 40 fell from about 60% to 7–15%, and in KO 2 below slice 50 from 85% to 28%. neuTube has only 29–37 nodes there, so these are rough, but they point the same way as the synthetic test.
- Precision against neuTube is not reported, because those traces are incomplete.

### 2. Tests with a known answer

| Test | Measure | First version | Now |
|---|---|---|---|
| Real hairs pasted into WT (two stacks) | False length inside hair | 29,384 / 27,156 | 2,307 / 1,424 |
| | Vessel length kept inside hairs | 76% / 74% | 64% / 58% |
| | Vessel length kept elsewhere | 87% / 87% | 89% / 83% |
| Synthetic vessels in real background (two stacks) | Precision, 3 voxels | 58% / 59% | 86% / 81% |
| | Recall, 3 voxels | 89% / 88% | 74% / 72% |
| | F1 | 0.70 / 0.71 | 0.80 / 0.76 |

- "Kept" compares a WT stack with and without the pasted hairs, using the same version's own trace of the clean stack.
- Recall by contrast on the synthetic vessels: 42–53% for the faintest group and 91–92% for the brightest.
- **These tests were also used to choose settings**, including one choice between two ways of handling vessels that cross hairs. They are fair for comparing versions but slightly optimistic as final scores.

### 3. Are the additional vessels real? A blinded check

For each stack, 28 random additional pieces, 4 pieces also in neuTube and 4 decoys (traces moved to empty places) were mixed. Each was judged from the image in plan view, along its length and in cross-section before the answer key was opened.

| Set | Pieces | Vessel | Unsure | False | False, 95% range |
|---|---|---|---|---|---|
| Also in neuTube | 24 | 24 | 0 | 0 (0%) | 0–14% |
| Decoys | 24 | 0 | 0 | 24 (100%) | 86–100% |
| **Additional, all** | 168 | 119 | 33 | 16 (10%) | 6–15% |
| Additional, WT, slices 0–20 | 42 | 26 | 6 | 10 (24%) | 14–38% |
| Additional, WT, deeper | 42 | 34 | 7 | 1 (2%) | 0–12% |
| Additional, KO, slices 0–20 | 42 | 31 | 7 | 4 (10%) | 4–22% |
| Additional, KO, deeper | 42 | 28 | 13 | 1 (2%) | 0–12% |

- **False pieces in shallow WT** mostly run along round, gland-like bodies. In KO they are mostly rows of specks.
- An earlier round on the previous build gave 17% false (24 of 144). Its errors were used to add the gland and short-network rules, so a new random draw was made for the table above.
- The reviewer is the same AI that built the method. **A person who knows the tissue should repeat this**: the sheets are in `outputs/validation/review_final`, with an empty `human_call` column.

### 4. Is it repeatable? Even against odd slices

Even and odd slices were traced separately. "Traced again" is the share of one half's length that the other half also traced. "Moved copies" are the same shapes placed elsewhere, which shows what chance gives.

| Stack | Also in neuTube, traced again | Additional, traced again | Moved copies |
|---|---|---|---|
| WT, position 3 | 98% | 81% | 0.2% |
| WT, position 4 | 99% | 80% | 0.1% |
| WT, position 5 | 98% | 86% | 0.2% |
| KO 1, position 1 | 99% | 87% | 0.2% |
| KO 1, position 4 | 97% | 78% | 0.1% |
| KO 2, position 6 | 98% | 78% | 0.2% |

This shows that lines follow real structures in the image and not noise. It cannot show that a structure is a vessel, because a hair would pass too.

### 5. 3D structure

| Stack | Separate networks | Length in large networks | Three-way branch points (neuTube) | Free ends per 1,000 voxels (neuTube) | Additional length joined to a neuTube-confirmed network |
|---|---|---|---|---|---|
| WT, position 3 | 22 | 97% | 87% (97%) | 7.7 (7.8) | 93% |
| WT, position 4 | 35 | 95% | 88% (95%) | 7.9 (7.8) | 86% |
| WT, position 5 | 38 | 96% | 88% (96%) | 7.3 (7.7) | 86% |
| KO 1, position 1 | 46 | 96% | 87% (97%) | 8.6 (7.4) | 89% |
| KO 1, position 4 | 65 | 87% | 90% (95%) | 10.2 (7.8) | 54% |
| KO 2, position 6 | 66 | 88% | 88% (96%) | 10.5 (7.1) | 63% |

- **Consistent with capillaries:** nearly all length is in large connected networks, most branch points are three-way, and free ends are about as common as in neuTube for the WT stacks.
- **Less consistent in KO 1 position 4 and KO 2:** they have more free ends, and only 54–63% of the additional length joins a confirmed network. Networks are cut where they pass through hairs.
- neuTube SWCs cannot hold loops, while the new networks have 154–682 per stack. Some loops are real capillary meshes. Others are likely double lines in wide vessels.

## Vessel distribution, WT against KO

WT is one sample imaged at three positions. KO is two samples: KO 1 (`rhojko`, two positions) and KO 2 (`rhojko2`, one position). Means are taken within each sample first. Length and branch rows are per million tissue voxels.

### Upper layer: 0–20 slices below the tissue surface

| Measurement | WT, pos. 3 | WT, pos. 4 | WT, pos. 5 | KO 1, pos. 1 | KO 1, pos. 4 | KO 2, pos. 6 | WT mean | KO mean | KO against WT |
|---|---|---|---|---|---|---|---|---|---|
| Small-vessel length (radius up to 4) | 1,708 | 1,625 | 1,591 | 1,575 | 1,261 | 1,347 | **1,641** | **1,382** | −16% |
| Same, outside hairs | 1,723 | 1,625 | 1,591 | 1,672 | 1,435 | 1,485 | **1,646** | **1,519** | −8% |
| Same, outside hairs, minus reviewed false share | 1,654 | 1,582 | 1,551 | 1,639 | 1,404 | 1,464 | **1,596** | **1,493** | −6% |
| Small-vessel length, neuTube | 1,404 | 1,488 | 1,480 | 1,298 | 1,089 | 1,243 | **1,457** | **1,218** | −16% |
| Same, outside hairs | 1,418 | 1,488 | 1,480 | 1,377 | 1,214 | 1,353 | **1,462** | **1,324** | −9% |
| Medium-vessel length (radius 4–8) | 299 | 235 | 293 | 125 | 155 | 147 | **276** | **144** | −48% |
| Same, outside hairs | 301 | 235 | 293 | 133 | 172 | 159 | **276** | **156** | −44% |
| Medium-vessel length, neuTube | 218 | 150 | 230 | 60 | 78 | 58 | **199** | **63** | −68% |
| Wide-vessel length (radius over 8) | 8.8 | 11.6 | 9.4 | 0.8 | 0.4 | 1.0 | **9.9** | **0.8** | −92% |
| Branch points | 35.5 | 28.1 | 29.9 | 26.7 | 17.3 | 21.8 | **31.2** | **21.9** | −30% |
| Median radius | 2.92 | 2.76 | 2.88 | 2.73 | 2.88 | 2.76 | **2.85** | **2.78** | −2% |
| Mean distance to a vessel | 12.2 | 12.4 | 12.3 | 13.2 | 15.9 | 14.4 | **12.3** | **14.5** | +18% |
| Tissue filled by hair (%) | 1.0 | 0.0 | 0.0 | 6.1 | 13.8 | 9.9 | **0.3** | **9.9** | – |

### Deeper layer: 20–40 slices

| Measurement | WT, pos. 3 | WT, pos. 4 | WT, pos. 5 | KO 1, pos. 1 | KO 1, pos. 4 | KO 2, pos. 6 | WT mean | KO mean | KO against WT |
|---|---|---|---|---|---|---|---|---|---|
| Small-vessel length (radius up to 4) | 1,383 | 1,334 | 1,684 | 1,544 | 685 | 1,155 | **1,467** | **1,135** | −23% |
| Same, outside hairs | 1,383 | 1,334 | 1,684 | 1,733 | 779 | 1,286 | **1,467** | **1,271** | −13% |
| Same, outside hairs, minus reviewed false share | 1,360 | 1,309 | 1,657 | 1,699 | 765 | 1,263 | **1,442** | **1,247** | −14% |
| Small-vessel length, neuTube | 524 | 297 | 633 | 321 | 208 | 356 | **485** | **310** | −36% |
| Same, outside hairs | 524 | 297 | 633 | 360 | 222 | 370 | **485** | **330** | −32% |
| Medium-vessel length (radius 4–8) | 452 | 293 | 267 | 382 | 183 | 238 | **337** | **260** | −23% |
| Same, outside hairs | 452 | 293 | 267 | 428 | 184 | 227 | **337** | **266** | −21% |
| Medium-vessel length, neuTube | 135 | 47 | 88 | 137 | 63 | 95 | **90** | **97** | +8% |
| Wide-vessel length (radius over 8) | 79.4 | 20.3 | 29.9 | 10.9 | 1.4 | 12.9 | **43.2** | **9.5** | −78% |
| Branch points | 34.7 | 27.9 | 36.3 | 33.2 | 11.0 | 23.6 | **33.0** | **22.8** | −31% |
| Median radius | 3.00 | 2.75 | 2.62 | 2.88 | 2.94 | 2.88 | **2.79** | **2.89** | +4% |
| Mean distance to a vessel | 12.1 | 12.6 | 11.7 | 11.5 | 17.2 | 14.3 | **12.2** | **14.3** | +18% |
| Tissue filled by hair (%) | 0.0 | 0.0 | 0.0 | 11.5 | 17.5 | 14.2 | **0.0** | **14.3** | – |

**How to read this**

- **Small vessels:** 16% sparser in KO overall, 8% outside hairs, and 6% after also removing the share of additional lines judged false. neuTube gives 16% overall and 9% outside hairs.
- **Medium vessels** (radius 4–8) differ most: 48% lower in KO, 44% outside hairs. neuTube agrees in direction (68% lower).
- **Branch points** are 30% fewer and the mean distance to a vessel is 18% longer in KO. Hair affects both, and neither has been corrected for it.
- **KO values are probably a little low**, because the method loses more vessels inside hairs.
- **This cannot be attributed to RhoJ.** There is one WT sample, so nothing separates genotype from ordinary differences between mice. The KO skin is full of hair and the WT skin has almost none, and hair-cycle stage by itself changes skin vessels. No statistical test is given for that reason.
- To test it: at least several mice per group, matched for hair-cycle stage, with voxel size recorded.

## Use it

```
.venv/bin/vesselclear trace INPUT.tif --output OUT.swc --save-qc    # needs a GPU
.venv/bin/vesselclear check INPUT.tif OUT.swc                       # test without labels
```

`check` compares the trace with moved copies of itself. A large gap means the lines follow structures in the image. It does not tell vessels from hairs.

**License:** the weights derive from vesselFM, which allows noncommercial research use only. That also covers the SWCs.

## Files

- `outputs/final/swc`: final SWCs, with `_hair`, `_uncertain`, `_loops`, `_graph` and `_overlay` files for each stack
- `outputs/final/fig`: traces drawn over the images
- `outputs/validation`: review sheets, synthetic stacks and even/odd traces
- `outputs/method/measure`: WT/KO measurements

The SWCs have not been opened in neuTube or Fiji.
