# VesselClear: shared context (read before either phase)

## Goal
Input: a 3D fluorescence image stack (CD31-stained, tissue-cleared, probably mouse skin).
Output: an SWC file tracing **all** blood vessels, from capillaries to large vessels, through the full depth, **without** hairs or other artifacts.

- Phase 1 (`01_TEST_VESSELFM.md`): test whether the existing model vesselFM is good enough.
- Phase 2 (`02_DEVELOP_TRACER.md`): build our own tracer, reusing whatever worked in Phase 1.

## Expected layout
```
vesselclear/
  prompts/     these files
  reference/   hair segment list, map, and two prototype scripts
  data/raw/    the six TIFFs and six SWCs (READ ONLY)
  src/ tests/ configs/ outputs/ reports/     created by you
```

## Data
Six 8-bit, single-channel stacks, 1024 x 1024 in XY.

| Image | Existing trace | Slices | Group |
|---|---|---|---|
| WT4_cd31_red_3.tif | WT_4_cd31_c57_image3_manual.swc | 90 | WT |
| WT4_cd31_red_4.tif | WT_4_cd31_c57_image4manul.swc | 99 | WT |
| WT4_cd31_red_5.tif | WT_4_cd31_c57_image5manul.swc | 98 | WT |
| rhojko_CD31_1_Position1.tif | KO_cd31_1_p1l.swc | 100 | KO |
| rhojko_CD31_1_Position4.tif | ko_cd31_1_p4.swc | 100 | KO |
| rhojko2_CD31_1_Position6.tif | KO2_cd31_6_manual.swc | 90 | KO |

File names suggest one WT mouse and two KO mice (not confirmed).

### Coordinates
- SWC columns: `id type x y z radius parent`. Units are voxels: x = column, y = row, z = slice.
- SWC z is **0-based**. "Slice N" in these documents is 1-based, as shown in Fiji (slice N = z N-1).
- numpy arrays are `[z, y, x]`, so sample the image at `img[z, y, x]`.
- The traces were checked and align with the images with no flip or offset.

### Voxel size is UNKNOWN
The TIFFs carry only a 72 dpi placeholder. Never treat it as real. Take voxel size as an explicit parameter, default to voxel units, and mark every result that depends on it. The Z-step is probably larger than the XY pixel, so anisotropy must be configurable.

## What the existing SWCs can and cannot tell you
They are **incomplete and contain some hairs. They are NOT ground truth.**

- 86-91% of traced length lies on clear CD31 signal, so they are good evidence of where many vessels ARE.
- 70-97% of traced length is in slices 1-30. Deeper vessels, large vessels and many faint fine ones are often untraced.
- Therefore: **recall against the SWCs is meaningful; precision, Dice or "false positives" against them are not.** A correct prediction of an untraced vessel would be scored as an error.
- Never train with untraced voxels labeled as background. Treat them as "unknown/ignore".
- SWC is a tree format and cannot store closed loops. Real capillary networks have loops.

## Artifacts: hairs
All three KO stacks contain many hair shafts/follicles (interpretation from the images; not confirmed by the data provider). None were obvious in the WT stacks.

- Long, straight, smooth rods, roughly 18 voxels wide, roughly parallel to each other, not branching.
- They cut through the stack at a slant, so they shift sideways by about 8-14 voxels per slice. In one slice they look like bright rectangles, about 44 x 18 voxels.
- CD31 vessels look grainy, wavy and branched.
- **Most trace segments running parallel to the hairs are real vessels.** Direction alone must never be used to delete a segment.
- Vessels also touch, cross and run along hairs. Removing a hair must not cut the vessel beside it.

`reference/KO_hair_traces.csv` lists 37 "likely hair" and 18 "unsure" segments of the existing KO traces (slices, coordinates, SWC node IDs). In it, `first_slice`/`last_slice` are 1-based and `start_z0`/`end_z0` are 0-based. The calls were made by eye by an AI assistant and still need expert confirmation. Segments under 30 voxels were not reviewed.

Other background: bright blobs and haze in WT, small bright speckles in KO, and fine striped texture (possibly muscle) in deeper WT slices.

## Large vessels
Large vessels are wide (about 20-30+ voxels), dim, and often brighter at the walls than in the middle. Methods tend to miss them or trace two parallel walls. **The correct result is one centerline with a realistic radius.**

## Required test locations
Report every one of these by name in both phases.

| ID | Stack | Slices | What it tests |
|---|---|---|---|
| L1 | WT4_cd31_red_4 | 41-50 | Untraced V-shaped large vessel. Approximate (x,y) paths: left trunk (123,355)->(313,645); diagonal trunk (353,655)->(633,415); upper branch (518,495)->(588,215) |
| L2 | rhojko_CD31_1_Position1 | 51-65 | Large branching vessel tree, mostly untraced |
| L3 | WT4_cd31_red_5 | 31-50 | Long diagonal large vessel, plus many fine vessels |
| L4 | WT4_cd31_red_3 | 41-65 | Large vertical vessel on the right side |
| F1 | WT4_cd31_red_4 | 26-30 | Dense, faint, fine vessels toward the lower right |
| H1 | rhojko_CD31_1_Position4 | 1-45 | Worst hair contamination |
| H2 | rhojko2_CD31_1_Position6 | 1-31 | Hairs crossing capillaries |

## Lessons already learned
- A quick single-scale ridge detector found only 29-43% of vessels deliberately hidden from it, and in KO mostly outlined hairs. Test any detector with a hidden-vessel check like this before trusting it.
- Signal fades with depth. Per-slice intensity normalization changed vesselFM's output a lot (see Phase 1).
- Always look at overlays. Several plausible-looking numbers turned out to be wrong when viewed.

## Working rules
1. Never modify `data/raw`. Record SHA-256 checksums of all inputs first.
2. Keep the image data on this server. Do not upload it to any external service.
3. Inspect the hardware first (`nvidia-smi`, CPU, RAM, disk, scheduler). If there is a scheduler such as SLURM, submit heavy work as jobs; never run it on a login node.
4. Use a dedicated environment with pinned versions, fixed seeds, config files and logged commands.
5. Test on a small crop before any full run.
6. Report failures and negative results plainly. Never invent a number, and never call an AI visual check "expert validated".
7. Do not tune on the data used for the final score.
8. Do not draw WT-vs-KO biological conclusions. There are too few animals, and hair-cycle stage may differ.
9. Stop and ask at the points marked **STOP**.
