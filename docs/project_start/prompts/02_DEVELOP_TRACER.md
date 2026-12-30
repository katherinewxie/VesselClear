# Phase 2 prompt: develop the VesselClear tracer

You are working in the `vesselclear/` project on a GPU server. Read `prompts/00_CONTEXT.md` and `reports/phase1_report.md` first, and follow the context rules. Reuse `src/vesselclear/evaluate.py` from Phase 1.

## Task
Build a tool that takes an image stack and writes an SWC tracing all vessels in 3D, with hairs and other artifacts removed.

```
vesselclear trace INPUT.tif --output OUTPUT.swc --config configs/default.yaml \
    [--voxel-size X Y Z] [--save-qc] [--device cuda]
```

## Input
- Multi-page TIFF stacks, 8- or 16-bit, including ImageJ TIFFs. This is the main format.
- Also accept multi-frame GIF. Convert palette frames to grayscale, composite partial frames correctly, and warn that GIF is limited to 8 bits and may have lost quality. Prefer the original TIFF.
- For multi-channel files, require a channel choice instead of guessing. If an autofluorescence or hair channel exists, allow it as an optional second input.
- Reject 2D or ambiguous files with a clear message.

## Output
1. `OUTPUT.swc`: vessels only
   - columns `id type x y z radius parent`; 0-based **voxel** coordinates matching the input image, so it overlays in neuTube and Fiji/SNT
   - unique IDs, every parent listed before its children, root parent = -1, all radii > 0, no NaN, no cycles
   - node spacing of about 2-5 voxels; centerlines smoothed without pulling them off the vessel
   - type 0, as in the existing files
2. `OUTPUT_loops.csv`: SWC cannot store loops. Break each loop at one edge and list the removed connection as `node_id_a,node_id_b,length`. Choose the least certain edge. **Never silently drop loops.**
3. `OUTPUT_graph.graphml`: the complete network with loops, plus radius, length and confidence per edge
4. With `--save-qc`:
   - `OUTPUT_hair.swc`: removed hair, so mistakes can be found and reversed
   - `OUTPUT_uncertain.swc`: low-confidence segments, which are never deleted silently
   - a Fiji-ready overlay TIFF with image, vessels, hairs and uncertain segments
   - `OUTPUT_summary.json`: version, config, input checksum, length by depth, component and loop counts, warnings
5. If `--voxel-size` is given, report measurements in µm in the summary. Keep the SWC in voxels unless `--swc-units um` is set.

## Choose the starting point from Phase 1
- **Decision A:** keep vesselFM for segmentation; build Stages 1 and 3-6.
- **Decision B:** fine-tune vesselFM; build all stages.
- **Decision C:** train a different network in Stage 2; build all stages.

vesselFM weights and derivatives are limited to research and noncommercial use. State this in the README if they are used. If commercial use is possible later, **STOP** and ask before building on them.

## Build order
Get a simple version working end to end before improving any stage.

### Stage 0. Tests first
Create synthetic stacks with known answers:
- straight, curved and slanted tubes, radius 1.5-15 voxels
- a Y-branch, a closed loop, and two close parallel vessels that must stay separate
- a **hollow** large vessel with bright walls, which must give one centerline
- a smooth, slanted, 18-voxel-wide **hair rod** touching and crossing a grainy vessel; the hair must go and the vessel must stay unbroken
- a straight vessel **parallel to the hairs**, which must be kept
- noise, speckles, blobs, haze, and fading with depth; anisotropic z

Also test SWC validity and that coordinates survive a write/read round trip.

### Stage 1. Preprocessing
Correct background and depth fading, with a limit on noise amplification. Suppress isolated speckles gently, because CD31 vessels are themselves grainy. Handle anisotropy explicitly.

### Stage 2. Vessel and hair segmentation
**2a. No-training baseline.** Combine Phase 1 vesselFM or multi-scale tubeness with the hair detection below. This is the score to beat.

**2b. Trained model.** Predict three classes: background, vessel, hair, with an additional **ignore** label for unknown voxels. If vessels and hairs overlap, use two independent outputs instead of forcing one class. Compare:
- vesselFM fine-tuned, with a new output layer for the extra class
- nnU-Net trained from scratch, with Skeleton Recall loss (https://github.com/MIC-DKFZ/Skeleton-Recall) or clDice to keep thin vessels connected

Use enough z context to recognize a hair's slant, and coarse plus fine scales so both capillaries and 30-voxel vessels are found.

If results are still limited by broken or merged vessels, consider direct graph methods: Vesselpose (https://arxiv.org/abs/2605.00538) or TopoVST (https://github.com/EndoluminalSurgicalVision-IMR/TopoVST). Check code availability and licenses first.

**Hair evidence.** Combine several cues; no single cue is enough:
- steady sideways shift across slices along a shared local direction
- straightness, smooth texture, constant width, lack of branching
- brightness profile: broad and flat for a hair, narrow or two-walled for a vessel
- agreement with neighboring hairs

Estimate direction **locally and per stack**; never hard-code an angle. Stacks with no hairs must pass through nearly unchanged. The two prototype scripts in `reference/` show earlier ideas. They have hard-coded paths and were exploratory: use them for ideas, not as working code.

### Stage 3. Annotation (needed for 2b)
Dense human labels are required, because the existing SWCs are incomplete.
1. Propose about 12-18 blocks of roughly 128 x 128 x 48 voxels, covering all six stacks and including shallow, deep, large-vessel, faint-vessel, hair-dense and background-only areas.
2. Pre-fill them with 2a predictions so a person corrects labels instead of drawing from scratch. Provide napari or 3D Slicer files and a one-page labeling guide covering vessel, hair, and unsure = ignore.
3. **STOP** and hand over the blocks. Do not use your own predictions as if they were human labels.
4. After the first round, train, then select the next blocks where the model is least certain.

Existing SWCs may be used as **partial positive** labels near the trace, after removing "likely hair" and "unsure" segments. Everything else stays "ignore".

**Data split:** hold out whole stacks, never random patches from the same stack. Use leave-one-stack-out, and also report holding out each KO mouse. With only one WT mouse, performance on new WT animals cannot be established; say so.

### Stage 4. Centerlines and network
- Use connected thresholds (strong seeds, weaker extensions) and fill hollow large vessels before thinning.
- Extract centerlines with TEASAR (for example, `kimimaro`) or 3D thinning. Remove short false spurs using length **relative to local radius**.
- Estimate radius from the mask, and check it against the image profile, especially for hollow vessels.
- Build a graph that keeps branch points and loops. Merge clusters of false junctions.

### Stage 5. Artifact removal and gap joining
- Score each segment for vessel vs hair using the cues above. Classify it as vessel, hair or uncertain.
- Where a vessel joins a hair, remove only the hair section and keep the vessel connected.
- Join gaps only when distance, direction, radius **and** image evidence along the gap all agree. Mark joined parts, and never bridge along a hair.
- Do not delete a segment only because it is short, isolated, deep, faint, or parallel to hairs.

### Stage 6. Export
Convert the graph to the outputs above, validate the SWC, reload it, and confirm it overlays the original image. Test at least one file in both neuTube and Fiji/SNT, or ask the user to do so.

## Evaluation
Use the frozen Phase 1 metrics on all stacks. On held-out human-labeled blocks, where labels are complete, also report:
- centerline precision, recall and F1 at 2, 3 and 5 voxels
- clDice
- false splits and false merges, missed and extra branch points, and loop count error
- radius error, separately for capillaries and large vessels
- hair removal: share of hair length removed **and** share of true vessel length wrongly removed
- all results by depth, vessel size and stack, including the worst case and not just averages

Always compare four results: existing SWC, tubeness baseline, vesselFM alone, and VesselClear. Show what each stage contributes by turning it off.

### Proposed targets (held-out human labels)
| Measure | Target |
|---|---|
| Centerline recall, 3 voxels | >= 90% overall; >= 80% in every depth range with visible vessels |
| Centerline precision, 3 voxels | >= 90% |
| L1-L4 | Found as single centerlines, not double walls |
| Hair length removed | >= 95% |
| True vessels wrongly removed as hair | <= 2% |
| Hair-free WT stacks | <= 1% of length removed as hair |
| SWC validity | 100% |

These are goals, not promises. "All vessels" cannot be proven where the signal is lost in noise, so report the depth at which detection becomes unreliable in each stack. If a target is missed, report it; do not loosen it or change the test data.

## Milestones
1. Stage 0 tests, plus a working 2a pipeline that writes a valid SWC for one crop
2. 2a on all six stacks, with report. **STOP** for review.
3. Annotation package. **STOP** for human labels.
4. Trained model, with held-out results
5. Full pipeline and ablations on all six stacks
6. Human review of 100 random output segments per stack, plus all removed hair segments. **STOP** for sign-off.
7. Release: README, pinned environment (and a container if the server supports it), batch and scheduler scripts, example commands

If 2a already meets the targets on human-labeled blocks, say so and skip training.

## Deliverables
- installable package `vesselclear`, with command line, configs and tests
- six new SWCs with loop, graph and QC files
- `reports/phase2_report.md`: results first, then failures, limits and how to run it on a new stack
- runtime and GPU memory per stack

Begin by summarizing the Phase 1 decision, inspecting the server, and presenting a short plan for Milestone 1. Then carry out Milestone 1 without waiting.
