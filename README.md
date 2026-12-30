# VesselClear

VesselClear traces blood vessels in 3D microscopy stacks automatically and leaves hairs out of the trace. It was built for CD31-stained mouse skin, where hairs look much like vessels.

It is based on **[vesselFM](https://github.com/bwittmann/vesselFM)**, a general model for finding blood vessels, which we fine-tuned to tell vessels from hairs. VesselClear's own tracing code then turns the result into centerlines and SWC files.

| Stained image | VesselClear trace |
|---|---|
| ![CD31 stain, knockout skin with hairs](reports/html/img/rhojko2_CD31_1_Position6_image.jpg) | ![The same region with VesselClear's trace](reports/html/img/rhojko2_CD31_1_Position6_vesselclear.jpg) |

## Where to find things

| You want | Go to |
|---|---|
| The report: method, neuTube comparison, KO vs WT | open `reports/html/index.html` in a browser |
| Images and traces, slice by slice or in 3D | open `reports/html/viewer.html` in a browser |
| The final VesselClear traces (SWC) | `results/swc/` |
| The manually corrected neuTube traces (SWC) | `Vessel_samples_C57_WT_KO_3D_neuTube/` |
| To trace your own stack | [Install](#install) and [Use](#use) below |

GitHub shows HTML files as code, so clone or download the repository first. The report then opens straight from the folder.

## How it works

**image → fine-tuned vesselFM → vessel and hair maps → remove hairs → centerlines → SWC**

1. **Segment.** The network reads 3D blocks at three image scales. It gives every voxel a vessel probability and a hair probability. The original vesselFM has only the vessel output.
2. **Remove hairs.** Voxels that look more like hair than vessel are taken out.
3. **Trace.** The remaining vessels are thinned in 3D to one centerline each, with a radius at every point. Short gaps are joined where the image supports it.
4. **Sort.** Each segment is called vessel, hair or uncertain. Only vessels go into the main SWC file. The others are saved separately, so you can check them.

The network learned to ignore hairs from real hairs pasted onto hair-free tissue. No labels were drawn by hand for the training.

## Install

You need Python 3.10 or later. A CUDA GPU is recommended.

```
git clone https://github.com/xhxuciedu/VesselClear.git
pip install ./VesselClear
vesselclear weights --install /path/to/vesselclear_all.pt
```

The network file `vesselclear_all.pt` (126 MB) is **not in this repository**. Ask the authors for it. Nothing can be traced without it.

## Use

```
vesselclear trace   skin.tif --output skin.swc              # trace one stack
vesselclear trace   *.tif --output-dir traces               # trace many stacks
vesselclear report  skin.tif skin.swc                       # one HTML page with viewer and measurements
vesselclear measure skin.tif skin.swc                       # vessel length by size and depth
vesselclear check   skin.tif skin.swc                       # does the trace follow structures in the image?
vesselclear compare skin.tif skin.swc reference.swc         # compare with another trace
vesselclear groups  examples/groups.csv --output groups.csv # compare groups of samples
```

The input is one 3D stack, 8- or 16-bit. For multi-channel files add `--channel N`. Add `--voxel-size X Y Z` (micrometers) to get physical units. `vesselclear COMMAND --help` lists all options.

From Python:

```python
from vesselclear import trace_stack

result = trace_stack("skin.tif")     # or a [z, y, x] array
result.save("skin.swc")
```

`trace` writes these files:

| File | Content |
|---|---|
| `skin.swc` | the vessels: id, type, x, y, z, radius, parent (voxels, counted from 0) |
| `skin_hair.swc`, `skin_hairmask.tif` | hairs that were left out |
| `skin_uncertain.swc` | segments left out because the evidence was weak |
| `skin_graph.graphml`, `skin_loops.csv` | the network with its loops, which SWC cannot hold |
| `skin_segments.csv` | every segment with its scores and call |
| `skin_overlay.tif` | image and traces as channels, for Fiji |
| `skin_summary.json` | settings, totals and warnings |

## Results on our six stacks

One wild-type (WT) sample at three positions, and two RhoJ knockout (KO) samples. Lengths are in voxels, because the voxel size is not recorded in the files.

| Stack | Corrected neuTube trace | VesselClear trace | Corrected trace found again | Listed hair still traced |
|---|---|---|---|---|
| WT, position 3 | 49,004 | 91,836 | 87% | no hairs listed |
| WT, position 4 | 42,717 | 91,124 | 92% | no hairs listed |
| WT, position 5 | 54,605 | 102,824 | 89% | no hairs listed |
| KO 1, position 1 | 40,183 | 129,278 | 92% | 4% |
| KO 1, position 4 | 32,509 | 54,254 | 87% | 10% |
| KO 2, position 6 | 39,245 | 78,550 | 89% | 9% |

- **Compared with neuTube's automatic mode**, on matching blocks: neuTube found 90–96% of the corrected trace but followed 99% of the listed hairs. VesselClear found 86–93% and followed 12%.
- **Additional vessels:** of 168 additional pieces checked blind, 71% were judged vessels, 20% unsure and 10% false.
- **KO vs WT**, first 20 slices below the skin surface: small vessels are 16% lower in KO, medium 48% and wide 92%.

**Please keep in mind**
- The blinded check was made by an AI. No expert has reviewed the traces.
- With one WT and two KO samples, the difference cannot be attributed to RhoJ. Hair growth stage may differ too.
- The neuTube files supplied with the images were corrected by hand and are incomplete, so they are not a full ground truth.
- VesselClear misses faint capillaries. On synthetic vessels it found 71–74% of the length, and 81–86% of what it traced was correct.
- It was tested only on these six stacks. Check the first results on other tissue or staining.

## What is in this repository

```
src/vesselclear/      the software package
  study/              training code and code tied to our six stacks (not installed with the package)
tests/                automatic tests
examples/             example table for `vesselclear groups`
results/swc/          final VesselClear traces of the six stacks
reports/html/         the report and image viewer
reports/templates/    text of the report, filled in by scripts/report/build.py
scripts/              every step from training to the report; see scripts/README.md
docs/                 earlier reports, original project instructions, checksums of the input files
Vessel_samples_C57_WT_KO_3D_neuTube/   supplied traces and the hair list
```

Not in the repository: the original image stacks (`.tif`), the trained networks (`models/`) and the intermediate results (`outputs/`). The images in the report are half size and compressed.

## Develop

```
pip install -e "./VesselClear[dev,study]"
cd VesselClear && pytest
```

`requirements.lock` lists the exact versions used for the study.

## License and citation

- **Network and traces: noncommercial research only.** The network is derived from vesselFM, whose [weights license](https://huggingface.co/bwittmann/vesselFM) also covers models and results made from it. Anyone who receives the network must also receive that license.
- **Code:** no license has been chosen yet.

If you use VesselClear, please cite vesselFM:

> Wittmann, B., Wattenberg, Y., Amiranashvili, T., Shit, S., Menze, B. vesselFM: A Foundation Model for Universal 3D Blood Vessel Segmentation. CVPR 2025, pp. 20874–20884.
