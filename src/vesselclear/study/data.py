"""Registry of the six stacks of this study and their traces."""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import tifffile
from ..io import load_swc

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "Vessel_samples_C57_WT_KO_3D_neuTube"  # original stacks (not in git) and manually corrected traces
HAIR_CSV = RAW / "trace_check" / "KO_hair_traces.csv"

# neuTube traces that a person corrected by hand; they are not raw neuTube output
STACKS = {
    "WT4_cd31_red_3": "WT_4_cd31_c57_image3_manual.swc",
    "WT4_cd31_red_4": "WT_4_cd31_c57_image4manul.swc",
    "WT4_cd31_red_5": "WT_4_cd31_c57_image5manul.swc",
    "rhojko_CD31_1_Position1": "KO_cd31_1_p1l.swc",
    "rhojko_CD31_1_Position4": "ko_cd31_1_p4.swc",
    "rhojko2_CD31_1_Position6": "KO2_cd31_6_manual.swc",
}
# tuning regions: (stack, y0, y1, x0, x1), all z
REGIONS = {
    "R1": ("WT4_cd31_red_4", 200, 712, 200, 712),
    "R2": ("rhojko_CD31_1_Position4", 384, 896, 256, 768),
}


def load_stack(name: str) -> np.ndarray:
    a = tifffile.imread(RAW / f"{name}.tif")
    if a.ndim != 3:
        raise ValueError(f"{name}: expected a 3D single-channel stack, got shape {a.shape}")
    return a


def load_trace(name: str) -> np.ndarray:
    return load_swc(RAW / STACKS[name])


def load_hair_nodes(name: str, csv_path=HAIR_CSV) -> dict[int, str]:
    """Map SWC node id -> 'likely hair' / 'unsure' (the edge node->parent carries the call)."""
    out: dict[int, str] = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            if r["image"] == name:
                for i in r["swc_node_ids"].split():
                    out[int(i)] = r["call"]
    return out
