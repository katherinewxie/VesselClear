"""Collect the per-stack numbers used in the report. usage: scripts/report/summary.py  -> outputs/report/summary.json"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2]
J = lambda p: json.load(open(R / p))
LAB = {
    "WT4_cd31_red_3": ("WT, position 3", "WT4"),
    "WT4_cd31_red_4": ("WT, position 4", "WT4"),
    "WT4_cd31_red_5": ("WT, position 5", "WT4"),
    "rhojko_CD31_1_Position1": ("KO 1, position 1", "rhojko"),
    "rhojko_CD31_1_Position4": ("KO 1, position 4", "rhojko"),
    "rhojko2_CD31_1_Position6": ("KO 2, position 6", "rhojko2"),
}
S = []
for n, (label, sample) in LAB.items():
    e = J(f"outputs/final/swc/{n}_eval.json")
    first = J(f"outputs/first_version/swc/{n}_eval.json")  # original vesselFM with rule-based hair removal
    split = J(f"outputs/validation/split/{n}_split.json")["all"]
    S.append(dict(
        id=n, label=label, sample=sample, new=round(e["length_new"]), old=round(e["length_old"]), recall=e["recall_3"], chance=e["chance_3"], hair=e["hair_3"],
        first=round(first["length_new"]), recall_first=first["recall_3"], hair_first=first["hair_3"],
        split={k: {q: round(v[q], 3) for q in ("tube", "found_again")} for k, v in split.items()},
    ))
(R / "outputs/report").mkdir(parents=True, exist_ok=True)
json.dump(S, open(R / "outputs/report/summary.json", "w"), indent=1)
for s in S:
    print({k: v for k, v in s.items() if k != "split"})
