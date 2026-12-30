"""usage: scripts/validation/review_rates.py [review|review_final]. Blinded AI calls (made from the sheets before the keys were opened), and the rates they give.
Not an expert review. Everything not listed was called a vessel."""
import sys, csv, json; sys.path[:0] = ["src"]
import numpy as np; from vesselclear.study.data import *
def wilson(k, n, z=1.96):
    """95% range of a proportion."""
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
ROUND = {"review": {"rhojko_CD31_1_Position4": ([2,8,11,13,18,19,20,21,23,27,28,30,31,35,36], [4,5,9,24]), "rhojko_CD31_1_Position1": ([1,8,10,18,21,27,30], [2,35]), "rhojko2_CD31_1_Position6": ([3,12,13,16,28,29,33,35], [1,7,8,17,19,21]),
     "WT4_cd31_red_3": ([3,6,11,12,14,15,20,23,32], [2,10,17,22,24,28,31]), "WT4_cd31_red_4": ([1,6,14,16,18,26,28,30,33,34], [3,15,19]), "WT4_cd31_red_5": ([5,9,15,18,19,22,28,31,32,33,34,35], [12,14])},
 "review_final": {"WT4_cd31_red_3": ([1,2,4,18,22,31,33], [5,12,14,19]), "WT4_cd31_red_4": ([5,6,12,13,15,26,36], [1,9,11,17,29]), "WT4_cd31_red_5": ([8,9,14,16,24,27,28,31,34], [2,7,30,35]),
     "rhojko_CD31_1_Position1": ([8,9,12,25,29,32], [6,23,27,28,35]), "rhojko_CD31_1_Position4": ([4,19,21,29,34], [8,11,12,17,20,31]), "rhojko2_CD31_1_Position6": ([18,21,26,34,35,36], [1,2,8,9,17,22,27,28,29])}}
SET = (sys.argv[1:] or ["review_final"])[0]; C = ROUND[SET]
O = ROOT / f"outputs/validation/{SET}"; R = []
for n in STACKS:
    s = list(csv.DictReader(open(O / f"{n}_sheet.csv"))); bad, un = C[n]
    for q in s: i = int(q["number"]); q["ai_provisional"] = "false" if i in bad else "unsure" if i in un else "vessel"
    with open(O / f"{n}_sheet.csv", "w", newline="") as h: w = csv.DictWriter(h, s[0].keys()); w.writeheader(); w.writerows(s)
    key = {q["number"]: q["kind"] for q in csv.DictReader(open(O / f"{n}_KEY.csv"))}; R += [dict(stack=n, group=n[:2], kind=key[q["number"]], call=q["ai_provisional"], depth=float(q["depth_below_surface"]), n=q["number"]) for q in s]
out = []
def rate(nm, q):
    q = list(q); k = {c: sum(r["call"] == c for r in q) for c in ("vessel", "unsure", "false")}; lo, hi = wilson(k["false"], len(q)); out.append(dict(set=nm, n=len(q), **k, false_pct=round(100 * k["false"] / len(q), 1), false_lo=round(100 * lo, 1), false_hi=round(100 * hi, 1))); print(out[-1])
for k in ("confirmed", "control", "additional"): rate(k, (r for r in R if r["kind"] == k))
A = [r for r in R if r["kind"] == "additional"]
for g in ("WT", "rh"):
    rate(f"additional {g}", (r for r in A if r["group"] == g))
    for nm, f in (("0-20", lambda d: d < 20), ("20+", lambda d: d >= 20)): rate(f"additional {g} {nm}", (r for r in A if r["group"] == g and f(r["depth"])))
for n in STACKS: rate(f"additional {n}", (r for r in A if r["stack"] == n))
print({n: [r["n"] for r in A if r["stack"] == n and r["call"] == "false"] for n in STACKS}, {n: [r["n"] for r in R if r["stack"] == n and r["kind"] == "confirmed" and r["call"] != "vessel"] for n in STACKS}, {n: [r["n"] for r in R if r["stack"] == n and r["kind"] == "control" and r["call"] != "false"] for n in STACKS})
json.dump(out, open(O / "rates.json", "w"), indent=1)
