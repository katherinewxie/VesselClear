"""Build the HTML report in reports/html from result files. Numbers are read, not typed. usage: scripts/report/build.py [--no-images]"""
import sys, json, re, shutil; sys.path[:0] = ["src"]
from pathlib import Path
import numpy as np
from vesselclear import __version__
from vesselclear.report import ASSETS, HAIR, HELP, VESSEL, encode_stack, overlay, projection, table
from vesselclear.study.data import ROOT, STACKS, load_stack, load_swc, load_trace

OUT, T = ROOT / "reports/html", ROOT / "reports/templates"
J = lambda p: json.load(open(ROOT / p))
S = J("outputs/report/summary.json")                      # per stack: lengths, recall, review, repeatability, 3D structure
LAB = {s["id"]: s["label"] for s in S}
SAMPLE = {s["id"]: s["sample"] for s in S}
M = {(n, k): J(f"outputs/ko_vs_wt/{n}_{k}.json") for n in STACKS for k in ("new", "manual")}
RB, HC = J("outputs/ko_vs_wt/robust.json"), J("outputs/ko_vs_wt/hair_control.json")
BL = J("outputs/neutube_auto/block.json")
PH = {(b, v): J(f"outputs/validation/{b}/{v}/swc/phantom_score.json") for b in ("phantom", "phantom_ko") for v in ("v1", "v2")}
pc = lambda v, n=0: "–" if v is None else f"{100 * v:.{n}f}%"
num = lambda v, n=0: f"{v:,.{n}f}"
chg = lambda v: "–" if v != v else f"{v:+.0f}%".replace("-", "−")
V = dict(version=__version__)


# ---------- charts: inline SVG that follows the page colors ----------
def nice(m):
    p = 10 ** np.floor(np.log10(m / 4)); q = next(k for k in (1, 2, 2.5, 5, 10) if m / (k * p) <= 5) * p
    return np.arange(0, m + q * 0.01, q), q


def frame(w, h, l, r, t, b, ymax, title, fmt="{:,.0f}"):
    tk, _ = nice(ymax); y = lambda v: h - b - (h - b - t) * v / ymax
    s = f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><text class="ct" x="0" y="16">{title}</text>'
    s += "".join(f'<line class="gr" x1="{l}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text x="{l - 7}" y="{y(v) + 4:.1f}" text-anchor="end">{fmt.format(v)}</text>' for v in tk)
    return s, y


def dots(title, key, src="new", layer="0-20"):
    """One dot per image position, grouped by sample; a bar marks the mean of each sample."""
    v = {n: M[n, src]["layers"][layer][key] for n in STACKS}; w, h, l = 320, 250, 52
    s, y = frame(w, h, l, 6, 34, 34, max(v.values()) * 1.12, title, "{:,.0f}" if max(v.values()) > 20 else "{:,.0f}")
    for i, (sm, nm, c) in enumerate((("WT4", "WT", "wt"), ("rhojko", "KO 1", "ko"), ("rhojko2", "KO 2", "ko"))):
        x = l + (w - l - 6) * (i + 0.5) / 3; q = [n for n in STACKS if SAMPLE[n] == sm]; m = np.mean([v[n] for n in q])
        s += f'<line class="mean" x1="{x - 28:.0f}" x2="{x + 28:.0f}" y1="{y(m):.1f}" y2="{y(m):.1f}"/><text x="{x:.0f}" y="{h - 12}" text-anchor="middle">{nm}</text>'
        for j, n in enumerate(q):
            a = x + (j - (len(q) - 1) / 2) * 17; b = y(v[n]); t = f"<title>{LAB[n]}: {num(v[n], 0 if v[n] > 20 else 1)}</title>"
            s += f'<circle class="{c}" cx="{a:.1f}" cy="{b:.1f}" r="5.5">{t}</circle>' if c == "wt" else f'<rect class="{c}" x="{a - 5:.1f}" y="{b - 5:.1f}" width="10" height="10" transform="rotate(45 {a:.1f} {b:.1f})">{t}</rect>'
    return s + "</svg>"


def by_sample(f):
    """Mean over the positions of each sample."""
    return {sm: np.mean([f(n) for n in STACKS if SAMPLE[n] == sm], 0) for sm in ("WT4", "rhojko", "rhojko2")}


def curves(title, C, xs, xlab, xt, log=False):
    w, h, l, r, t, b = 480, 290, 52, 10, 34, 44; ymax = max(c.max() for c in C.values()) * 1.08
    if log:
        lo, hi = 0.1, 1000; y = lambda v: h - b - (h - b - t) * np.log10(v / lo) / np.log10(hi / lo)
        s = f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><text class="ct" x="0" y="16">{title}</text>' + "".join(f'<line class="gr" x1="{l}" x2="{w - r}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text x="{l - 7}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>' for v in (0.1, 1, 10, 100, 1000))
    else:
        s, y = frame(w, h, l, r, t, b, ymax, title)
    x = lambda v: l + 8 + (w - l - r - 16) * (v - xs[0]) / (xs[-1] - xs[0])
    s += "".join(f'<text x="{x(v):.1f}" y="{h - b + 18}" text-anchor="middle">{v:g}</text>' for v in xt) + f'<text x="{(l + w - r) / 2:.0f}" y="{h - 6}" text-anchor="middle">{xlab}</text>'
    for sm, c in C.items():
        ok = c > (0.1 if log else -1); seg = []
        for q, v, k in zip(xs, c, ok): seg.append(f"{'L' if seg and seg[-1] else 'M'}{x(q):.1f} {y(v):.1f}" if k else "")
        s += f'<path class="ln {"wt" if sm == "WT4" else "ko"}{" dash" if sm == "rhojko2" else ""}" d="{" ".join(q for q in seg if q)}"/>'
    return s + "</svg>"


KEY = '<p class="key"><span><svg viewBox="0 0 34 12"><path class="ln wt" d="M1 6H33"/></svg>WT, mean of 3 positions</span><span><svg viewBox="0 0 34 12"><path class="ln ko" d="M1 6H33"/></svg>KO 1, mean of 2 positions</span><span><svg viewBox="0 0 34 12"><path class="ln ko dash" d="M1 6H33"/></svg>KO 2, 1 position</span></p>'

# ---------- WT against KO ----------
R = {k: {q["measurement"]: q for q in t} for k, t in RB.items()}
main_, man = R["new|main|0-20"], R["manual|main|0-20"]
V["dots_new"] = "".join(dots(t, k) for t, k in (("Small, radius up to 4", "small"), ("Medium, radius 4–8", "medium"), ("Wide, radius over 8", "wide")))
V["dots_manual"] = "".join(dots(t, k, "manual") for t, k in (("Small, radius up to 4", "small"), ("Medium, radius 4–8", "medium"), ("Wide, radius over 8", "wide")))
prof = lambda k: by_sample(lambda n: np.convolve([p[k] for p in M[n, "new"]["profile"]][:32], np.ones(3) / 3, "valid"))
V["profiles"] = curves("Small vessels", prof("small"), np.arange(1.5, 31.5), "slices below the tissue surface", (5, 10, 15, 20, 25, 30)) + curves("Medium vessels", prof("medium"), np.arange(1.5, 31.5), "slices below the tissue surface", (5, 10, 15, 20, 25, 30))
hist = by_sample(lambda n: np.add.reduceat(np.array(M[n, "new"]["layers"]["0-20"]["radius_hist"]), np.arange(0, 32, 2))[1:13])
V["radius"] = curves("Vessel length by radius, slices 0–20", hist, np.arange(1.5, 13.5), "vessel radius (voxels)", (2, 4, 6, 8, 10, 12), log=True)
V["key"] = KEY
gap = {r: 100 * ((hist["rhojko"][r - 1] + hist["rhojko2"][r - 1]) / 2 / hist["WT4"][r - 1] - 1) for r in range(1, 9)}   # KO against WT by radius, r to r + 1
V["gap_2"], V["gap_3"], V["gap_5"], V["gap_7"] = (chg(gap[r]).lstrip("−+") for r in (2, 3, 5, 7))
cols = list(STACKS)


def ktable(t, rows):
    f = lambda v, d: num(100 * v if d == "%" else v, 1 if d == "%" else d)
    return table(["Measurement"] + [LAB[n].replace(", position", ", pos.") for n in cols] + ["WT", "KO", "KO against WT", "All KO positions on one side of all WT"],
                 [[lab] + [f(t[k]["stacks"][n], d) for n in cols] + [f(t[k]["mean"]["WT"], d), f(t[k]["mean"]["KO"], d), "–" if d == "%" else chg(t[k]["change_pct"]), "yes" if t[k]["separated"] else "no"] for lab, k, d in rows])


LONG = [("Small vessels (radius up to 4)", "small", 0), ("Small, outside hairs", "small_outside_hair", 0), ("Medium vessels (radius 4–8)", "medium", 0), ("Medium, outside hairs", "medium_outside_hair", 0), ("Wide vessels (radius over 8)", "wide", 1), ("All vessels", "total", 0), ("Branch points", "branch", 1), ("Mean distance to a vessel (voxels)", "distance", 1), ("Tissue filled by hair (%)", "hair_volume", "%")]
for l in ("0-10", "10-20", "0-20", "20-40"): V["table_" + l.replace("-", "_")] = ktable(R[f"new|main|{l}"], LONG)
V["table_manual"] = ktable(man, [r for r in LONG if r[1] not in ("branch", "hair_volume")])
LAY = [("0–10 slices", "0-10"), ("10–20 slices", "10-20"), ("0–20 slices", "0-20"), ("20–40 slices", "20-40")]
star = lambda q: chg(q["change_pct"]) + (" *" if q["separated"] else "")
V["layers"] = table(["Depth below the surface", "Small", "Small, outside hairs", "Medium", "Medium, outside hairs", "Wide", "Branch points"], [[nm] + [star(R[f"new|main|{l}"][k]) for k in ("small", "small_outside_hair", "medium", "medium_outside_hair", "wide", "branch")] for nm, l in LAY])
VAR = [("As reported", "new|main|0-20"), ("Size limits 3 and 7 in place of 4 and 8", "new|small up to 3, wide over 7|0-20"), ("Size limits 5 and 9", "new|small up to 5, wide over 9|0-20"), ("Tissue surface 3 slices higher", "new|surface 3 slices higher|0-20"), ("Tissue surface 3 slices lower", "new|surface 3 slices lower|0-20"), ("Manually corrected neuTube traces", "manual|main|0-20")]
FA = J("outputs/ko_vs_wt/false_adjust.json")["result"]
fa = lambda k, c: chg(FA[k][c]["change"]) + (" *" if FA[k][c]["apart"] else "")
V["false_adjust"] = table(["Slices 0–20", "As traced", "False lines taken away", "Worst case"], [[nm] + [fa(k, c) for c in ("traced", "reviewed", "worst")] for nm, k in (("Small vessels", "small_all"), ("Small, outside hairs", "small_outside_hair"), ("Medium vessels", "medium_all"), ("Medium, outside hairs", "medium_outside_hair"), ("Wide vessels", "wide_all"))])
V["fw"], V["fk"] = (f"{next(r['false_pct'] for r in J('outputs/validation/review_final/rates.json') if r['set'] == k):.0f}%" for k in ("additional WT 0-20", "additional rh 0-20"))
V["sensitivity"] = table(["Choice, slices 0–20", "Small", "Medium", "Wide"], [[nm] + [star(R[k][q]) for q in ("small", "medium", "wide")] for nm, k in VAR])
hc = lambda l, k: [100 * (r["hairs"][l][k] / r["clean"][l][k] - 1) for r in HC.values()]
rng = lambda v: chg(v[0]) + " and " + chg(v[1])
V["control"] = table(["Slices 0–20", "WT with KO hairs pasted in, two stacks", "Real KO against WT"], [[nm, rng(hc("0-20", k)), chg(main_[k]["change_pct"])] for nm, k in (("Small vessels", "small"), ("Small, outside hairs", "small_outside_hair"), ("Medium vessels", "medium"), ("Medium, outside hairs", "medium_outside_hair"), ("Wide vessels", "wide"), ("Branch points", "branch"), ("Mean distance to a vessel", "distance"))])
V["control_deep"] = table(["Slices 20–40", "WT with KO hairs pasted in, two stacks", "Real KO against WT"], [[nm, rng(hc("20-40", k)), chg(R["new|main|20-40"][k]["change_pct"])] for nm, k in (("Small vessels", "small"), ("Medium vessels", "medium"), ("Wide vessels", "wide"), ("Branch points", "branch"))])
for k in ("small", "medium", "wide", "total", "branch", "small_outside_hair", "medium_outside_hair", "distance"):
    V["ko_" + k] = chg(main_[k]["change_pct"]).lstrip("−+"); V["man_" + k] = chg(man[k]["change_pct"]).lstrip("−+") if k in man and man[k]["change_pct"] == man[k]["change_pct"] else ""
V["ctl_small"], V["ctl_medium"], V["ctl_wide"], V["ctl_branch"] = (rng(hc("0-20", k)) for k in ("small", "medium", "wide", "branch"))
V["hist_note"] = "Lengths below 0.1 are not drawn."

# ---------- against neuTube ----------
ends = lambda v: (lambda v: (pc(min(v))[:-1], pc(max(v))))(list(v))  # "87" and "92%", to be written as 87–92%
V["full"] = table(["Stack", "Length, manually corrected", "Length, VesselClear", "Ratio", "Corrected trace found again", "By chance", "Listed hair still traced"], [[s["label"], num(s["old"]), num(s["new"]), f"{s['new'] / s['old']:.1f}×", pc(s["recall"]), pc(s["chance"]), "no hairs" if s["hair"] is None else pc(s["hair"])] for s in S])
V["recall_lo"], V["recall_hi"] = ends(s["recall"] for s in S); V["ratio_lo"], V["ratio_hi"] = (f"{f(s['new'] / s['old'] for s in S):.1f}" for f in (min, max))
V["miss_lo"], V["miss_hi"] = f"{100 - round(100 * max(s['recall'] for s in S))}", f"{100 - round(100 * min(s['recall'] for s in S))}%"
V["tests"] = (T / "tests.html").read_text()
V["hair_lo"], V["hair_hi"] = (pc(f(s["hair"] for s in S if s["hair"] is not None)) for f in (min, max))
have = [n for n in STACKS if "auto" in BL[n]]; ko = [n for n in have if not n.startswith("WT")]; wt = [n for n in have if n.startswith("WT")]
three = ("auto", "manual", "vesselclear")
sh = lambda n, m: BL[n][m]["in_hair"] / BL[n][m]["length"]
V["block"] = table(["Block", "Measure", "neuTube, automatic", "neuTube, manually corrected", "VesselClear, automatic"], [r for n in have for r in (
    [LAB[n], "Total length (voxels)"] + [num(BL[n][m]["length"]) for m in three], ["", "Corrected trace found"] + [pc(BL[n]["auto"]["found"]), "is the reference", pc(BL[n]["vesselclear"]["found"])],
    *([["", "Listed hairs followed", pc(BL[n]["auto"]["hair_followed"]), "–", pc(BL[n]["vesselclear"]["hair_followed"])], ["", "Share of length inside hairs"] + [pc(sh(n, m)) for m in three]] if n in ko else ()))])
pool = lambda m: pc(sum(BL[n][m]["hair_followed"] * BL[n][m]["listed_hair"] for n in ko) / sum(BL[n][m]["listed_hair"] for n in ko))  # all KO blocks together
rg = lambda f, g=pc: (lambda v: g(min(v)) if g(min(v)) == g(max(v)) else f"{g(min(v))[:-1] if g is pc else g(min(v))}–{g(max(v))}")(f)
V.update(auto_found=rg([BL[n]["auto"]["found"] for n in have]), vc_found=rg([BL[n]["vesselclear"]["found"] for n in have]), auto_hair=rg([sh(n, "auto") for n in ko]), vc_hair=rg([sh(n, "vesselclear") for n in ko]), man_hair=rg([sh(n, "manual") for n in ko]), auto_listed=pool("auto"), vc_listed=pool("vesselclear"), blocks=len(have))
rv = {r["set"]: r for r in J("outputs/validation/review_final/rates.json")}
V["review"] = table(["Pieces checked", "Number", "Vessel", "Unsure", "False", "False, 95% range"], [[nm, r["n"], r["vessel"], r["unsure"], f"{r['false']} ({r['false_pct']:.0f}%)", f"{r['false_lo']:.0f}–{r['false_hi']:.0f}%"] for nm, k in (("Also in the corrected traces", "confirmed"), ("Decoys: traces moved to empty places", "control"), ("Additional vessels, all", "additional"), ("Additional, WT, slices 0–20", "additional WT 0-20"), ("Additional, WT, deeper", "additional WT 20+"), ("Additional, KO, slices 0–20", "additional rh 0-20"), ("Additional, KO, deeper", "additional rh 20+")) for r in [rv[k]]])
V["n_add"], V["add_vessel"], V["add_unsure"], V["add_false"] = rv["additional"]["n"], *(f"{100 * rv['additional'][k] / rv['additional']['n']:.0f}%" for k in ("vessel", "unsure", "false"))
p2 = lambda k: " / ".join(pc(PH[b, "v2"][k]) for b in ("phantom", "phantom_ko"))
br = lambda k: " / ".join(pc(PH[b, "v2"]["recall_by_brightness"][k]) for b in ("phantom", "phantom_ko"))
V["known"] = table(["Synthetic vessels, two stacks", "Result"], [["Traced length that is a true vessel", p2("precision_3")], ["True vessel length found", p2("recall_3")], ["Found, faintest quarter of the range", br("2-4")], ["Found, brightest", br("10-16")], ["Found, inside hairs", p2("recall_in_hair")], ["Radius, typical error (voxels)", " / ".join(num(PH[b, "v2"]["radius_error_median"], 2) for b in ("phantom", "phantom_ko"))]])
V["prec"], V["rec"] = p2("precision_3").replace(" / ", " and "), p2("recall_3").replace(" / ", " and ")
V["split"] = table(["Stack", "Vessels also in the corrected trace", "Additional vessels", "Moved copies (chance)"], [[s["label"]] + [pc(s["split"][k]["found_again"], 1 if k == "control" else 0) for k in ("confirmed", "additional", "control")] for s in S])
V["split_lo"], V["split_hi"] = ends(s["split"]["additional"]["found_again"] for s in S)
sec = [J(f"outputs/final/swc/{n}_summary.json")["hair"] for n in STACKS]; V["min_lo"], V["min_hi"] = (f"{f((q['seconds'] + q['seconds_trace']) / 60 for q in sec):.0f}" for f in (min, max))
V["options"] = "".join(f'<option value="{n}">{LAB[n]}</option>' for n in STACKS)

# ---------- pictures and viewer data ----------
EX = [("rhojko_CD31_1_Position4", 2, 10), ("rhojko2_CD31_1_Position6", 14, 22), ("WT4_cd31_red_3", 8, 18)]
if "--no-images" not in sys.argv:
    from PIL import Image
    (OUT / "img").mkdir(parents=True, exist_ok=True); (OUT / "data").mkdir(exist_ok=True)
    for n, lo, hi in EX:
        a = load_stack(n)[:, 256:768, 256:768]; sh_ = lambda d: d - np.array([0, 0, 256, 256, 0, 0, 0])
        vc = [(sh_(load_swc(ROOT / f"outputs/final/swc/{n}_hair.swc")), HAIR), (sh_(load_swc(ROOT / f"outputs/final/swc/{n}.swc")), VESSEL)]
        for nm, im in (("image", np.repeat(projection(a, lo, hi)[..., None], 3, 2)), ("auto", overlay(a, lo, hi, [(load_swc(ROOT / f"outputs/neutube_auto/block/{n}.swc"), VESSEL)])), ("manual", overlay(a, lo, hi, [(sh_(load_trace(n)), VESSEL)])), ("vesselclear", overlay(a, lo, hi, vc))):
            Image.fromarray(im).save(OUT / f"img/{n}_{nm}.jpg", quality=86)
    for n in STACKS:
        d = J(f"outputs/report/{n}.json"); L = d["lines"]; lay = [("Found by both", "#6fb7ff", L.get("both", []), 1), ("VesselClear only", "#4fd18b", L.get("new", []), 1), ("Corrected neuTube trace only", "#ff6b6b", L.get("missed", []), 1), ("Hairs, removed", HAIR, L.get("hair", []), 0), ("Uncertain, left out", "#b9a5ff", L.get("unsure", []), 0)]
        (OUT / f"data/{n}.js").write_text(f'VC_DATA["{n}"]=' + json.dumps(dict(name=n, shape=d["shape"], layers=[dict(name=a, color=c, lines=q, on=bool(o)) for a, c, q, o in lay]), separators=(",", ":")) + ";")
        (OUT / f"data/{n}_stain.js").write_text(f'VC_STAIN["{n}"]=' + json.dumps(encode_stack(load_stack(n)), separators=(",", ":")) + ";")   # half size; script files, because pages opened from disk may not read image files
CAP = {"rhojko_CD31_1_Position4": "KO 1, position 4, slices 3–10", "rhojko2_CD31_1_Position6": "KO 2, position 6, slices 15–22", "WT4_cd31_red_3": "WT, position 3, slices 9–18"}
for n, *_ in EX:
    lo, hi = next((a, b) for m, a, b in EX if m == n)
    V["fig_" + SAMPLE[n]] = '<figure><div class="four">' + "".join(f'<div><img loading="lazy" src="img/{n}_{k}.jpg" alt="{t}, {CAP[n]}" width="512" height="512"><span>{t}</span></div>' for k, t in (("image", "Image"), ("auto", "neuTube, automatic"), ("manual", "neuTube, manually corrected"), ("vesselclear", "VesselClear, automatic"))) + f"</div><figcaption>{CAP[n]}, 512 × 512 pixels. Blue: traced as vessel. Orange: recognized as hair and left out. <a href='viewer.html#stack={n}&amp;from={lo + 1}&amp;to={hi}&amp;zoom=2'>Open these slices in the image viewer</a></figcaption></figure>"

# ---------- pages ----------
V["help"] = HELP
PAGES = [("index", "Overview"), ("viewer", "Image viewer"), ("comparison", "Comparison with neuTube"), ("ko_vs_wt", "KO against WT"), ("software", "Software")]
OUT.mkdir(parents=True, exist_ok=True); shutil.copy(ASSETS / "viewer.js", OUT); (OUT / "style.css").write_text((ASSETS / "style.css").read_text() + (T / "extra.css").read_text())
for p, nm in PAGES:
    body = (T / f"{p}.html").read_text(); title = re.search(r"<h1>(.*?)</h1>", body, re.S).group(1)
    body = re.sub(r"\{\{(\w+)\}\}", lambda m: str(V[m.group(1)]), body)
    nav = "".join(f'<a href="{q}.html"{" aria-current=page" if q == p else ""}>{t}</a>' for q, t in PAGES)
    (OUT / f"{p}.html").write_text(f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{nm} – VesselClear</title><link rel="stylesheet" href="style.css"></head><body class="{p}"><nav><b>VesselClear</b>{nav}</nav><main>\n{body}\n</main></body></html>\n')
left = [m for p, _ in PAGES for m in re.findall(r"\{\{.*?\}\}", (OUT / f"{p}.html").read_text())]
print("written", OUT, "| unfilled:", left or "none"); print({k: v for k, v in V.items() if len(str(v)) < 40})
