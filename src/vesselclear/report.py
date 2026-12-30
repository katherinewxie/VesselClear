"""One self-contained HTML page for one traced stack: overview images, 3D view, measurements and checks."""

from __future__ import annotations
import base64
import html
import io
import json
from pathlib import Path
import numpy as np
from .measure import points

ASSETS = Path(__file__).parent / "assets"
HELP = (
    "<p class=soft>Choose slices with the two handles, the number boxes or the list; drag the bar between the handles to move "
    "through the stack. In 3D, drag to turn and Shift + drag to move. Ctrl + scroll zooms in both views. "
    "Depth is stretched in 3D so that layers are easier to see.</p>"
)
VESSEL, HAIR, UNSURE, REF = "#4fb3ff", "#ff9d4d", "#b9a5ff", "#ffe066"


def encode_lines(rows, classes=None):
    """SWC rows -> polylines as flat lists x, y, z, dx, dy, dz, ... A line ends where the class changes.

    `classes` gives one label per row; a link has the class of its child node. Returns {class: [line, ...]}.
    """
    classes = np.zeros(len(rows), int) if classes is None else classes
    ix = {int(r[0]): i for i, r in enumerate(rows)}
    parent = [ix.get(int(r[6]), -1) for r in rows]
    out, tail = {}, {}
    for i, p in enumerate(parent):
        if p < 0:
            continue
        c = classes[i]
        line = tail.pop((p, c), None)
        if line is None:
            line = [p]
            out.setdefault(c, []).append(line)
        line.append(i)
        tail[(i, c)] = line
    enc = {}
    for c, L in out.items():
        for line in L:
            q = np.rint(rows[line][:, 2:5]).astype(int)
            q = q[np.r_[True, (np.diff(q, axis=0) != 0).any(1)]]
            if len(q) > 1:
                enc.setdefault(c, []).append(np.vstack([q[:1], np.diff(q, axis=0)]).ravel().tolist())
    return enc


def encode_stack(stack, size=512, quality=75):
    """The stain for the page's viewer: one gray WebP per slice, at most `size` pixels wide or high.

    8-bit stacks keep their values. Others are scaled once for the whole stack, so slices stay comparable.
    """
    from PIL import Image

    if stack.dtype != np.uint8:
        top = float(np.percentile(stack[:, ::4, ::4], 99.9)) or 1.0
        stack = [np.clip(s * (255 / top), 0, 255).astype(np.uint8) for s in stack.astype(np.float32)]
    out = []
    for s in stack:
        im = Image.fromarray(s)
        k = min(1, size / max(im.size))
        if k < 1:
            im = im.resize([max(1, round(v * k)) for v in im.size], Image.BOX)
        b = io.BytesIO()
        im.save(b, "WEBP", quality=quality, method=4)
        out.append(base64.b64encode(b.getvalue()).decode())
    return dict(width=im.size[0], height=im.size[1], slices=out)


def projection(stack, lo, hi):
    """Brightest value over slices lo..hi, stretched to 8 bits."""
    m = stack[lo:hi].max(0).astype(np.float32)
    a, b = np.percentile(m, [1, 99.7])
    return np.clip((m - a) / max(b - a, 1e-6) * 255, 0, 255).astype(np.uint8)


def overlay(stack, lo, hi, traces, dim=0.75):
    """RGB projection with traces drawn on it. `traces`: list of (rows, '#rrggbb')."""
    from scipy import ndimage as nd

    im = np.repeat((projection(stack, lo, hi) * dim)[..., None], 3, 2)
    for rows, color in traces:
        if not len(rows):
            continue
        P = points(rows)[0]
        P = P[(P[:, 2] >= lo - 0.5) & (P[:, 2] < hi - 0.5)]
        m = np.zeros(stack.shape[1:], bool)
        i = np.rint(P[:, 1::-1]).astype(int)
        i = i[((i >= 0) & (i < m.shape)).all(1)]
        m[i[:, 0], i[:, 1]] = True
        im[nd.binary_dilation(m)] = [int(color[k : k + 2], 16) for k in (1, 3, 5)]
    return im.astype(np.uint8)


def _uri(im, quality=82, size=900):
    from PIL import Image

    p = Image.fromarray(im)
    p.thumbnail((size, size))
    b = io.BytesIO()
    p.save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def table(head, body):
    e = lambda x: html.escape(str(x))
    return (
        '<div class="scroll"><table><tr>'
        + "".join(f"<th>{e(h)}</th>" for h in head)
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in body)
        + "</table></div>"
    )


def write(
    out,
    name,
    stack,
    rows,
    measures,
    checks=None,
    comparison=None,
    hair=None,
    unsure=None,
    ref=None,
    voxel=None,
):
    """Write the page and return its path."""
    Z = len(stack)
    traces = [(rows, VESSEL)] + ([(hair, HAIR)] if hair is not None else [])
    step = max(10, int(np.ceil(Z / 4)))
    figs = "".join(
        f'<figure><div class="pair"><img alt="Image, slices {a + 1} to {min(a + step, Z)}" src="{_uri(projection(stack, a, a + step))}">'
        f'<img alt="Same with traces" src="{_uri(overlay(stack, a, a + step, traces))}"></div>'
        f"<figcaption>Slices {a + 1}–{min(a + step, Z)}, brightest value over depth. Right: traces drawn on top.</figcaption></figure>"
        for a in range(0, Z, step)
    )
    layers = [dict(name="Vessels", color=VESSEL, on=True, lines=encode_lines(rows).get(0, []))]
    for d, nm, c, on in (
        (hair, "Hairs, removed", HAIR, False),
        (unsure, "Uncertain, left out", UNSURE, False),
        (ref, "Reference trace", REF, False),
    ):
        if d is not None and len(d):
            layers.append(dict(name=nm, color=c, on=on, lines=encode_lines(d).get(0, [])))
    zscale = voxel[2] / voxel[0] / 2 if voxel else 1
    view = dict(name=name, shape=list(stack.shape), zscale=zscale, layers=layers, image=encode_stack(stack))
    if voxel:
        view["pixel"] = float(voxel[0])

    dens = "mm per mm³" if measures["units"] == "um" else "voxels per million tissue voxels"
    lim = measures["limits"]
    f = lambda v, n=0: "–" if v is None or v != v else f"{v:,.{n}f}"
    L = measures["layers"]
    body = [
        [f"Small vessels, radius up to {lim['small']:g}"] + [f(o["small"]) for o in L.values()],
        [f"Medium vessels, radius {lim['small']:g}–{lim['wide']:g}"] + [f(o["medium"]) for o in L.values()],
        [f"Wide vessels, radius over {lim['wide']:g}"] + [f(o["wide"], 1) for o in L.values()],
    ]
    if all("branch" in o for o in L.values()):
        body.append(["Branch points"] + [f(o["branch"], 1) for o in L.values()])
    body += [
        ["Mean distance to a vessel"] + [f(o["distance"], 1) for o in L.values()],
        ["Tissue filled by hair (%)"] + [f(100 * o["hair_volume"], 1) for o in L.values()],
    ]
    parts = [
        f"<h2>Vessels by depth below the tissue surface</h2><p class=soft>Vessel length in {dens}. Columns are slices below the surface.</p>",
        table(["Measurement"] + list(L), body),
    ]
    if checks:
        t, c = checks["traced"]["tube"], (checks["moved_copies"] or {}).get("tube")
        parts.append(
            f"<h2>Do the lines follow structures in the image?</h2><p><b>{100 * t:.0f}%</b> of the traced length passes a test for a closed bright tube"
            + (f", against {100 * c:.0f}% for the same lines moved to empty places" if c is not None else "")
            + ". This separates real structures from noise. It does not separate vessels from other tubes such as hairs.</p>"
        )
    if comparison:
        q = comparison
        parts.append(
            "<h2>Against the reference trace</h2>"
            + table(
                ["Measure", "Value"],
                [
                    ["Length, this trace", f(q["length_new"])],
                    ["Length, reference", f(q["length_ref"])],
                    [
                        "Reference found in this trace, within 3 voxels",
                        f"{100 * q['ref_found_in_new']['3']:.0f}%",
                    ],
                    ["Same, by chance", f"{100 * q['chance']['3']:.0f}%"],
                    [
                        "This trace found in the reference, within 3 voxels",
                        f"{100 * q['new_found_in_ref']['3']:.0f}%",
                    ],
                ],
            )
            + "<p class=soft>Lines missing from the reference are errors only if the reference is complete.</p>"
        )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(name)} – VesselClear</title>
<style>{(ASSETS / "style.css").read_text()}main{{max-width:1320px}}.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:10px}}</style></head><body><main>
<h1>{html.escape(name)}</h1><p>{Z} slices of {stack.shape[1]} × {stack.shape[2]}. Traced vessel length: {measure_length(rows, voxel)}.</p>
<div id="view"></div>{HELP}
{"".join(parts)}<h2>Image and traces by depth</h2>{figs}
</main><script>{(ASSETS / "viewer.js").read_text()}
vesselViewer(document.getElementById('view'),{json.dumps(view, separators=(",", ":")).replace("</", "<" + chr(92) + "/")});</script></body></html>"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def measure_length(rows, voxel=None):
    ix = {int(r[0]): i for i, r in enumerate(rows)}
    k = [i for i, r in enumerate(rows) if int(r[6]) in ix]
    d = rows[k][:, 2:5] - rows[[ix[int(rows[i][6])] for i in k]][:, 2:5]
    L = np.linalg.norm(d * np.array(voxel or (1, 1, 1)), axis=1).sum()
    return f"{L / 1000:,.1f} mm" if voxel else f"{L:,.0f} voxels"
