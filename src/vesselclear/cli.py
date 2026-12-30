"""Command line. Run `vesselclear COMMAND --help` for the options of each command."""

from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from .io import InputError, load_swc, read_stack, sibling


def _hair(swc):
    import tifffile

    p = sibling(swc, "_hairmask.tif")
    if not p.exists():
        print(
            f"note: {p.name} not found, so hair is unknown and hair measurements are left empty (nan)",
            file=sys.stderr,
        )
        return None
    return tifffile.imread(p) > 0


def _graph(swc):
    from .measure import load_graph

    p = sibling(swc, "_graph.graphml")
    return load_graph(p) if p.exists() else None


def _voxel_rows(swc):
    """SWC rows, which must be in voxels to be laid over the image."""
    with open(swc) as f:
        if any(line.startswith("# units: um") for line in (f.readline() for _ in range(5))):
            raise InputError(
                f"{swc} is in micrometers; this command needs a trace in voxels (the default of `trace`)"
            )
    return load_swc(swc)


def cmd_trace(a):
    from .api import load_config, pick_device, trace_stack

    if a.swc_units == "um" and not a.voxel_size:
        raise InputError("--swc-units um needs --voxel-size")
    if a.output and (len(a.input) > 1 or a.output_dir):
        raise InputError("--output names one file; use --output-dir for several stacks")
    if not a.output and not a.output_dir:
        raise InputError("give --output FILE.swc or --output-dir FOLDER")
    cfg, dev = load_config(a.config), pick_device(a.device)
    if dev == "cpu":
        print("no GPU in use: tracing on the CPU works but can take hours for a large stack", file=sys.stderr)
    failed = 0
    for f in a.input:
        out = Path(a.output) if a.output else Path(a.output_dir) / (Path(f).stem + ".swc")
        try:
            r = trace_stack(
                f,
                cfg,
                a.weights,
                dev,
                a.channel,
                (lambda s: print("  " + s, file=sys.stderr)) if a.verbose else (lambda *_: None),
            )
            s = r.save(out, a.voxel_size, a.swc_units, not a.no_extras)
        except InputError as e:
            if len(a.input) == 1:
                raise
            print(f"skipped {f}: {e}", file=sys.stderr)
            failed += 1
            continue
        keys = ("nodes", "length_voxels", "length_um", "components", "loops", "uncertain_length")
        print(f"{out}  " + "  ".join(f"{k}={s[k]}" for k in keys if k in s))
        for w in s["warnings"]:
            print("  note: " + w, file=sys.stderr)
    return 1 if failed else 0


def cmd_check(a):
    from .segment import normalize
    from .validate import check

    print(json.dumps(check(normalize(read_stack(a.input, a.channel), "slice"), _voxel_rows(a.swc)), indent=1))


def _layers(items):
    out = {}
    for s in items or []:
        try:
            lo, hi = map(int, s.split("-"))
        except ValueError:
            raise InputError(f"--layers takes ranges such as 0-20, got {s}") from None
        out[s] = (lo, hi)
    return out or None


def _measure(stack, swc, a, drop=()):
    from .measure import measure

    vx = getattr(a, "voxel_size", None)
    return measure(
        _voxel_rows(swc), stack, _graph(swc), _hair(swc), drop, _layers(a.layers), a.small, a.wide, vx
    )


def cmd_measure(a):
    m = _measure(read_stack(a.input, a.channel), a.swc, a)
    out = Path(a.output) if a.output else sibling(a.swc, "_measures.json")
    out.write_text(json.dumps(m, indent=1))
    keys = [k for k in next(iter(m["layers"].values())) if k != "radius_hist"]
    w = csv.writer(sys.stdout)
    w.writerow(["measurement"] + list(m["layers"]))
    w.writerows([k] + [f"{o[k]:.4g}" for o in m["layers"].values()] for k in keys)
    print(f"written: {out}", file=sys.stderr)


def cmd_compare(a):
    from .compare import compare

    drop = [int(x) for x in Path(a.exclude).read_text().split()] if a.exclude else ()
    r = compare(_voxel_rows(a.swc), _voxel_rows(a.reference), read_stack(a.input, a.channel).shape, drop)
    print(json.dumps(r, indent=1))


def cmd_groups(a):
    from .measure import group_table

    base = Path(a.table).parent
    with open(a.table, newline="") as f:
        R = list(csv.DictReader(f))
    need = {"image", "trace", "group", "sample"}
    if not R or not need <= set(R[0]):
        raise InputError(f"{a.table}: need columns {', '.join(sorted(need))}")
    entries = []
    for r in R:
        im, tr = (p if p.is_absolute() else base / p for p in (Path(r["image"]), Path(r["trace"])))
        entries.append(
            dict(
                name=r.get("name") or im.stem,
                group=r["group"],
                sample=r["sample"],
                measures=_measure(read_stack(im, a.channel), tr, a),
            )
        )
        print(f"measured {entries[-1]['name']}", file=sys.stderr)
    names = [e["name"] for e in entries]
    out = open(a.output, "w", newline="") if a.output else sys.stdout
    w = csv.writer(out)
    first = True
    keys = [
        k
        for k in (
            "small",
            "medium",
            "wide",
            "total",
            "small_outside_hair",
            "medium_outside_hair",
            "branch",
            "distance",
            "hair_volume",
        )
    ]
    for layer in entries[0]["measures"]["layers"]:
        for q in group_table(entries, layer, keys):
            if first:
                w.writerow(
                    ["layer", "measurement"]
                    + names
                    + [f"mean {g}" for g in q["mean"]]
                    + ["change_pct", "all_stacks_on_one_side"]
                )
                first = False
            w.writerow(
                [layer, q["measurement"]]
                + [f"{q['stacks'][n]:.5g}" for n in names]
                + [f"{v:.5g}" for v in q["mean"].values()]
                + [f"{q.get('change_pct', float('nan')):.1f}", q.get("separated", "")]
            )
    if a.output:
        out.close()
    few = {
        g: len({e["sample"] for e in entries if e["group"] == g})
        for g in dict.fromkeys(e["group"] for e in entries)
    }
    if min(few.values()) < 3:
        print(
            "note: "
            + ", ".join(f"{g}: {n} sample(s)" for g, n in few.items())
            + ". That is too few to tell a group effect from ordinary differences between samples.",
            file=sys.stderr,
        )


def cmd_report(a):
    from . import report
    from .compare import compare
    from .segment import normalize
    from .validate import check

    stack = read_stack(a.input, a.channel)
    rows = _voxel_rows(a.swc)
    extra = lambda s: load_swc(sibling(a.swc, s)) if sibling(a.swc, s).exists() else None
    ref = _voxel_rows(a.reference) if a.reference else None
    out = report.write(
        a.output or Path(a.swc).with_suffix(".html"),
        a.name or Path(a.input).stem,
        stack,
        rows,
        _measure(stack, a.swc, a),
        check(normalize(stack, "slice"), rows),
        compare(rows, ref, stack.shape) if ref is not None else None,
        extra("_hair.swc"),
        extra("_uncertain.swc"),
        ref,
        a.voxel_size,
    )
    print(out)


def cmd_weights(a):
    from . import weights as W

    if a.install:
        print(f"installed: {W.install(a.install)}")
        return 0
    try:
        p = W.find()
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    known = W.KNOWN_SHA256.get(p.name)
    print(p)
    print(
        "checksum: "
        + ("matches the released file" if W.sha256(p) == known else "DIFFERS from the released file")
    )
    print("license: noncommercial research only (derived from vesselFM); this also covers the traces")


def parser():
    from . import __version__

    A = argparse.ArgumentParser(
        prog="vesselclear",
        description="Trace blood vessels in 3D microscopy stacks and keep hairs and other artifacts out.",
    )
    A.add_argument("--version", action="version", version=__version__)
    sub = A.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def add(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        (
            s.add_argument(
                "--channel", type=int, help="channel to use, counted from 0, for multi-channel files"
            )
            if name != "weights"
            else None
        )
        return s

    def sizes(s):
        s.add_argument(
            "--layers",
            nargs="+",
            metavar="A-B",
            help="slices below the tissue surface (default: 0-10 10-20 0-20 20-40)",
        )
        s.add_argument(
            "--small", type=float, default=4.0, help="largest radius of a small vessel (default 4)"
        )
        s.add_argument(
            "--wide", type=float, default=8.0, help="radius above which a vessel is wide (default 8)"
        )
        voxel(s)

    def voxel(s):
        s.add_argument(
            "--voxel-size", nargs=3, type=float, metavar=("X", "Y", "Z"), help="voxel size in micrometers"
        )

    s = add("trace", cmd_trace, "Trace one or more stacks and write SWC files.")
    s.add_argument("input", nargs="+")
    s.add_argument("--output", help="SWC file, for one stack")
    s.add_argument("--output-dir", help="folder, for one or more stacks")
    s.add_argument("--config", help="settings file (default: the built-in one)")
    s.add_argument("--weights", help="network file (default: see `vesselclear weights`)")
    s.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N (default auto)")
    s.add_argument("--swc-units", choices=["voxel", "um"], default="voxel")
    s.add_argument(
        "--no-extras", action="store_true", help="do not write the hair, uncertain and overlay files"
    )
    s.add_argument("--save-qc", action="store_true", help=argparse.SUPPRESS)  # the default since 0.3
    s.add_argument("--verbose", action="store_true")
    voxel(s)

    s = add("check", cmd_check, "Test whether a trace follows structures in its image. Needs no labels.")
    s.add_argument("input")
    s.add_argument("swc")

    s = add("measure", cmd_measure, "Vessel density by size class and depth layer.")
    s.add_argument("input")
    s.add_argument("swc")
    s.add_argument("--output", help="JSON file (default: next to the trace)")
    sizes(s)

    s = add("compare", cmd_compare, "Compare a trace with a reference trace of the same stack.")
    s.add_argument("input")
    s.add_argument("swc")
    s.add_argument("reference")
    s.add_argument("--exclude", help="text file with reference node ids to leave out")

    s = add("groups", cmd_groups, "Compare groups of stacks, averaging within each sample first.")
    s.add_argument("table", help="CSV with columns image, trace, group, sample and optionally name")
    s.add_argument("--output", help="CSV file (default: print)")
    sizes(s)

    s = add("report", cmd_report, "Write one HTML page for a traced stack.")
    s.add_argument("input")
    s.add_argument("swc")
    s.add_argument("--reference", help="another trace to compare with")
    s.add_argument("--name")
    s.add_argument("--output", help="HTML file (default: next to the trace)")
    sizes(s)

    s = add("weights", cmd_weights, "Show or install the network file.")
    s.add_argument("--install", metavar="FILE", help="copy a network file into the user cache")
    return A


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"vesselclear: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
