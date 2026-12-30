"""Train one fold. usage: scripts/training/train_fold.py OUT.pt STEPS HELD_OUT[,HELD_OUT...]|none"""
import sys; sys.path.insert(0, "src")
from vesselclear.study.data import *; from vesselclear.study.train import train
out, steps, held = sys.argv[1:4]; L = ROOT / "outputs/training/labels"; use = [n for n in STACKS if n not in held.split(",")]; print("train on", use, flush=True); train([L / f"{n}.npz" for n in use], out, int(steps))
