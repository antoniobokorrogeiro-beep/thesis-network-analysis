"""Run pipeline_v2 stages with the approved 24 Nov labels: the 2023 GICS revision in the point-in-time sectors and the
hand-corrected sub-industries (pre-2023 sub-industries for the 2023 movers), exactly as in the fixes scripts.
Outputs go to data/processed/v2/tables_2023 and outputs/v2/figures_2023; the locked tables and figures are not touched.
Usage: python experiments/fixes_2026-11-24/p23.py <module or script> [args...]"""
import sys, runpy, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from pipeline_v2 import config as C, universe as U
import common as CM
_load, _pit = U.load, U.pit_labels
R0, META0 = _load()
META = CM.meta_with_old_subs(META0)
def load(): return R0, META.copy()
def pit(meta, q):
    lab = _pit(META0, q)
    if q < CM.FIRST_2023:
        for nd, (old, _, _) in CM.MOVERS_2023.items():
            if nd in lab.index: lab[nd] = old
    return lab
U.load = load; U.pit_labels = pit
C.TAB = C.V2 / "tables_2023"; C.FIG = ROOT / "outputs/v2/figures_2023"
if not C.TAB.exists(): shutil.copytree(C.V2 / "tables", C.TAB)
if __name__ == "__main__":
    target, args = sys.argv[1], sys.argv[2:]
    sys.argv = [target] + args
    if target.endswith(".py"): runpy.run_path(target, run_name="__main__")
    else: runpy.run_module(target, run_name="__main__")
