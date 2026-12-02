"""Sensitivity of the v9 core (judge + luna/Haiku effort, no library) to attempts that time out at runtime.

The deployed model.py records an attempt that times out as 8,000 output tokens and caches it for the run. Requests
queue on 16 threads under one 110 s deadline, with Haiku attempts queued last, so the risk is largest for the revealed
items whose attempts are first requested at budget 15 (reveal positions 8-15) or budget 31 (positions 16-31).
The simulation features contain no timeouts. This script replaces the effort of those revealed items by the timeout
value and reports pilot LOBO ALC. Constants are fitted on clean features, as for the deployed program. Answer length
is left unchanged.

Scenarios: clean | haiku31 (Haiku timed out for items first revealed at budget 31) | haiku15_31 (same for budgets
15 and 31) | both15_31 (both attempters timed out for budgets 15 and 31: worst case).
Usage (run from lab/): python ../eval/timeout_check.py [SEED] [SPLITS]
"""
import os as _os, pathlib as _pathlib  # project root: $PAIEC_ROOT, else derived from this file's location
_ROOT = _os.environ.get("PAIEC_ROOT") or str(_pathlib.Path(__file__).resolve().parents[1])
import sys, json
sys.path.insert(0, _ROOT + "/lab"); sys.path.insert(0, _ROOT + "/eval")
import numpy as np, pandas as pd
import sim
from ranking_model import BUDG, boot_delta
from predictors import base_item
from h21 import K
LAB = _ROOT + "/lab"


def claude_total(name):  # as in h23_ens.py
    d = pd.read_parquet(f"{LAB}/features/cl_{name}_med.parquet")
    return {(b, i): -np.log1p(o) for b, i, o in zip(d.benchmark, d.item_id, d.output_tokens) if np.isfinite(o)}


class Ens(K):  # as in h23_ens.py: effort 'total' = mean over attempters of -log(1 + output tokens)
    def set_combo(self, combo):
        ti = self.features.index("total")
        if not hasattr(self, "_F0"): self._F0 = dict(self.F)
        srcs = [{k: v[ti] for k, v in self._F0.items()}] if "luna" in combo else []
        srcs += [claude_total(n) for n in combo if n != "luna"]
        F = {}
        for k, v in self._F0.items():
            vals = [s[k] for s in srcs if k in s]
            v = list(v); v[ti] = float(np.mean(vals)) if vals else v[ti]; F[k] = tuple(v)
        self.F = F
        self.m["total"] = [F[(b, i)][ti] for b, i in zip(self.m.benchmark, self.m.item_id)]
        self.m["totaldev"] = self.m.total - self.m.groupby(["subject", "benchmark"]).total.transform("mean")
        self.cal = {}


TIMEOUT = -np.log1p(8000.0)
SCENARIOS = {"clean": (set(), ()), "haiku31": (set(range(15, 31)), ("haiku",)),
             "haiku15_31": (set(range(7, 31)), ("haiku",)), "both15_31": (set(range(7, 31)), ("luna", "haiku"))}


class T(Ens):
    pos, timed, _cur = set(), (), (None, 0)

    def signals(self, benchmark, items, names):
        out = super().signals(benchmark, items, names)
        ep, k = self._cur
        if names == ["total"] and k and list(items) == list(ep.label_items[:k]):
            ti = self.features.index("total")
            for j, it in enumerate(items):
                if j in self.pos:
                    key = (benchmark, base_item(it))
                    vals = [TIMEOUT if "luna" in self.timed else self._F0[key][ti],
                            TIMEOUT if "haiku" in self.timed else self._haiku.get(key)]
                    vals = [v for v in vals if v is not None]
                    out[j, 0] = float(np.mean(vals))
        return out

    def pred_c(self, H, ep, k, var):
        self._cur = (ep, k)
        return super().pred_c(H, ep, k, var)


seed = int(sys.argv[1]) if len(sys.argv) > 1 else 5
splits = int(sys.argv[2]) if len(sys.argv) > 2 else 20
st = T(); st.mode = "blend50"; eps = st.episodes(splits, seed)
st.set_combo(["luna", "haiku"]); st._haiku = claude_total("haiku")
out, summary = {}, {}
for name, (pos, timed) in SCENARIOS.items():
    st.pos, st.timed = pos, timed
    rows = []
    for ep in eps:
        sc = [float((p * p - 2 * p * ep.ymean + ep.ymean) @ ep.row_weights) for p in (st.pred_c(ep.benchmark, ep, k, "GA") for k in sim.BUDGETS)]
        rows.append(dict(benchmark=ep.benchmark, subject=ep.subject, episode=ep.episode, **dict(zip(BUDG, sc)), alc=float(np.dot(sc, sim.WEIGHTS))))
    pp = pd.DataFrame(rows).groupby(["benchmark", "subject"])[BUDG + ["alc"]].mean().reset_index(); out[name] = pp
    cv = pp.groupby("benchmark")[BUDG + ["alc"]].mean()
    summary[name] = dict(alc=round(float(cv.alc.mean()), 5), curve={b: round(float(v), 4) for b, v in cv[BUDG].mean().items()},
                         delta_vs_clean=boot_delta(pp, out["clean"]) if name != "clean" else None)
    print(name, json.dumps(summary[name]), flush=True)
json.dump(dict(seed=seed, splits=splits, scenarios=summary), open(_ROOT + f"/eval/results/timeout_check_s{seed}.json", "w"), indent=1)
