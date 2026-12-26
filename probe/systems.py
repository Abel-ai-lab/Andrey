"""The p-values of WGCM and tree PCM on stored inputs, with and without the rounding, as JSON."""
import json, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from andrey.core import ci_regression as R

def one(job):
    name, test, reg, rounding, X = job
    keep = R._rounded
    if not rounding: R._rounded = lambda v: v
    try:
        rep = int(name.rsplit("_", 1)[1]); cond = tuple(range(2, X.shape[1]))
        t = R.WGCM(X, seed=rep) if test == "WGCM" else R.PCM(X, regression=reg, seed=rep)
        return f"{test}|{reg}|{'new' if rounding else 'old'}|{name}", float(t(0, 1, cond)).hex()
    finally: R._rounded = keep

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__)); Z = np.load(os.path.join(here, "inputs.npz"))
    jobs = [(n, "WGCM", "boosting", r, Z[n]) for n in Z.files if n.startswith("wgcm") for r in (True, False)]
    jobs += [(n, "PCM", g, r, Z[n]) for n in Z.files if n.startswith("pcm") for g in ("forest", "boosting") for r in (True, False)]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[2])) as ex: res = dict(ex.map(one, jobs))
    json.dump({"system": platform.platform(), "machine": platform.machine(), "values": res}, open(sys.argv[1], "w"), indent=0)
    print(len(res), "p-values in", round(time.time() - t0), "s on", platform.platform())
