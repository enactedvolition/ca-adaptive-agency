"""Rebuild step 0 regression, report level: run analyze27.py's code on runs27h/ (harness pickles + the unchanged Exp 27 pay-check and ES
files, copied) writing to runs27h/report/ (never to figures/exp27/), then compare with the committed figures/exp27/report27.json.
Compared: every system entry present in the regenerated report (pre-registered table; post hoc @ rows are not regenerated), FPR, g_min,
g_min_Bonly, ladder_ok. Exact equality (JSON values)."""
import os, sys, glob, json, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "runs27h"); O = os.path.join(H, "report"); os.makedirs(O, exist_ok=True)
for f in glob.glob(os.path.join(HERE, "runs27", "p27_*.pkl")) + glob.glob(os.path.join(HERE, "runs27", "es_*.npz")):
    shutil.copy(f, H)
src = open(os.path.join(HERE, "analyze27.py")).read()
a = 'O = os.path.join(HERE, "..", "figures", "exp27")'; b = 'R = os.path.join(HERE, "runs27")'
assert src.count(a) == 1 and src.count(b) == 1
src = src.replace(a, f'O = {O!r}').replace(b, f'R = {H!r}')
sys.path.insert(0, HERE); g = {"__name__": "analyze27_h", "__file__": os.path.join(HERE, "analyze27.py")}
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "analyze27_h", "exec"), g)
new = json.load(open(os.path.join(O, "report27.json"))); old = json.load(open(os.path.join(HERE, "..", "figures", "exp27", "report27.json")))
diff = {k: (old["systems"].get(k) == v) for k, v in new["systems"].items()}
for k in ("FPR", "g_min", "g_min_Bonly", "ladder_ok", "pay", "ES_uses_energy"): diff[k] = (old.get(k) == new.get(k))
missing = [k for k in old["systems"] if k not in new["systems"]]
r = dict(compared=len(diff), equal=sum(diff.values()), unequal=[k for k, v in diff.items() if not v], old_rows_not_regenerated=missing)
json.dump(r, open(os.path.join(H, "report_regression.json"), "w"), indent=1); print(json.dumps(r, indent=1))
