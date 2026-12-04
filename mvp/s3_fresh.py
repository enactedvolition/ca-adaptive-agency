"""REBUILD_PLAN Step 3: fresh-lineage replication of the Exp 17 / Exp 19 recipes on seeds 100-117 (pre-registered
NIGHTLY_LOG 2026-12-04 01:45 PST). Reads runs_s3/{e17,e19,chk17,chk19}; writes figures/s3_fresh/{report.json, tables.md, s3_fresh.png}.
Descriptive replication only (rung R1): no agency level tested, no absence claim."""
import os, glob, json, pickle
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs_s3"); F = os.path.join(HERE, "..", "figures", "s3_fresh")
FRESH = list(range(100, 118)); OLD17 = dict(rep=0.0152, cor_diff=(-0.006246, -0.03428, 0.02179)); OLD19 = dict(dshare_true=0.496, D=0.995)
def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 2: return [float(x.mean()) if n else float("nan"), float("nan"), float("nan"), n]
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return [float(x.mean()), float(x.mean() - h), float(x.mean() + h), n]
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(a, b) for a, b in zip(x, y))
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype == object: return x.shape == y.shape and all(eq(a, b) for a, b in zip(x.ravel(), y.ravel()))
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind in "fc")
def series(d, pat):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, pat))):
        r = pickle.load(open(p, "rb")); out.update({sd: s for sd, s in zip(r["seeds"], r["series"])})
    return out
def main():
    os.makedirs(F, exist_ok=True); rep = dict(seeds=FRESH, identity={}); md = ["# Step 3: fresh lineages (seeds 100–117), Exp 17 / Exp 19 recipes verbatim", ""]
    # identity (b): Exp 17 sw_pays seeds 0-2 re-run == runs17 forks; (c): Exp 19 TRUE seeds 0-2 re-run == runs19 series
    b = []
    for sd in (0, 1, 2):
        p0, p1 = os.path.join(HERE, "runs17", f"fork16_sw_pays_s{sd}_t3000.npz"), os.path.join(R, "chk17", f"fork16_sw_pays_s{sd}_t3000.npz")
        if not os.path.exists(p1): b.append(None); continue
        z0, z1 = np.load(p0), np.load(p1); b.append(sorted(z0.files) == sorted(z1.files) and all(eq(z0[k], z1[k]) for k in z0.files))
    c = None; p1 = os.path.join(R, "chk19", "run19_true_s012.pkl")
    if os.path.exists(p1): c = eq(pickle.load(open(os.path.join(HERE, "runs19", "run19_true_s012.pkl"), "rb"))["series"], pickle.load(open(p1, "rb"))["series"])
    rep["identity"] = dict(b_exp17_forks=b, c_exp19_series=c, ok=bool(all(x is True for x in b) and c is True))
    # Exp 17
    evo = {v: series(os.path.join(R, "e17"), f"run17_{v}_s*.pkl") for v in ("sw_full", "sw_pays", "sw_pays_blind")}
    late = lambda s, k: float(np.nanmean(np.asarray(s[k])[np.asarray(s["t"]) > 2500]))
    per = {v: {sd: dict(pop=late(s, "pop"), cor=late(s, "rep_E_corr"), E=late(s, "E"), rep=late(s, "rep"), za=float(s["a_zbar1"][-1]),
                        sa=float(np.sum(s["a_S"])), sc=float(np.sum(s["c_S"])), res=max(float(np.max(np.abs(s[f"{q}_resid"]))) for q in "abc"))
               for sd, s in ser.items() if sd in FRESH} for v, ser in evo.items()}
    rep["exp17"] = {v: {k: ci([d[k] for d in pv.values()]) for k in ("pop", "cor", "E", "rep", "za", "sa", "sc")} | dict(max_resid=max([d["res"] for d in pv.values()], default=float("nan")), n=len(pv))
                    for v, pv in per.items()}
    both = sorted(set(per["sw_pays"]) & set(per["sw_pays_blind"]))
    cd = ci([per["sw_pays"][s]["cor"] - per["sw_pays_blind"][s]["cor"] for s in both])
    rep["exp17"]["contrasts"] = {f"sw_pays-sw_pays_blind:{k}": ci([per["sw_pays"][s][k] - per["sw_pays_blind"][s][k] for s in both]) for k in ("pop", "cor", "E", "rep", "za", "sa")}
    bf = sorted(set(per["sw_pays"]) & set(per["sw_full"]))
    rep["exp17"]["contrasts"] |= {f"sw_pays-sw_full:{k}": ci([per["sw_pays"][s][k] - per["sw_full"][s][k] for s in bf]) for k in ("pop", "cor", "E", "rep", "za", "sa")}
    # Exp 19
    s19 = {a: series(os.path.join(R, "e19"), f"run19_{a}_s*.pkl") for a in ("true", "sham")}
    def dsh(s): t = np.asarray(s["t"]); sh = np.asarray(s["share"]); return float(sh[t > t.max() - 200].mean() - sh[0])
    dt = {sd: dsh(s) for sd, s in s19["true"].items() if sd in FRESH}; ds = {sd: dsh(s) for sd, s in s19["sham"].items() if sd in FRESH}
    pr = sorted(set(dt) & set(ds)); r19res = max([float(max(np.abs(s["m_resid"]).max(), np.abs(s["a_resid"]).max())) for a in s19 for s in s19[a].values()], default=float("nan"))
    rep["exp19"] = dict(dshare_true=ci(list(dt.values())), dshare_true_pos=sum(v > 0 for v in dt.values()), n_true=len(dt), dshare_sham=ci(list(ds.values())),
                        D=ci([dt[s] - ds[s] for s in pr]), max_resid=r19res, per_seed_true=dt, per_seed_sham=ds)
    n17 = min(len(per[v]) for v in per); r17 = rep["exp17"]; r19 = rep["exp19"]
    checks = dict(R17_1=bool(0.5 * OLD17["rep"] <= r17["sw_pays"]["rep"][0] <= 2 * OLD17["rep"]), R17_2=bool(cd[1] <= 0 <= cd[2]),
                  R17_3=bool(max(r17[v]["max_resid"] for v in per) < 1e-12), R19_1=bool(r19["dshare_true_pos"] >= 16 and r19["dshare_true"][1] > 0),
                  R19_2=bool(r19["D"][1] > 0))
    complete = n17 == 18 and len(pr) == 18
    rep["checks"] = checks; rep["complete"] = complete; rep["GATE_PASS"] = bool(complete and rep["identity"]["ok"] and all(checks.values()))
    f = lambda c: f"{c[0]:+.4g} [{c[1]:+.4g}, {c[2]:+.4g}] (n={c[3]})"
    md += [f"Identity: Exp 17 forks s0–2 bit-for-bit {b}; Exp 19 TRUE s012 series bit-for-bit {c}.", "",
           "| arm | n | pop | rep–E corr | rep>0 frac | mean E | z̄_a(3000) | ΣS_a | ΣS_c | max resid |", "|---|---|---|---|---|---|---|---|---|---|"]
    for v in per: md.append(f"| {v} | {r17[v]['n']} | " + " | ".join(f(r17[v][k]) for k in ("pop", "cor", "rep", "E", "za", "sa", "sc")) + f" | {r17[v]['max_resid']:.2e} |")
    md += ["", *[f"- {k}: {f(v)}" for k, v in r17["contrasts"].items()], "",
           f"- Exp 19 Δshare TRUE {f(r19['dshare_true'])}, {r19['dshare_true_pos']}/{r19['n_true']} > 0; SHAM {f(r19['dshare_sham'])}; D {f(r19['D'])}; max resid {r19['max_resid']:.2e}", "",
           f"Checks {checks}; complete {complete}; **GATE {'PASS' if rep['GATE_PASS'] else 'FAIL/INCOMPLETE'}**"]
    json.dump(rep, open(os.path.join(F, "report.json"), "w"), indent=1, default=str); open(os.path.join(F, "tables.md"), "w").write("\n".join(md) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for v, ser in evo.items():
            for i, (sd, s) in enumerate(sorted(ser.items())):
                kw = dict(color=dict(sw_full="C0", sw_pays="C3", sw_pays_blind="C2")[v], alpha=.5, label=v if i == 0 else None)
                ax[0].plot(s["t"], s["pop"], **kw); ax[1].plot(s["t"], s["rep"], **kw)
        for a_, col in (("true", "C1"), ("sham", "C7")):
            for i, (sd, s) in enumerate(sorted(s19[a_].items())): ax[2].plot(s["t"], s["share"], color=col, alpha=.5, label=a_ if i == 0 else None)
        for a_, t in zip(ax, ("Exp 17 recipe: population", "Exp 17 recipe: rep-action>0 fraction", "Exp 19 recipe: implanted share")): a_.set_title(t); a_.grid(alpha=.3); a_.legend(fontsize=7); a_.set_xlabel("step")
        fig.suptitle("Step 3 fresh lineages, seeds 100–117 (descriptive replication)"); fig.tight_layout(); fig.savefig(os.path.join(F, "s3_fresh.png"), dpi=110)
    except Exception as e: print("plot failed", e)
    print("\n".join(md[-4:]))
if __name__ == "__main__": main()
