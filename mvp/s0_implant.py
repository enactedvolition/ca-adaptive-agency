"""Rebuild step 1, item "Exp 19 implant in RNN form" (pre-registered NIGHTLY_LOG 2026-12-01 01:31 PST, commit adfe4f1).
Hosts = the phase-B null world (s0_null.world: random-init gen-0 brains, sighted, births off, haz 0.004, K = 128). After warm-up and
target choice, every agent's genome gets an implant unit (exp19_run.implant construction, unit k = least-connected hidden unit):
  IMP19      verbatim Exp 19 (rep head replaced; rep > 0 iff sensed E > 0.8), read on rep: R0 = -mean drep(k=3, d=0.5)
  IMP_EAT{w} threshold 0.40, ADDED to the host eat head with weight -w (host eat weights kept), read on S0 = mean deat(k=3, d=0.5)
  NULL       no implant (rerun: eat must equal the stored phase-B NULL pickles; gives the rep-readout null)
  python s0_implant.py run --procs 4      (one pickle per (system, fork, draw) in runs_s0/implant/, resumes)
  python s0_implant.py summary            (runs_s0/implant/s0_implant_summary.json, figures/s0_implant/)"""
import os, sys, json, pickle, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs_s0", "implant")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import s0_null as N0
G_IN, W_OUT19, THR19, THR_EAT = 10.0, 3.0, 0.8, 0.40
WS = [0, 0.1, 0.3, 1, 3]; SYSTEMS = ["NULL", "IMP19"] + [f"IMP_EAT{w}" for w in WS]
TAU = 0.0074   # phase-B tau (figures/s0_null/s0_null_summary.json), unchanged

def implant(W, off, kind, w=0.0):
    """vectorised exp19_run.implant over ALL rows of W (N, P). kind 'rep19' (verbatim) or 'eat' (additive, weight -w, thr 0.40)."""
    import exp19_run as X19
    W = np.array(W, np.float32, copy=True); g, H = X19.views(W, off); n = W.shape[0]; r = np.arange(n)
    k = np.argmin(np.abs(g["W_hh"]).sum(2) + np.abs(g["W_ho"]).sum(2), axis=1)
    thr = THR19 if kind == "rep19" else THR_EAT; sthr = np.float32(np.log1p(thr) - 0.7)
    g["W_ih"][r, :, k] = 0.0; g["W_ih"][r, 8, k] = G_IN; g["W_hh"][r, :, k] = 0.0; g["b_h"][r, k] = -G_IN * sthr
    g["W_hh"][r, k, :] = 0.0; g["W_ho"][r, k, :] = 0.0
    if kind == "rep19":
        g["W_ho"][:, :, 3] = 0.0; g["W_ho"][r, k, 3] = W_OUT19; g["b_o"][:, 3] = 0.0
    else:
        g["W_ho"][r, k, 2] = -w
    for nm, (o, sh) in off.items(): W[:, o:o + int(np.prod(sh))] = g[nm].reshape(n, -1)
    return W, k, sthr

_OFF = {}
def off():
    if not _OFF:
        import exp19_run as X19
        _OFF.update(X19.world()[5])
    return _OFF

def path(n, seed, draw): return os.path.join(OUT, f"{n}_s{seed}_d{draw}.pkl")

def job(args):
    seed, draw, names = args
    todo = [n for n in names if not os.path.exists(path(n, seed, draw))]
    if not todo: return seed, draw, 0.0
    t0 = time.time(); C = N0.ctx(); jnp = C["jnp"]; s0, tg, hk = N0.world(seed, draw); E0 = np.asarray(s0["E"])[tg].astype(np.float64)
    for n in todo:
        s = dict(s0); chk = {}
        if n == "IMP19":
            W, k, sthr = implant(np.asarray(s0["W"]), off(), "rep19"); s["W"] = jnp.asarray(W)
        elif n.startswith("IMP_EAT"):
            W, k, sthr = implant(np.asarray(s0["W"]), off(), "eat", float(n[7:])); s["W"] = jnp.asarray(W)
        run = lambda arm, f=None: C["brain"](s, arm, hkey=hk, fix=f, tg=tg)
        ref = run("ref"); res = dict(name=n, seed=seed, draw=draw, tg=tg, E0=E0, births=int(ref["births"].sum()))
        if n != "NULL" or draw >= 40:   # fix run (2026-12-01 01:38 prereg): identity check on NULL too
            i1 = run("sscale", 1.0); chk["sscale1_eq_ref"] = bool(all(np.array_equal(ref[q], i1[q]) for q in ("E", "alive", "act")))
        if n == "IMP19":
            a = ref["alive"]; pred = np.tanh(np.float32(W_OUT19) * np.tanh(np.float32(G_IN) * (ref["x8"] - sthr)))
            chk["rule_maxerr"] = float(np.abs(ref["act"][..., 3] - pred)[a].max())
        res["chk"] = chk
        for d in N0.DS:
            iv = run("sscale", 1.0 - d); both = ref["alive"] & iv["alive"]
            de = (iv["act"][..., 2] + 1) / 2 - (ref["act"][..., 2] + 1) / 2; dr = iv["act"][..., 3] - ref["act"][..., 3]
            res[f"d{d}"] = dict(dEat={kk: float(de[kk][both[kk]].mean()) for kk in N0.KS}, dRep={kk: float(dr[kk][both[kk]].mean()) for kk in N0.KS},
                                geff0=float(np.mean(de[0][both[0]] / (d * E0[both[0]]))), n_both=both.sum(1).tolist())
        p = path(n, seed, draw); pickle.dump(res, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return seed, draw, time.time() - t0

def cp(k, n):
    from scipy import stats
    return float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0

def summary():
    from scipy import stats
    L = lambda n, s, d: pickle.load(open(path(n, s, d), "rb"))
    S, CAL, HOLD = N0.SEEDS, N0.CAL, N0.HOLD
    # (i) NULL rerun == stored phase-B NULL (eat, all d, all k)
    nmis = 0
    for s in S:
        for d in CAL + HOLD:
            a, b = L("NULL", s, d), pickle.load(open(N0.path("NULL", s, d), "rb"))
            for dd in N0.DS:
                if a[f"d{dd}"]["dEat"] != b[f"d{dd}"]["dEat"]: nmis += 1
    R = lambda r: -r["d0.5"]["dRep"][3]; E = lambda r: r["d0.5"]["dEat"][3]
    rcal = np.array([R(L("NULL", s, d)) for s in S for d in CAL]); rhold = np.array([R(L("NULL", s, d)) for s in S for d in HOLD])
    tau_rep = float(np.percentile(rcal, 95)); nfp = int((rhold > tau_rep).sum())
    out = dict(null_rerun_mismatches=nmis, tau_rep=tau_rep, tau_eat=TAU, null_rep_cal=dict(mean=float(rcal.mean()), sd=float(rcal.std(ddof=1))),
               FPR_rep=nfp / len(rhold), FPR_rep_n=[nfp, len(rhold)], FPR_rep_cp95_hi=cp(nfp, len(rhold)), systems={})
    allchk = True; births = 0
    for nm in SYSTEMS[1:]:
        rs = [L(nm, s, d) for s in S for d in HOLD]
        e = np.array([E(r) for r in rs]); rr = np.array([R(r) for r in rs])
        ok = all(r["chk"]["sscale1_eq_ref"] for r in rs); allchk &= ok; births += sum(r["births"] for r in rs)
        y = dict(n=len(rs), S0_mean=float(e.mean()), S0_sd=float(e.std(ddof=1)), det_eat=float(np.mean(e > TAU)), det_eat_n=int((e > TAU).sum()),
                 R0_mean=float(rr.mean()), det_rep=float(np.mean(rr > tau_rep)), det_rep_n=int((rr > tau_rep).sum()), sscale1_eq_ref_all=ok,
                 S0_d025=float(np.mean([r["d0.25"]["dEat"][3] for r in rs])), S0_k={k: float(np.mean([r["d0.5"]["dEat"][k] for r in rs])) for k in N0.KS},
                 R0_k={k: float(np.mean([-r["d0.5"]["dRep"][k] for r in rs])) for k in N0.KS}, geff0=float(np.mean([r["d0.5"]["geff0"] for r in rs])))
        if nm == "IMP19": y["rule_maxerr"] = float(max(r["chk"]["rule_maxerr"] for r in rs)); allchk &= y["rule_maxerr"] <= 1e-5
        out["systems"][nm] = y
    births += sum(L("NULL", s, d)["births"] for s in S for d in CAL + HOLD)
    sy = out["systems"]; lad = [f"IMP_EAT{w}" for w in WS]
    rho = float(stats.spearmanr(WS, [sy[m]["S0_mean"] for m in lad])[0])
    mde = next((WS[i] for i in range(len(WS)) if all(sy[m]["det_eat"] >= 0.8 for m in lad[i:])), None)
    out["MDE_w"] = mde; out["births"] = births
    out["IMP_EAT0_cp95_hi"] = cp(sy["IMP_EAT0"]["det_eat_n"], sy["IMP_EAT0"]["n"])
    g = dict(a_checks=bool(nmis == 0 and allchk and births == 0), b_FPR_rep=out["FPR_rep"] <= 0.05, c_IMP19=sy["IMP19"]["det_rep"] >= 0.8,
             d_IMP_EAT3=sy["IMP_EAT3"]["det_eat"] >= 0.8, e_monotone=rho >= 0.9, spearman=rho, f_IMP_EAT0=sy["IMP_EAT0"]["det_eat"] <= 0.10)
    g["PASS"] = bool(all(g[k] is True for k in g if k != "spearman")); out["gate"] = g
    fd = os.path.join(HERE, "..", "figures", "s0_implant"); os.makedirs(fd, exist_ok=True)
    for p in (os.path.join(OUT, "s0_implant_summary.json"), os.path.join(fd, "s0_implant_summary.json")): json.dump(out, open(p, "w"), indent=1, default=str)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    nul = np.array([E(L("NULL", s, d)) for s in S for d in HOLD])
    ax[0].hist(nul, 40, alpha=.5, label="NULL (held-out)", color="gray")
    for m, c in zip(lad, plt.cm.viridis(np.linspace(0, .9, len(lad)))):
        ax[0].hist([E(L(m, s, d)) for s in S for d in HOLD], 40, alpha=.5, color=c, label=f"{m} det {sy[m]['det_eat']:.2f}")
    ax[0].axvline(TAU, color="k", ls="--"); ax[0].set_xlabel("S0 = mean Δeat (k=3, d=0.5)"); ax[0].legend(fontsize=7); ax[0].set_title("additive eat implant in random brains")
    ax[1].hist(rhold, 40, alpha=.5, color="gray", label="NULL rep (held-out)")
    ax[1].hist([R(L("IMP19", s, d)) for s in S for d in HOLD], 40, alpha=.6, color="C3", label=f"IMP19 det {sy['IMP19']['det_rep']:.2f}")
    ax[1].axvline(tau_rep, color="k", ls="--"); ax[1].set_xlabel("R0 = −mean Δrep (k=3, d=0.5)"); ax[1].legend(fontsize=7); ax[1].set_title("Exp 19 implant (rep head)")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "s0_implant.png"), dpi=110)
    print(json.dumps({k: v for k, v in out.items() if k != "systems"}, indent=1)); print(json.dumps(sy, indent=1))

FRESH = list(range(40, 80))
def summary2():
    """method fix (pre-registered 2026-12-01 01:38 PST): tau_rep' = 97.5th pct of NULL R0 over draws 0-39; FPR and IMP19 on fresh draws 40-79."""
    L = lambda n, s, d: pickle.load(open(path(n, s, d), "rb")); R = lambda r: -r["d0.5"]["dRep"][3]; S = N0.SEEDS
    cal = np.array([R(L("NULL", s, d)) for s in S for d in N0.CAL + N0.HOLD]); tau = float(np.percentile(cal, 97.5))
    nul = [L("NULL", s, d) for s in S for d in FRESH]; imp = [L("IMP19", s, d) for s in S for d in FRESH]
    rn = np.array([R(r) for r in nul]); ri = np.array([R(r) for r in imp]); nfp = int((rn > tau).sum())
    chk = all(r["chk"]["sscale1_eq_ref"] for r in nul + imp); err = float(max(r["chk"]["rule_maxerr"] for r in imp))
    births = int(sum(r["births"] for r in nul + imp))
    out = dict(tau_rep2=tau, n_cal=len(cal), FPR_rep2=nfp / len(rn), FPR_rep2_n=[nfp, len(rn)], FPR_rep2_cp95_hi=cp(nfp, len(rn)),
               null_fresh=dict(mean=float(rn.mean()), sd=float(rn.std(ddof=1))), IMP19_R0_mean=float(ri.mean()), IMP19_det=float(np.mean(ri > tau)),
               IMP19_det_n=[int((ri > tau).sum()), len(ri)], sscale1_eq_ref_all=chk, rule_maxerr=err, births=births)
    out["gate"] = dict(checks=bool(chk and err <= 1e-5 and births == 0), b2_FPR=out["FPR_rep2"] <= 0.05, c2_IMP19=out["IMP19_det"] >= 0.8)
    out["gate"]["PASS"] = all(out["gate"].values())
    for p in (os.path.join(OUT, "s0_implant_fix_summary.json"), os.path.join(HERE, "..", "figures", "s0_implant", "s0_implant_fix_summary.json")):
        json.dump(out, open(p, "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--systems", default=""); ap.add_argument("--draws", default=""); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "summary": summary(); sys.exit()
    if a.cmd == "summary2": summary2(); sys.exit()
    names = a.systems.split(",") if a.systems else SYSTEMS
    if a.draws:   # fix run: fresh held-out draws, every listed system on every draw
        lo, hi = map(int, a.draws.split("-")); J = [(s, d, names) for s in N0.SEEDS for d in range(lo, hi + 1)]
    else:
        J = [(s, d, [n for n in names if n == "NULL" or d in N0.HOLD]) for s in N0.SEEDS for d in N0.CAL + N0.HOLD]
    J = [j for j in J if j[2]]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for s, d, sec in pool.imap_unordered(job, J):
            print(time.strftime("%H:%M:%S"), f"fork {s} draw {d} {sec:.0f}s", flush=True)
