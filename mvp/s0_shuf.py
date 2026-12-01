"""Rebuild step 1, item "row-8-shuffled evolved-weight null" (pre-registered NIGHTLY_LOG 2026-12-01 01:42 PST, commit 230e993).
Evolved populations are used ONLY with W_ih row 8 permuted across live agents (Exp 15 construction); their unshuffled S0 is NOT computed.
Protocol = phase B (s0_null): sighted, births off, haz 0.004, warm-up 5, K = 128, S0 = mean deat(k=3, d=0.5).
  python s0_shuf.py run --procs 4     (one pickle per (pop, fork, draw) in runs_s0/shuf/, resumes)
  python s0_shuf.py summary           (runs_s0/shuf/s0_shuf_summary.json, figures/s0_shuf/)"""
import os, sys, json, pickle, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs_s0", "shuf")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import s0_null as N0
POPS = {"P17": "runs17/fork16_sw_pays_s{s}_t3000.npz", "P20": "runs20/fork20_s{s}_t1500.npz", "P19S": "runs22/sham_forks/fork20_s{s}_t1500.npz"}
CAL, HOLD = list(range(40)), list(range(40, 80)); Q = 97.5

def shuffle_row8(W, alive, off, rng):
    """permute the W_ih row-8 vector across live agents; everything else untouched."""
    W = np.array(W, np.float32, copy=True); o, (I, H) = off["W_ih"][0], off["W_ih"][1]
    sl = slice(o + 8 * H, o + 9 * H); live = np.nonzero(alive)[0]
    W[live, sl] = W[rng.permutation(live), sl]
    return W, sl

def world(pop, seed, draw):
    C = N0.ctx(); jax, jnp = C["jax"], C["jnp"]
    z = np.load(os.path.join(HERE, POPS[pop].format(s=seed)))
    s = {k: jnp.asarray(np.asarray(z[k]).astype(sd.dtype)) if k in z.files else jnp.zeros(sd.shape, sd.dtype) for k, sd in C["tmpl"].items()}
    import s0_implant as SI
    W0 = np.asarray(s["W"]); al = np.asarray(s["alive"])
    W, sl = shuffle_row8(W0, al, SI.off(), np.random.default_rng(36000 + 100 * seed + draw))
    live = np.nonzero(al)[0]; rest = np.ones(W.shape[1], bool); rest[sl] = False
    chk = dict(perm_ok=bool(np.array_equal(np.sort(W[live, sl].ravel()), np.sort(W0[live, sl].ravel())) and np.array_equal(W[:, rest], W0[:, rest])
                            and np.array_equal(W[~al], W0[~al])), changed=bool(not np.array_equal(W, W0)))
    s["W"] = jnp.asarray(W); s = C["warm"](s, jax.random.PRNGKey(35000 + 100 * seed + draw))
    elig = np.nonzero(np.asarray(s["alive"]) & (np.asarray(s["E"]) >= N0.E_MIN))[0]
    tg = np.sort(np.random.default_rng(32000 + 100 * seed + draw).choice(elig, N0.K, replace=False))
    return s, tg, jax.random.PRNGKey(34000 + 100 * seed + draw), chk

def path(p, seed, draw): return os.path.join(OUT, f"{p}_s{seed}_d{draw}.pkl")

def job(args):
    p, seed, draw = args
    if os.path.exists(path(p, seed, draw)): return p, seed, draw, 0.0
    t0 = time.time(); C = N0.ctx(); s, tg, hk, chk = world(p, seed, draw); E0 = np.asarray(s["E"])[tg].astype(np.float64)
    run = lambda arm, f=None: C["brain"](s, arm, hkey=hk, fix=f, tg=tg)
    ref = run("ref"); i1 = run("sscale", 1.0); chk["sscale1_eq_ref"] = bool(all(np.array_equal(ref[q], i1[q]) for q in ("E", "alive", "act")))
    res = dict(pop=p, seed=seed, draw=draw, tg=tg, E0=E0, births=int(ref["births"].sum()), chk=chk)
    for d in N0.DS:
        iv = run("sscale", 1.0 - d); both = ref["alive"] & iv["alive"]
        de = (iv["act"][..., 2] + 1) / 2 - (ref["act"][..., 2] + 1) / 2; dr = iv["act"][..., 3] - ref["act"][..., 3]
        res[f"d{d}"] = dict(dEat={k: float(de[k][both[k]].mean()) for k in N0.KS}, dRep={k: float(dr[k][both[k]].mean()) for k in N0.KS}, n_both=both.sum(1).tolist())
    q = path(p, seed, draw); pickle.dump(res, open(q + ".tmp", "wb")); os.replace(q + ".tmp", q)
    return p, seed, draw, time.time() - t0

def summary():
    import s0_implant as SI
    L = lambda p, s, d: pickle.load(open(path(p, s, d), "rb")); E = lambda r: r["d0.5"]["dEat"][3]; R = lambda r: -r["d0.5"]["dRep"][3]
    LB = lambda n, s, d: pickle.load(open(N0.path(n, s, d), "rb")); LI = lambda n, s, d: pickle.load(open(SI.path(n, s, d), "rb"))
    out = dict(quantile=Q, tau_random_brain=SI.TAU, pops={})
    for p in POPS:
        cal = [L(p, s, d) for s in N0.SEEDS for d in CAL]; hold = [L(p, s, d) for s in N0.SEEDS for d in HOLD]
        ec = np.array([E(r) for r in cal]); eh = np.array([E(r) for r in hold]); tau = float(np.percentile(ec, Q)); nfp = int((eh > tau).sum())
        rc = np.array([R(r) for r in cal]); rh = np.array([R(r) for r in hold]); taur = float(np.percentile(rc, Q))
        allr = cal + hold; ok = all(r["chk"]["perm_ok"] and r["chk"]["sscale1_eq_ref"] for r in allr); births = sum(r["births"] for r in allr)
        hn = {(s, j): E(L(p, s, 40 + j)) for s in N0.SEEDS for j in range(20)}
        def det(name, loader, seeds):
            v = np.array([E(loader(name, s, 20 + j)) + hn[(s, j)] for s in seeds for j in range(20)]); return float(np.mean(v > tau))
        ctl = {f"P{g}": det(f"P{g}", LB, N0.SEEDS) for g in N0.GAINS}; ctl["STEP"] = det("STEP", LB, N0.SEEDS); ctl["ES_HO"] = det("ES_HO", LB, N0.ES_TEST)
        imp = {f"IMP_EAT{w}": det(f"IMP_EAT{w}", LI, N0.SEEDS) for w in SI.WS}
        lad = [f"P{g}" for g in N0.GAINS]
        mde = next((lad[i] for i in range(len(lad)) if all(ctl[m] >= 0.8 for m in lad[i:])), None)
        y = dict(tau_shuf=tau, null_cal=dict(mean=float(ec.mean()), sd=float(ec.std(ddof=1)), n=len(ec)), null_hold=dict(mean=float(eh.mean()), sd=float(eh.std(ddof=1))),
                 FPR=nfp / len(eh), FPR_n=[nfp, len(eh)], FPR_cp95_hi=SI.cp(nfp, len(eh)), tau_rep_shuf=taur, FPR_rep=float(np.mean(rh > taur)),
                 R0_cal=dict(mean=float(rc.mean()), sd=float(rc.std(ddof=1))), checks=ok, births=births, det_add=ctl, det_add_implant=imp, MDE_add=mde,
                 per_fork_mean={s: float(np.mean([E(L(p, s, d)) for d in CAL + HOLD])) for s in N0.SEEDS})
        y["gate"] = dict(a_checks=bool(ok and births == 0), b_FPR=y["FPR"] <= 0.05, c_P025=ctl["P0.25"] >= 0.8, c_STEP=ctl["STEP"] >= 0.8, c_ES_HO=ctl["ES_HO"] >= 0.8)
        y["gate"]["PASS"] = all(y["gate"].values()); out["pops"][p] = y
    out["PASS"] = all(out["pops"][p]["gate"]["PASS"] for p in POPS)
    fd = os.path.join(HERE, "..", "figures", "s0_shuf"); os.makedirs(fd, exist_ok=True)
    for q in (os.path.join(OUT, "s0_shuf_summary.json"), os.path.join(fd, "s0_shuf_summary.json")): json.dump(out, open(q, "w"), indent=1, default=str)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    rb = [E(LB("NULL", s, d)) for s in N0.SEEDS for d in N0.CAL + N0.HOLD]; ax.hist(rb, 60, alpha=.5, color="gray", density=True, label="random-init brains (phase B)")
    for p, c in zip(POPS, ("C0", "C1", "C2")):
        ax.hist([E(L(p, s, d)) for s in N0.SEEDS for d in CAL + HOLD], 60, alpha=.45, color=c, density=True, histtype="stepfilled", label=f"{p} row-8 shuffled")
        ax.axvline(out["pops"][p]["tau_shuf"], color=c, ls="--")
    ax.axvline(SI.TAU, color="k", ls=":", label="τ random brain"); ax.set_xlabel("S0 = mean Δeat (k=3, d=0.5)"); ax.legend(fontsize=7); ax.set_title("S0 nulls: unselected vs row-8-shuffled evolved brains")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "s0_shuf.png"), dpi=110)
    print(json.dumps({p: {k: v for k, v in y.items() if k not in ("per_fork_mean",)} for p, y in out["pops"].items()}, indent=1)); print("PASS", out["PASS"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "summary": summary(); sys.exit()
    J = [(p, s, d) for d in CAL + HOLD for p in POPS for s in N0.SEEDS]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for p, s, d, sec in pool.imap_unordered(job, J):
            print(time.strftime("%H:%M:%S"), f"{p} fork {s} draw {d} {sec:.0f}s", flush=True)
