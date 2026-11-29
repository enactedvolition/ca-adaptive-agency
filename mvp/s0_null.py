"""Rebuild step 1 phase B (pre-registered NIGHTLY_LOG 2026-11-29, commit 8d2ddda): S0 against an unselected-brain (random-init) null,
held-out FPR, and MDE from known controllers placed in the same random-brain world. No evolved population is a subject: every agent's
genome is replaced by a fresh sim13 gen-0 genome; the Exp 20 fork supplies only the world (resources, positions, energies).
  python s0_null.py run --procs 4 [--systems NULL,P0,...]   (detached; one pickle per (system, fork, draw) in runs_s0/null/, resumes)
  python s0_null.py summary                                  (runs_s0/null/s0_null_summary.json, figures/s0_null/)"""
import os, sys, json, pickle, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs_s0", "null")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
T, K, E_MIN, THETA, B0, HAZ, WARM = 6, 128, 0.3, 0.40, 0.5, 0.004, 5   # DEVIATION (logged before the run): K 200 -> 128, warm-up 20 -> 5
DS = [0.25, 0.5]; KS = [0, 1, 3, 5]; SEEDS = list(range(9)); CAL = list(range(20)); HOLD = list(range(20, 40))
GAINS = [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 16]; NSPEC = 37; ES_TEST = [4, 5, 6, 7, 8]

def spec(kind, g=0.0, b=B0, src=0, w=None):
    v = np.zeros(NSPEC, np.float32); v[:4] = (kind, g, b, src)
    if w is not None: v[4:] = w
    return v

def controllers():
    S = {f"P{g}": spec(0, g) for g in GAINS}; S["STEP"] = spec(1); S["SHAM_STEP"] = spec(1, src=1)
    p = os.path.join(HERE, "runs_s0", "es_es_ho.npz")
    if os.path.exists(p): S["ES_HO"] = spec(2, w=np.load(p)["theta"].astype(np.float32))
    return S

_C = {}
def ctx():
    if _C: return _C
    import jax, jax.numpy as jnp, exp19_run as X19, assay_core as A, sim13 as S13
    cfg, chunk_one, consts, prm, tmpl, off = X19.world(); prm = dict(prm); prm["blind"] = jnp.float32(0.0)
    step = consts["step"]; N = cfg.N; G = cfg.G; cs = cfg.L / G; init = S13.make(cfg)[0]
    def ctrl(sp, u, rh):      # Exp 27 controller formulas (verbatim)
        kind, g, b, src = sp[:, 0], sp[:, 1], sp[:, 2], sp[:, 3]; w = sp[:, 4:]
        p = jnp.clip(b + g * (THETA - u), 0.0, 1.0); st = (u < THETA).astype(jnp.float32)
        x = jnp.stack([jnp.log1p(jnp.maximum(u, 0.0)) - 0.7, rh], 1)
        h = jnp.tanh(jnp.einsum("ni,nih->nh", x, w[:, :16].reshape(-1, 2, 8)) + w[:, 16:24])
        m = jax.nn.sigmoid((h * w[:, 24:32]).sum(1) + w[:, 32])
        return jnp.where(kind == 0, p, jnp.where(kind == 1, st, m))
    def rhere(c):
        cell = jnp.clip((c["pos"] / cs).astype(jnp.int32), 0, G - 1); return c["Rf"][cell[:, 0], cell[:, 1]]
    def sense(c, k1, same, sp1):
        sp = jnp.broadcast_to(sp1, (N, NSPEC)); E = c["E"]; lc = same.astype(jnp.float32)
        idx = jax.random.choice(k1, N, (N,), p=lc / jnp.maximum(lc.sum(), 1.0))
        return jnp.where(sp[:, 3] == 0, E, jnp.where(sp[:, 3] == 1, E[idx], jnp.float32(THETA))), sp[:, 3] == 0
    pol = lambda u, c, sp1: ctrl(jnp.broadcast_to(sp1, (N, NSPEC)), u, rhere(c))
    tg0 = np.arange(K)
    brain = A.build(step, prm, N, tg0, T, rep_off="all", haz=HAZ, brain_sense=True)
    ctl_run = A.build(step, prm, N, tg0, T, rep_off="all", haz=HAZ, policy=pol, sense=sense, brain_sense=False, key_layout="exp27")
    def warm(s, k):
        def body(c, kk):
            ctl = dict(aclamp=jnp.zeros(N, bool), aover=jnp.zeros((N, 8)), e_off=jnp.zeros(N), rep_use=jnp.ones(N, bool),
                       rep_over=jnp.full((N,), -1.0), haz=jnp.float32(HAZ), hu=jax.random.uniform(kk, (N,)))
            return step(c, prm, ctl), None
        return jax.lax.scan(body, s, jax.random.split(k, WARM))[0]
    _C.update(jax=jax, jnp=jnp, tmpl=tmpl, prm=prm, init=init, brain=brain, ctl=ctl_run, warm=jax.jit(warm)); return _C

def world(seed, draw):
    C = ctx(); jax, jnp = C["jax"], C["jnp"]
    z = np.load(os.path.join(HERE, "runs20", f"fork20_s{seed}_t1500.npz"))
    s = {k: jnp.asarray(np.asarray(z[k]).astype(sd.dtype)) for k, sd in C["tmpl"].items()}
    s["W"] = C["init"](jax.random.PRNGKey(33000 + 100 * seed + draw), C["prm"])["W"]; s["h"] = jnp.zeros_like(s["h"])
    s = C["warm"](s, jax.random.PRNGKey(35000 + 100 * seed + draw))
    elig = np.nonzero(np.asarray(s["alive"]) & (np.asarray(s["E"]) >= E_MIN))[0]
    tg = np.sort(np.random.default_rng(32000 + 100 * seed + draw).choice(elig, K, replace=False))
    return s, tg, jax.random.PRNGKey(34000 + 100 * seed + draw)

def path(n, seed, draw): return os.path.join(OUT, f"{n}_s{seed}_d{draw}.pkl")

def job(args):
    seed, draw, names = args
    todo = [n for n in names if not os.path.exists(path(n, seed, draw))]
    if not todo: return seed, draw, 0.0
    t0 = time.time(); C = ctx(); s, tg, hk = world(seed, draw); S = controllers(); E0 = np.asarray(s["E"])[tg].astype(np.float64)
    for n in todo:
        if n == "NULL":
            run = lambda arm, f=None: C["brain"](s, arm, hkey=hk, fix=f, tg=tg); eat = lambda r: (r["act"][..., 2] + 1) / 2
        else:
            run = lambda arm, f=None, sp=S[n]: C["ctl"](s, arm, hkey=hk, fix=f, tg=tg, pp=sp); eat = lambda r: r["eat"]
        ref = run("ref"); res = dict(name=n, seed=seed, draw=draw, tg=tg, E0=E0, births=int(ref["births"].sum()))
        for d in DS:
            iv = run("sscale", 1.0 - d); both = ref["alive"] & iv["alive"]; de = eat(iv) - eat(ref)
            res[f"d{d}"] = dict(dEat={k: float(de[k][both[k]].mean()) for k in KS},
                                geff0=float(np.mean(de[0][both[0]] / (d * E0[both[0]]))), n_both=both.sum(1).tolist())
        p = path(n, seed, draw); pickle.dump(res, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return seed, draw, time.time() - t0

def summary():
    from scipy import stats
    L = lambda n, s, d: pickle.load(open(path(n, s, d), "rb"))
    st = lambda r: r["d0.5"]["dEat"][3]
    cal = {s: [st(L("NULL", s, d)) for d in CAL] for s in SEEDS}; hold = {s: [st(L("NULL", s, d)) for d in HOLD] for s in SEEDS}
    allcal = np.concatenate([cal[s] for s in SEEDS]); allhold = np.concatenate([hold[s] for s in SEEDS])
    tau = float(np.percentile(allcal, 95)); nfp = int((allhold > tau).sum()); n = len(allhold)
    cp_hi = float(stats.beta.ppf(0.975, nfp + 1, n - nfp)) if nfp < n else 1.0
    lofo = {}
    for s in SEEDS:
        t_s = float(np.percentile(np.concatenate([cal[x] for x in SEEDS if x != s]), 95)); lofo[s] = float(np.mean(np.array(hold[s]) > t_s))
    out = dict(tau=tau, null_cal=dict(mean=float(allcal.mean()), sd=float(allcal.std(ddof=1)), n=len(allcal)),
               null_hold=dict(mean=float(allhold.mean()), sd=float(allhold.std(ddof=1)), n=n), FPR=nfp / n, FPR_n=[nfp, n], FPR_cp95_hi=cp_hi,
               FPR_leave_one_fork_out=lofo, per_fork_null_mean={s: float(np.mean(cal[s] + hold[s])) for s in SEEDS}, systems={})
    S = controllers()
    for nm in S:
        seeds = ES_TEST if nm == "ES_HO" else SEEDS
        if not all(os.path.exists(path(nm, s, d)) for s in seeds for d in HOLD): continue
        pure = np.array([st(L(nm, s, d)) for s in seeds for d in HOLD]); nul = np.array([st(L("NULL", s, d)) for s in seeds for d in HOLD])
        add = pure + nul
        out["systems"][nm] = dict(S0_pure_mean=float(pure.mean()), det_pure=float(np.mean(pure > tau)), det_add=float(np.mean(add > tau)),
                                  geff0=float(np.mean([L(nm, s, d)["d0.5"]["geff0"] for s in seeds for d in HOLD])), n=len(pure),
                                  exact_zero=bool(np.all(pure == 0)), births=int(sum(L(nm, s, d)["births"] for s in seeds for d in HOLD)))
    sy = out["systems"]; lad = [f"P{g}" for g in GAINS]
    def mde(key):
        for i, nm in enumerate(lad):
            if all(sy.get(m, {}).get(key, 0) >= 0.8 for m in lad[i:]): return nm
        return None
    out["MDE_additive"] = mde("det_add"); out["MDE_pure"] = mde("det_pure")
    rho = float(stats.spearmanr(GAINS, [sy[m]["S0_pure_mean"] for m in lad])[0]) if all(m in sy for m in lad) else float("nan")
    out["gate"] = dict(a_FPR=out["FPR"] <= 0.05, b_STEP=sy.get("STEP", {}).get("det_add", 0) >= 0.8, c_P025=sy.get("P0.25", {}).get("det_add", 0) >= 0.8,
                       d_monotone=rho >= 0.9, spearman=rho, e_sham_zero=sy.get("SHAM_STEP", {}).get("exact_zero", False),
                       f_ES_HO=(sy["ES_HO"]["det_add"] >= 0.8) if "ES_HO" in sy else "pending")
    g = out["gate"]; out["gate"]["PASS"] = bool(all(g[k] is True for k in ("a_FPR", "b_STEP", "c_P025", "d_monotone", "e_sham_zero", "f_ES_HO")))
    os.makedirs(os.path.join(HERE, "..", "figures", "s0_null"), exist_ok=True)
    for p in (os.path.join(OUT, "s0_null_summary.json"), os.path.join(HERE, "..", "figures", "s0_null", "s0_null_summary.json")):
        json.dump(out, open(p, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "systems"}, indent=1)); print(json.dumps(sy, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--systems", default=""); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "summary": summary(); sys.exit()
    names = a.systems.split(",") if a.systems else ["NULL"] + list(controllers())
    J = []
    for s in SEEDS:
        for d in CAL + HOLD:
            nm = [n for n in names if (n == "NULL") or (d in HOLD and (n != "ES_HO" or s in ES_TEST))]
            if nm: J.append((s, d, nm))
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for s, d, sec in pool.imap_unordered(job, J):
            print(time.strftime("%H:%M:%S"), f"fork {s} draw {d} {sec:.0f}s", flush=True)
