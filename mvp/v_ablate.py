"""Rebuild step 2 (pre-registered NIGHTLY_LOG 2026-12-02 01:28 PST, commit 1170409): input-ablation value V (L2 metric), calibration only.
World: Exp 20 TRUE t=1500 forks 0-8, brains SIGHTED and untouched (world background), births off (all), haz 0 or 0.004, T = 300.
An eat controller under test drives every cohort agent; its energy input u is per agent in one of three conditions
(c0 intact, c1 = median of cohort E at the fork, c2 = current E of a fixed random partner, dead partner -> mean live cohort E),
three-way rotation over runs r = 0,1,2 on common random numbers. V_med = S(c0) - S(c1) (primary), V_swap = S(c0) - S(c2).
All systems are constructed POSITIVE/NEGATIVE CONTROLS; nothing here is evidence about evolved or real systems.
Harness: mvp/assay_core.py (ref arm, policy + sense hooks, targets = all N slots).
  python v_ablate.py run --procs 3 [--stage 1|2]   (one pickle per (system, haz, rep, fork) in runs_v/, resumes)
  python v_ablate.py summary [--stage 1|2]         (runs_v/v_summary*.json, figures/v_ablate/)"""
import os, sys, json, pickle, argparse, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs_v")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
T, THETA, B0, NSPEC, E_GEFF = 300, 0.40, 0.5, 37, 0.3
HAZS = [0.0, 0.004]; SEEDS = list(range(9)); ES_TEST = [4, 5, 6, 7, 8]
GAINS = [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 16]
LADDER = [f"P{g}" for g in GAINS] + ["STEP"]; BLIND = ["P0", "CONST0.8", "CONST1.0", "TIMER"]; SHAMS = ["NS_STEP", "NS_P1"]
IGNORE = ["P0", "CONST0.8", "CONST1.0", "TIMER"]; IDCHK = ["STEP", "NS_STEP"]

def spec(kind, g=0.0, b=B0, src=0, w=None):
    v = np.zeros(NSPEC, np.float32); v[:4] = (kind, g, b, src)
    if w is not None: v[4:] = w
    return v

def systems():
    S = {f"P{g}": spec(0, g) for g in GAINS}
    S.update({"STEP": spec(1), "CONST0.8": spec(0, 0.0, 0.8), "CONST1.0": spec(0, 0.0, 1.0), "TIMER": spec(3),
              "NS_STEP": spec(1, src=3), "NS_P1": spec(0, 1.0, src=3)})
    p = os.path.join(HERE, "runs_s0", "es_es_ho.npz")
    if os.path.exists(p): S["ES_HO"] = spec(2, w=np.load(p)["theta"].astype(np.float32))
    return S

def reps(name, stage=1):
    if name in ("CONST0.8", "CONST1.0", "TIMER"): return [0] if stage == 1 else []
    if name in LADDER: return list(range(5)) if stage == 1 else list(range(5, 10))
    return list(range(10)) if stage == 1 else list(range(10, 20))    # ES_HO, shams

_C = {}
def ctx():
    if _C: return _C
    import jax, jax.numpy as jnp, exp19_run as X19, assay_core as A
    cfg, chunk_one, consts, prm, tmpl, off = X19.world(); prm = dict(prm); prm["blind"] = jnp.float32(0.0)
    step = consts["step"]; N = cfg.N; G = cfg.G; cs = cfg.L / G
    def ctrl(sp, u, rh, c):      # Exp 27 controller formulas (verbatim) + kind 3 = blind timer
        kind, g, b = sp[:, 0], sp[:, 1], sp[:, 2]; w = sp[:, 4:]
        p = jnp.clip(b + g * (THETA - u), 0.0, 1.0); st = (u < THETA).astype(jnp.float32)
        x = jnp.stack([jnp.log1p(jnp.maximum(u, 0.0)) - 0.7, rh], 1)
        h = jnp.tanh(jnp.einsum("ni,nih->nh", x, w[:, :16].reshape(-1, 2, 8)) + w[:, 16:24])
        m = jax.nn.sigmoid((h * w[:, 24:32]).sum(1) + w[:, 32])
        tm = (((c["t"] + c["uid"]) % 10) < 5).astype(jnp.float32)
        return jnp.where(kind == 0, p, jnp.where(kind == 1, st, jnp.where(kind == 2, m, tm)))
    def rhere(c):
        cell = jnp.clip((c["pos"] / cs).astype(jnp.int32), 0, G - 1); return c["Rf"][cell[:, 0], cell[:, 1]]
    def unpack(pp):
        sp = jnp.broadcast_to(pp[:NSPEC], (N, NSPEC)); cond = pp[NSPEC:NSPEC + N]
        psw = pp[NSPEC + N:NSPEC + 2 * N].astype(jnp.int32); psh = pp[NSPEC + 2 * N:NSPEC + 3 * N].astype(jnp.int32)
        return sp, cond, psw, psh, pp[NSPEC + 3 * N], pp[NSPEC + 3 * N + 1]
    def sense(c, k1, live, pp):
        sp, cond, psw, psh, mval, fo = unpack(pp); E = c["E"]
        meanE = jnp.where(live, E, 0.0).sum() / jnp.maximum(live.sum(), 1)
        pe = lambda p: jnp.where(live[p], E[p], meanE)
        base = jnp.where(sp[:, 3] == 3, pe(psh), jnp.where(sp[:, 3] == 2, jnp.float32(THETA), E))
        m = jnp.where(fo > 0, E, mval)
        u = jnp.where(cond == 1, m, jnp.where(cond == 2, pe(psw), base))
        return jnp.where(live, u, E), jnp.ones(N, bool)
    pol = lambda u, c, pp: ctrl(unpack(pp)[0], u, rhere(c), c)
    tg = np.arange(N)
    runs = {h: A.build(step, prm, N, tg, T, rep_off="all", haz=h, policy=pol, sense=sense, brain_sense=False) for h in HAZS}
    plain = {h: A.build(step, prm, N, tg, T, rep_off="all", haz=h, policy=lambda u, c, pp: ctrl(jnp.broadcast_to(pp, (N, NSPEC)), u, rhere(c), c),
                        brain_sense=False) for h in HAZS}
    _C.update(jax=jax, jnp=jnp, tmpl=tmpl, N=N, G=G, cs=cs, runs=runs, plain=plain, A=A, step=step, prm=prm, ctrl=ctrl, rhere=rhere, sense=sense)
    return _C

def load_base(seed):
    C = ctx(); z = np.load(os.path.join(HERE, "runs20", f"fork20_s{seed}_t1500.npz"))
    return {k: np.asarray(z[k]).astype(sd.dtype) for k, sd in C["tmpl"].items()}

def cycle_perm(N, coh, rng):
    """single random cycle over the cohort (no fixed points); non-cohort slots map to themselves."""
    p = np.arange(N); idx = np.nonzero(coh)[0]; o = idx[rng.permutation(len(idx))]; p[o] = np.roll(o, -1); return p

def make_pp(sp, cond, psw, psh, mval, fo=0.0):
    return np.concatenate([sp, cond.astype(np.float32), psw.astype(np.float32), psh.astype(np.float32), np.float32([mval, fo])]).astype(np.float32)

def geff(sp, base, coh):
    """drop-response gain at the fork (Exp 27 definition) w.r.t. OWN E; 0 for input-ignoring kinds and shams (no own-E route)."""
    import exp27_run as X27
    if sp[0] == 3 or sp[3] != 0: return 0.0
    C = ctx(); sel = np.nonzero(coh & (base["E"] >= E_GEFF))[0]; E0 = base["E"][sel].astype(np.float64)
    cl = np.clip((base["pos"][sel] / C["cs"]).astype(np.int32), 0, C["G"] - 1); rh = np.asarray(base["Rf"])[cl[:, 0], cl[:, 1]]
    return float(np.mean((X27.policy_np(sp, 0.5 * E0, rh) - X27.policy_np(sp, E0, rh)) / (0.5 * E0)))

def path(n, h, r, s): return os.path.join(OUT, f"v_{n}_h{h:g}_r{r}_s{s}.pkl")

def job(args):
    name, h, r, seed = args; p = path(name, h, r, seed)
    if os.path.exists(p): return p, 0.0
    t0 = time.time(); C = ctx(); jax, jnp = C["jax"], C["jnp"]; N = C["N"]; sp = systems()[name]
    base = load_base(seed); bj = {k: jnp.asarray(v) for k, v in base.items()}; coh = base["alive"].astype(bool)
    mval = float(np.median(base["E"][coh]))
    hsh = np.random.default_rng(42000 + 1000 * r + seed).integers(0, 3, N)
    psw = cycle_perm(N, coh, np.random.default_rng(43000 + 1000 * r + seed)); psh = cycle_perm(N, coh, np.random.default_rng(44000 + 1000 * r + seed))
    hk = jax.random.PRNGKey(40000 + 1000 * r + seed); wk = jax.random.PRNGKey(41000 + 1000 * r + seed); run = C["runs"][h]
    go = lambda pp: run(bj, "ref", key=wk, hkey=hk, pp=jnp.asarray(pp))
    live = {150: np.zeros(3), 300: np.zeros(3)}; ncoh = np.zeros(3); curves = np.zeros((3, 3, T)); recs = []; births = 0
    for rot in range(3):
        cond = np.where(coh, (hsh + rot) % 3, 0)
        rec = go(make_pp(sp, cond, psw, psh, mval)); births += int(rec["births"][:, coh].sum())   # cohort slots only: spawns into dead slots (parent -1) are not births
        for c in range(3):
            m = coh & (cond == c); ncoh[c] += m.sum(); curves[rot, c] = rec["alive"][:, m].sum(1)
            for TT in (150, 300): live[TT][c] += rec["alive"][TT - 1, m].sum()
        recs.append({k: rec[k] for k in ("E", "alive")})
    S = {TT: live[TT] / ncoh for TT in live}
    res = dict(name=name, haz=h, rep=r, seed=seed, mval=mval, ncoh=ncoh, live=live, S=S, curves=curves, births=births,
               V_med={TT: float(S[TT][0] - S[TT][1]) for TT in S}, V_swap={TT: float(S[TT][0] - S[TT][2]) for TT in S}, G_eff=geff(sp, base, coh))
    chk = dict(births0=births == 0)
    if name in IGNORE:
        chk["rot_identical"] = all(np.array_equal(recs[0][k], recs[i][k]) for i in (1, 2) for k in ("E", "alive"))
        chk["S_equal"] = bool(all(live[TT][0] * ncoh[1] == live[TT][1] * ncoh[0] and live[TT][0] * ncoh[2] == live[TT][2] * ncoh[0] for TT in live))
    if name in IDCHK and r in (0, 99):   # r 99 = smoke key only (never a pre-registered replicate)
        z = np.zeros(N); ident = np.arange(N); own = systems()["STEP"]
        ref = go(make_pp(own, z, psw, psh, mval))
        same = lambda a: C["A"].identical(a, ref, ("E", "alive", "act", "eat"))
        chk["id_c1_fixown"] = same(go(make_pp(sp, np.where(coh, 1, 0), psw, psh, mval, 1.0)))
        chk["id_c2_identity"] = same(go(make_pp(sp, np.where(coh, 2, 0), ident, psh, mval)))
        chk["id_sham_identity"] = same(go(make_pp(sp, z, psw, ident, mval)))
    res["chk"] = chk; res["valid"] = bool(all(chk.values())); res["secs"] = time.time() - t0
    pickle.dump(res, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); return p, res["secs"]

def jobs(stage=1, names=None):
    S = systems(); names = names or (LADDER + ["ES_HO", "CONST0.8", "CONST1.0", "TIMER"] + SHAMS)
    J = []
    for r in range(20):
        for h in HAZS:
            for n in names:
                if n not in S or r not in reps(n, stage): continue
                for s in (ES_TEST if n == "ES_HO" else SEEDS): J.append((n, h, r, s))
    return J

def gate(W, met, invalid_any):
    """pre-registered per-world gate (NIGHTLY_LOG 2026-12-02 01:28 PST) on metric met at T = 300, from per-system summaries W.
    (ii) uses every blind policy present in W (stage 2 has P0 only: CONST0.8/CONST1.0/TIMER are rep 0, stage 1)."""
    from scipy import stats
    cp = lambda k, n: float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    key = f"{met}_T300"
    k = sum(sum(W[n][key]["det"]) for n in SHAMS); nn = sum(len(W[n][key]["det"]) for n in SHAMS)
    lad = [f"P{x}" for x in GAINS[1:]]
    gmin = None
    for i, nm in enumerate(lad):
        if all(W[m][key]["rate"] >= 0.8 for m in lad[i:] + ["STEP"]) and W[nm][key]["pooled"][1] > 0: gmin = nm; break
    rho = float(stats.spearmanr(GAINS, [W[f"P{x}"][key]["pooled"][0] for x in GAINS])[0])
    blind = [n for n in BLIND if n in W]
    r = dict(i_checks=not invalid_any, ii_blind_zero=bool(blind) and all(W[n]["exact_zero"] for n in blind), ii_blind_systems=blind,
             sham_FP=[k, nn], sham_FPR=k / nn, sham_FPR_cp95_hi=cp(k, nn),
             iii_sham_FPR=k / nn <= 0.05, g_min=gmin, iv_gmin=gmin is not None, ES_HO_rate=W["ES_HO"][key]["rate"] if "ES_HO" in W else None,
             v_ES=bool("ES_HO" in W and W["ES_HO"][key]["rate"] >= 0.8), spearman=rho,
             delta_TOST=(0.5 * W[gmin][key]["pooled"][0]) if gmin else None)
    r["PASS"] = bool(r["i_checks"] and r["ii_blind_zero"] and r["iii_sham_FPR"] and r["iv_gmin"] and r["v_ES"])
    return r

def summary(stage=1):
    from scipy import stats
    S = systems(); L = lambda a: pickle.load(open(path(*a), "rb"))
    out = dict(stage=stage, worlds={})
    det = lambda v: bool(len(v) > 1 and (np.mean(v) - stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))) > 0)
    def ci(v):
        v = np.asarray(v); m = v.mean(); hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return [float(m), float(m - hw), float(m + hw)]
    cp = lambda k, n: float(stats.beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    allj = jobs(stage); missing = [j for j in allj if not os.path.exists(path(*j))]
    out["jobs"] = len(allj); out["missing"] = len(missing)
    if missing: print(json.dumps(dict(jobs=len(allj), missing=len(missing)))); return out
    R = {j: L(j) for j in allj}
    out["invalid"] = [list(map(str, j)) for j in allj if not R[j]["valid"]]
    for h in HAZS:
        W = {}
        for n in S:
            rs = reps(n, stage)
            if not rs: continue
            seeds = ES_TEST if n == "ES_HO" else SEEDS
            d = {}
            for met in ("V_med", "V_swap"):
                for TT in (300, 150):
                    per = np.array([[R[(n, h, r, s)][met][TT] for s in seeds] for r in rs])     # (reps, forks)
                    d[f"{met}_T{TT}"] = dict(det=[det(x) for x in per], rate=float(np.mean([det(x) for x in per])),
                                             pooled=ci(per.mean(0)) if len(seeds) > 1 else None, per_fork=per.mean(0).tolist())
            d["G_eff"] = float(np.mean([R[(n, h, rs[0], s)]["G_eff"] for s in seeds]))
            d["exact_zero"] = bool(all(R[(n, h, r, s)]["chk"].get("S_equal", False) for r in rs for s in seeds)) if n in IGNORE else None
            d["S_c0_T300"] = float(np.mean([R[(n, h, r, s)]["S"][300][0] for r in rs for s in seeds]))
            d["S_c1_T300"] = float(np.mean([R[(n, h, r, s)]["S"][300][1] for r in rs for s in seeds]))
            d["S_c2_T300"] = float(np.mean([R[(n, h, r, s)]["S"][300][2] for r in rs for s in seeds]))
            W[n] = d
        bad = any(f"{h:g}" == j[1] or float(j[1]) == h for j in out["invalid"])
        g = {met: gate(W, met, bad) for met in ("V_med", "V_swap")}
        out["worlds"][f"{h:g}"] = dict(systems=W, gate=g)
    for met in ("V_med", "V_swap"):
        k = sum(out["worlds"][f"{h:g}"]["gate"][met]["sham_FP"][0] for h in HAZS); nn = sum(out["worlds"][f"{h:g}"]["gate"][met]["sham_FP"][1] for h in HAZS)
        out[f"{met}_sham_FPR_pooled"] = [k, nn, k / nn, cp(k, nn)]
    fd = os.path.join(HERE, "..", "figures", "v_ablate"); os.makedirs(fd, exist_ok=True); sfx = "" if stage == 1 else f"_stage{stage}"
    for p in (os.path.join(OUT, f"v_summary{sfx}.json"), os.path.join(fd, f"v_summary{sfx}.json")): json.dump(out, open(p, "w"), indent=1)
    plot(out, os.path.join(fd, f"v_ablate{sfx}.png"))
    for h in out["worlds"]: print(h, json.dumps(out["worlds"][h]["gate"], indent=1))
    return out

def plot(out, fn):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for j, h in enumerate(out["worlds"]):
        W = out["worlds"][h]["systems"]; lad = [f"P{x}" for x in GAINS] + ["STEP"]; xs = np.arange(len(lad))
        for met, col in (("V_med", "C0"), ("V_swap", "C3")):
            pc = np.array([W[n][f"{met}_T300"]["pooled"] for n in lad])
            ax[0, j].errorbar(xs + (0.1 if met == "V_swap" else -0.1), pc[:, 0], yerr=[pc[:, 0] - pc[:, 1], pc[:, 2] - pc[:, 0]], fmt="o", color=col, label=met)
            ax[1, j].plot(xs, [W[n][f"{met}_T300"]["rate"] for n in lad], "o-", color=col, label=met)
            for n, mk in (("ES_HO", "*"), ("NS_STEP", "x"), ("NS_P1", "+")):
                if n in W:
                    ax[0, j].errorbar(len(lad) + ["ES_HO", "NS_STEP", "NS_P1"].index(n), W[n][f"{met}_T300"]["pooled"][0], fmt=mk, color=col, ms=10)
                    ax[1, j].plot(len(lad) + ["ES_HO", "NS_STEP", "NS_P1"].index(n), W[n][f"{met}_T300"]["rate"], mk, color=col, ms=10)
        for a in ax[:, j]:
            a.set_xticks(list(xs) + [len(lad), len(lad) + 1, len(lad) + 2]); a.set_xticklabels(lad + ["ES_HO", "NS_STEP", "NS_P1"], rotation=60, fontsize=7)
            a.axhline(0, color="k", lw=0.5)
        ax[1, j].axhline(0.8, ls="--", color="gray"); ax[1, j].axhline(0.05, ls=":", color="gray")
        ax[0, j].set_title(f"haz = {h}: V at T=300 (pooled, 95% CI over forks)"); ax[1, j].set_title(f"haz = {h}: detection rate per replicate")
        ax[0, j].legend(fontsize=8)
    fig.suptitle("Step 2 calibration: input-ablation value (constructed controls only)"); fig.tight_layout(); fig.savefig(fn, dpi=110)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=3); ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--systems", default=""); a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.cmd == "summary": summary(a.stage); sys.exit()
    J = [j for j in jobs(a.stage, a.systems.split(",") if a.systems else None) if not os.path.exists(path(*j))]
    print(time.strftime("%H:%M:%S"), "todo", len(J), flush=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for p, sec in pool.imap_unordered(job, J):
            print(time.strftime("%H:%M:%S"), os.path.basename(p), f"{sec:.0f}s", flush=True)
