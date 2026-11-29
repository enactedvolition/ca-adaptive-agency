"""Rebuild step 0 regression (pre-registered NIGHTLY_LOG 2026-11-29 08:55 PST, commit 82d5c3f): Exp 27's pre-registered assay table
re-executed through mvp/assay_core.py. Controller and sense formulas copied verbatim from exp27_run.ctx(); targets, keys, drop and
hazard identical to exp27_run.assay_job. Writes runs27h/a27_*.pkl in the same format and compares each to runs27/ bit for bit.
  python exp27_harness.py run --procs 4      (detached; resumes; logs mismatches to runs27h/mismatch.txt)
  python exp27_harness.py compare            (job-level comparison summary -> runs27h/regression.json)"""
import os, sys, time, pickle, argparse, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs27h"); OLD = os.path.join(HERE, "runs27")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
import exp27_run as X
T, K_T, THETA, NSPEC = X.T, X.K_T, X.THETA, X.NSPEC
ARMS = ("ref", "cl", "open", "frozen", "clamp0"); KEYS = ("E", "alive", "eat", "u")

def jobs():
    S = X.systems(); J = [(n, S[n], r, s, 0.004) for r in X.REPS for n in S for s in X.SEEDS]
    J += [(n, S[n], 0, s, 0.0) for n in ("P0", "P1", "P4", "P16", "STEP") for s in X.SEEDS]
    return J

_C = {}
def ctx():
    if _C: return _C
    import jax, jax.numpy as jnp, exp19_run as X19, assay_core as A
    cfg, chunk_one, consts, prm, tmpl, off = X19.world(); prm = dict(prm); prm["blind"] = jnp.float32(1.0)
    N = cfg.N; G = cfg.G; cs = cfg.L / G
    def ctrl(sp, u, rh):      # verbatim exp27_run.ctx().ctrl
        kind, g, b, src = sp[:, 0], sp[:, 1], sp[:, 2], sp[:, 3]; w = sp[:, 4:]
        p = jnp.clip(b + g * (THETA - u), 0.0, 1.0); st = (u < THETA).astype(jnp.float32)
        x = jnp.stack([jnp.log1p(jnp.maximum(u, 0.0)) - 0.7, rh], 1)
        h = jnp.tanh(jnp.einsum("ni,nih->nh", x, w[:, :16].reshape(-1, 2, 8)) + w[:, 16:24])
        m = jax.nn.sigmoid((h * w[:, 24:32]).sum(1) + w[:, 32])
        return jnp.where(kind == 0, p, jnp.where(kind == 1, st, m))
    def rhere(c):
        cell = jnp.clip((c["pos"] / cs).astype(jnp.int32), 0, G - 1); return c["Rf"][cell[:, 0], cell[:, 1]]
    def sense(c, k1, same, sp1):   # verbatim exp27_run.ctx().inputs (u part)
        sp = jnp.broadcast_to(sp1, (N, NSPEC)); E = c["E"]; lc = same.astype(jnp.float32)
        idx = jax.random.choice(k1, N, (N,), p=lc / jnp.maximum(lc.sum(), 1.0))
        return jnp.where(sp[:, 3] == 0, E, jnp.where(sp[:, 3] == 1, E[idx], jnp.float32(THETA)))
    pol = lambda u, c, sp1: ctrl(jnp.broadcast_to(sp1, (N, NSPEC)), u, rhere(c))
    tg0 = np.arange(K_T)
    runs = {h: A.build(consts["step"], prm, N, tg0, T, rep_off="all", haz=h, policy=pol, brain_sense=False, sense=sense, gate="exp27", key_layout="exp27")
            for h in (0.004, 0.0)}
    _C.update(jax=jax, jnp=jnp, runs=runs); return _C

def job_path(d, name, rep, seed, haz): return os.path.join(d, f"a27_{name}_h{haz:g}_r{rep}_s{seed}.pkl")

def run_job(job):
    name, sp, rep, seed, haz = job; path = job_path(OUT, name, rep, seed, haz)
    if os.path.exists(path): return path, 0.0, None
    t0 = time.time(); C = ctx(); jax = C["jax"]; run = C["runs"][haz]
    base = X.load_base(seed); tg = X.targets(base, seed, rep); kx = jax.random.PRNGKey(27500 + 1000 * rep + seed)
    bj = {k: C["jnp"].asarray(v) for k, v in base.items()}
    a = lambda arm, d, ref=None: run(bj, arm, ref=ref, drop=d, hkey=kx, pp=sp, tg=tg)
    ref = a("ref", 0.0)
    arms = dict(ref=ref, cl=a("cl", 0.5), open=a("open", 0.5, ref), frozen=a("frozen", 0.5, ref), clamp0=a("open", 0.0, ref))
    old = pickle.load(open(job_path(OLD, name, rep, seed, haz), "rb"))
    mm = [(arm, k, int(np.argmax(np.any(arms[arm][k] != old["arms"][arm][k], axis=1)))) for arm in ARMS for k in KEYS
          if not np.array_equal(arms[arm][k], old["arms"][arm][k])]
    keep = {arm: {k: v for k, v in arms[arm].items() if k in ("E", "alive", "eat", "u", "births")} for arm in arms}
    for arm in keep: keep[arm]["births"] = int(keep[arm]["births"].sum())
    res = dict(old, arms=keep, tg=tg, secs=time.time() - t0, harness=True,
               clamp0_exact=bool(np.array_equal(arms["clamp0"]["E"], ref["E"]) and np.array_equal(arms["clamp0"]["alive"], ref["alive"])),
               frozen_eq_cl=bool(np.array_equal(arms["frozen"]["E"], arms["cl"]["E"]) and np.array_equal(arms["frozen"]["alive"], arms["cl"]["alive"])),
               births=int(sum(keep[x]["births"] for x in keep)), mismatch=mm)
    tmp = f"{path}.{os.getpid()}.tmp"; pickle.dump(res, open(tmp, "wb")); os.replace(tmp, path); return path, time.time() - t0, mm

def compare():
    J = jobs(); done = [j for j in J if os.path.exists(job_path(OUT, j[0], j[2], j[3], j[4]))]; bad = []
    for j in done:
        d = pickle.load(open(job_path(OUT, j[0], j[2], j[3], j[4]), "rb"))
        o = pickle.load(open(job_path(OLD, j[0], j[2], j[3], j[4]), "rb"))
        flags = [d["clamp0_exact"] == o["clamp0_exact"], d["frozen_eq_cl"] == o["frozen_eq_cl"], d["births"] == o["births"]]
        if d["mismatch"] or not all(flags): bad.append(dict(job=f"{j[0]}_h{j[4]:g}_r{j[2]}_s{j[3]}", mismatch=d["mismatch"], flags=flags))
    r = dict(jobs=len(J), done=len(done), exact=len(done) - len(bad), bad=bad[:50], n_bad=len(bad))
    json.dump(r, open(os.path.join(OUT, "regression.json"), "w"), indent=1); print(json.dumps({k: v for k, v in r.items() if k != "bad"}), bad[:5])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--only", type=int, default=0); ap.add_argument("--reverse", action="store_true"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "compare": compare(); sys.exit()
    J = jobs()[: a.only] if a.only else jobs()
    if a.reverse: J = J[::-1]   # second runner from the other end (resume skips finished jobs)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for path, sec, mm in pool.imap_unordered(run_job, J):
            print(time.strftime("%H:%M:%S"), os.path.basename(path), f"{sec:.0f}s", "EXACT" if not mm else f"MISMATCH {mm}", flush=True)
            if mm: open(os.path.join(OUT, "mismatch.txt"), "a").write(f"{os.path.basename(path)} {mm}\n")
