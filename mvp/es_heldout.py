"""Rebuild step 1 phase B (pre-registered NIGHTLY_LOG 2026-11-29, commit 8d2ddda): Exp 27 ES recipe retrained on forks 0-3 ONLY
(held-out ES, "ES_HO"); evaluation uses forks 4-8 only. es_train below is exp27_run.es_train verbatim except the training forks
(gen % 4 indexing into TRAIN instead of gen % 9) and the output name. Checkpoint per generation in runs_s0/.
  python es_heldout.py"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); OUT = os.path.join(HERE, "runs_s0")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
from exp27_run import ctx, load_base, w_init, NW, NSPEC, HAZ
TRAIN = [0, 1, 2, 3]

def es_train(name="es_ho", gens=100, pairs=8, sigma=0.1, lr=0.03):
    C = ctx(); jnp = C["jnp"]; jax = C["jax"]; N = C["N"]; blind = False; ck = os.path.join(OUT, f"es_{name}_ck.npz")
    if os.path.exists(ck):
        z = np.load(ck); theta, m, v, g0, hist = z["theta"], z["m"], z["v"], int(z["gen"]) + 1, list(z["hist"])
    else:
        theta, m, v, g0, hist = w_init(), np.zeros(NW), np.zeros(NW), 0, []
    nc = 2 * pairs; b1, b2 = 0.9, 0.999
    for gen in range(g0, gens):
        t0 = time.time(); rng = np.random.default_rng(91000 + gen); eps = rng.normal(0, 1, (pairs, NW)); eps = np.concatenate([eps, -eps])
        cand = theta[None] + sigma * eps; fit = np.zeros(nc)
        for j, seed in enumerate((TRAIN[gen % 4], TRAIN[(gen + 2) % 4])):
            base = load_base(seed); coh = np.nonzero(base["alive"])[0]
            grp = np.full(N, nc, np.int32); grp[coh] = rng.permutation(np.arange(len(coh)) % nc)
            sps = np.zeros((N, NSPEC), np.float32); sps[:, 0] = 2; sps[:, 3] = 2 if blind else 0; sps[:, 4:] = np.concatenate([cand, theta[None]])[grp]
            rec = C["group"]({k: jnp.asarray(x) for k, x in base.items()}, jax.random.PRNGKey(90000 + 10 * gen + j), jnp.float32(HAZ), jnp.asarray(sps), jnp.asarray(grp), nc + 1)
            al = np.asarray(rec["alive"]); n0 = np.bincount(grp[coh], minlength=nc + 1)
            fit += al[-1, :nc] / n0[:nc] / 2
        rk = np.empty(nc); rk[np.argsort(fit)] = np.arange(nc); rk = rk / (nc - 1) - 0.5
        grad = (rk[:, None] * eps).sum(0) / (nc * sigma)
        m = b1 * m + (1 - b1) * grad; v = b2 * v + (1 - b2) * grad**2; t = gen + 1
        theta = (theta + lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + 1e-8)).astype(np.float32)
        hist.append([gen, fit.mean(), fit.max(), time.time() - t0])
        np.savez(ck + ".tmp.npz", theta=theta, m=m, v=v, gen=gen, hist=np.array(hist)); os.replace(ck + ".tmp.npz", ck)
        print(time.strftime("%H:%M:%S"), name, gen, f"mean {fit.mean():.3f} max {fit.max():.3f} {time.time()-t0:.0f}s", flush=True)
    np.savez(os.path.join(OUT, f"es_{name}.npz"), theta=theta, hist=np.array(hist))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); es_train()
