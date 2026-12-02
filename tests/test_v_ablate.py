"""Step 2 no-change checks (pre-registered 2026-12-02, commit 1170409): the V condition hook in assay_core's sense path, bit for bit,
T = 16 steps, Exp 20 fork 0 (world background), both haz."""
import os, sys, numpy as np, pytest
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mvp"); sys.path.insert(0, HERE)
TS = 16

@pytest.mark.parametrize("haz", [0.0, 0.004])
def test_v_hook_identities(haz):
    import jax, jax.numpy as jnp, v_ablate as V
    C = V.ctx(); A = C["A"]; N = C["N"]; S = V.systems()
    run = A.build(C["step"], C["prm"], N, np.arange(N), TS, rep_off="all", haz=haz, sense=C["sense"], brain_sense=False,
                  policy=lambda u, c, q: C["ctrl"](jnp.broadcast_to(q[:V.NSPEC], (N, V.NSPEC)), u, C["rhere"](c), c))
    plain = A.build(C["step"], C["prm"], N, np.arange(N), TS, rep_off="all", haz=haz, brain_sense=False,
                    policy=lambda u, c, q: C["ctrl"](jnp.broadcast_to(q, (N, V.NSPEC)), u, C["rhere"](c), c))
    base = V.load_base(0); bj = {k: jnp.asarray(v) for k, v in base.items()}; coh = base["alive"].astype(bool)
    mval = float(np.median(base["E"][coh])); z = np.zeros(N); ident = np.arange(N)
    psw = V.cycle_perm(N, coh, np.random.default_rng(1)); psh = V.cycle_perm(N, coh, np.random.default_rng(2))
    assert not np.any(psw[coh] == np.nonzero(coh)[0]) and sorted(psw[coh]) == sorted(np.nonzero(coh)[0])
    hk, wk = jax.random.PRNGKey(7), jax.random.PRNGKey(8)
    go = lambda sp, cond, a, b, fo=0.0: run(bj, "ref", key=wk, hkey=hk, pp=jnp.asarray(V.make_pp(sp, cond, a, b, mval, fo)))
    keys = ("E", "alive", "act", "eat")
    for own_name, sham_name in (("STEP", "NS_STEP"), ("P1", "NS_P1")):
        own, sham = S[own_name], S[sham_name]
        ref = plain(bj, "ref", key=wk, hkey=hk, pp=jnp.asarray(own))
        assert A.identical(go(own, z, psw, psh), ref, keys)                                  # (1) all-c0 == plain own-E controller
        assert A.identical(go(own, np.where(coh, 1, 0), psw, psh, 1.0), ref, keys)           # (2) c1 path fed own E
        assert A.identical(go(own, np.where(coh, 2, 0), ident, psh), ref, keys)              # (3) c2 path, identity partner
        assert A.identical(go(sham, z, psw, ident), ref, keys)                               # (4) sham path, identity partner
        assert not A.identical(go(own, np.where(coh, 1, 0), psw, psh), ref, ("eat",))        # (5) median ablation is live
        assert not A.identical(go(sham, z, psw, psh), ref, ("eat",))                         # sham partner input is live
    # input-ignoring systems: conditions change nothing
    for n in V.IGNORE:
        r0 = go(S[n], z, psw, psh); r1 = go(S[n], np.where(coh, np.arange(N) % 3, 0), psw, psh)
        assert A.identical(r0, r1, keys)
    assert int(go(S["STEP"], z, psw, psh)["births"][:, coh].sum()) == 0   # spawns into dead slots are not births
