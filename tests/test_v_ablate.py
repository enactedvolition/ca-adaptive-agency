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


def test_stage2_reps_fresh_and_disjoint():
    """V_swap confirmation (pre-registered NIGHTLY_LOG 2026-12-03): ladder/STEP reps 5-9, ES_HO and shams reps 10-19, no blind-const jobs."""
    import v_ablate as V
    assert V.reps("P1", 2) == list(range(5, 10)) and V.reps("STEP", 2) == list(range(5, 10))
    assert V.reps("ES_HO", 2) == list(range(10, 20)) and V.reps("NS_STEP", 2) == list(range(10, 20))
    assert V.reps("TIMER", 2) == [] and V.reps("CONST0.8", 2) == []
    j1 = [j for j in V.jobs(1) if j[0] in ("P1", "ES_HO", "NS_P1")]; j2 = [j for j in V.jobs(2) if j[0] in ("P1", "ES_HO", "NS_P1")]
    assert not set(j1) & set(j2)
    assert all(j[3] in V.ES_TEST for j in j2 if j[0] == "ES_HO")


def test_gate_function_synthetic():
    """gate() reproduces the pre-registered rules and tolerates stage-2 W without CONST/TIMER (blind check then uses P0 only)."""
    import v_ablate as V
    def sysd(rate, lo, m=0.1, det=None, zero=None):
        det = det if det is not None else [True] * int(round(rate * 5)) + [False] * (5 - int(round(rate * 5)))
        return {"V_med_T300": dict(det=det, rate=float(np.mean(det)), pooled=[m, lo, m + 0.1]), "exact_zero": zero}
    W = {f"P{g}": sysd(1.0, 0.01, m=0.01 * (i + 1)) for i, g in enumerate(V.GAINS)}
    W["P0"] = sysd(0.0, 0.0, 0.0, zero=True); W["P0.05"] = sysd(0.6, 0.001); W["STEP"] = sysd(1.0, 0.1)
    W["ES_HO"] = sysd(0.8, 0.01, det=[True] * 8 + [False] * 2)
    W["NS_STEP"] = sysd(0, -1, det=[False] * 10); W["NS_P1"] = sysd(0, -1, det=[True] + [False] * 9)
    g = V.gate(W, "V_med", False)
    assert g["g_min"] == "P0.1" and g["ii_blind_systems"] == ["P0"] and g["sham_FP"] == [1, 20] and g["iii_sham_FPR"] and g["PASS"]
    assert abs(g["delta_TOST"] - 0.5 * W["P0.1"]["V_med_T300"]["pooled"][0]) < 1e-12
    W["STEP"] = sysd(0.6, 0.1); assert V.gate(W, "V_med", False)["g_min"] is None and not V.gate(W, "V_med", False)["PASS"]
    W["STEP"] = sysd(1.0, 0.1); W["NS_P1"] = sysd(0, -1, det=[True, True] + [False] * 8); assert not V.gate(W, "V_med", False)["PASS"]
    W["NS_P1"] = sysd(0, -1, det=[False] * 10); assert not V.gate(W, "V_med", True)["PASS"]
    W["P0"]["exact_zero"] = False; assert not V.gate(W, "V_med", False)["PASS"]
