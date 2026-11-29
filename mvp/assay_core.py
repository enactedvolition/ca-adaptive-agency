"""Rebuild step 0 (docs/REBUILD_PLAN.md; pre-registered in NIGHTLY_LOG 2026-11-28): shared perturbation-assay harness for sim13 worlds.

One jitted scan serves every arm. Timing contract (step t = one call of sim13 step):
  * every arm reads the state at the START of step t (pre-step E, alive, uid);
  * the record of step t holds what the agent SENSED and DID inside step t (`x8` = c2["xprev"][:, 8], the brain's channel-8 input
    actually used; `u` = an external eat controller's input actually used; `act` = c2["act"]) and its state AFTER step t (`E`, `alive`);
  * replay arms feed record[t] back at step t. FROZEN replays the recorded SENSED input (x8 via sim13 ctl e_fix, u for a controller);
    it never reconstructs a sensed value from stored energy (the Exp 25/26 post-step-lead bug cannot be expressed through `run_arm`).
Arms: ref (no drop), cl (drop), gc (thrust <- tanh(x . tmap), sim13 tuse hook), open (drop; all 8 actions, and controller eat, replayed from ref while the ref target's recorded action
is non-zero), frozen (drop; sensed input replayed while the ref target was alive at the start of the step), ablate (drop; sensed input
fixed to a given constant), fixown (no drop; e_fix = the agent's own current sensed value: identity test of the hook).
Identity (no-change) checks: clamp0 = open w/o drop, frozen0 = frozen w/o drop, fixown == ref, bit for bit (identical()).
Targets = indices `tg`; `uid0` taken from the start state; a slot reassigned to another uid is no longer a target."""
import numpy as np

REC_KEYS = ("E", "alive", "act", "x8", "u", "eat", "births")

def build(step, prm, N, tg, T, rep_off="none", haz=None, policy=None, brain_sense=True, sense=None, gate="start", key_layout="plain", lay=None):
    """step/prm: sim13 step and params. tg: default target indices (len K fixes the compiled shape; run_arm(tg=) may pass others of len K).
    rep_off: 'none' | 'targets' | 'all' (rep forced -1, same in every arm).
    haz: None or float (sim13 predation hook; uniforms drawn from the hazard key, identical across arms).
    brain_sense: if False, the ablate/sscale arms act on the controller input u only (brains untouched; FROZEN still replays x8).
    policy: None or f(u (N,), c, pp) -> eat (N,) in [0,1] (pp = run_arm(..., pp=) parameter array), an external eat controller for every
      live cohort agent. sense: None (u = own pre-step E) or f(c, k1, sameN, pp) -> u (N,) or (u, own_u (N,) bool) (e.g. Exp 27 src 1 = a random other agent's E;
      ablate/sscale only change u where own_u, i.e. they intervene on the agent's own energy sensor, not on what it reads about others).
    gate: 'start' (FROZEN replays while the ref target was alive at the START of step t; OPEN replays non-zero recorded actions) or
      'exp27' (Exp 27's convention: FROZEN while the ref target is alive AFTER step t; OPEN actions zeroed on the ref death step).
    key_layout: 'plain' (hazard uniforms from split(hkey, T)[t]) or 'exp27' (k = split(hkey, T)[t]; k1, k2 = split(k); k1 -> sense, k2 -> hazard).
    lay: sim13 consts["lay"]; if given, records each target's sensed vector `xs` (16) and thrust pre-activation `z` (2) for GC maps.
    Returns run_arm(s, arm, ref=None, drop=0.5, key=None, hkey=None, fix=None, xrec=None, urec=None, pp=None, tmap=None, tg=None)."""
    import jax, jax.numpy as jnp
    tg = np.asarray(tg); K = len(tg); tg0 = jnp.asarray(tg, jnp.int32)
    if lay is not None:
        import sim13 as S13

    def core(s, tg_j, key, hkey, drop, clamp, frozen, fixc, fixown, sscale, gcu, aov, eov, xrec, urec, xval, fixv, pp, tmap):
        s = dict(s); s["key"] = key; uid0 = s["uid"]; coh = s["alive"]
        s["E"] = s["E"].at[tg_j].add(-drop * s["E"][tg_j])
        def body(c, xs):
            hk, a_t, ea_t, x_t, u_t, v_t, tm_t = xs
            if key_layout == "exp27":
                k1, hk = jax.random.split(hk)
            else:
                k1 = hk
            sameN = c["alive"] & coh & (c["uid"] == uid0); same = sameN[tg_j]
            cl_T = clamp & same & (jnp.abs(a_t).sum(1) > 0)
            fr_T = frozen & same & v_t
            fx_T = (fixown | ((fixc | sscale) & brain_sense)) & same
            xfix = jnp.where(fixown, jnp.log1p(c["E"][tg_j]) - 0.7, jnp.where(sscale, jnp.log1p(fixv * c["E"][tg_j]) - 0.7, fixv))
            efix = jnp.where(fr_T, x_t, xfix)
            ctl = dict(aclamp=jnp.zeros(N, bool).at[tg_j].set(cl_T), aover=jnp.zeros((N, 8)).at[tg_j].set(a_t), e_off=jnp.zeros(N),
                       e_fix_use=jnp.zeros(N, bool).at[tg_j].set(fr_T | fx_T), e_fix=jnp.zeros(N).at[tg_j].set(efix))
            if lay is not None:
                ctl.update(tuse=jnp.zeros(N, bool).at[tg_j].set(gcu & same), tmap=jnp.zeros((N,) + tm_t.shape[1:]).at[tg_j].set(tm_t))
            if rep_off != "none":
                ru = jnp.ones(N, bool) if rep_off == "all" else jnp.zeros(N, bool).at[tg_j].set(same)
                ctl.update(rep_use=ru, rep_over=jnp.full((N,), -1.0))
            u_rec = jnp.zeros(K); eat_rec = jnp.zeros(K)
            if policy is not None:
                r = c["E"] if sense is None else sense(c, k1, sameN, pp)
                u, own_u = r if isinstance(r, tuple) else (r, jnp.ones(N, bool))   # own_u: u is read from the agent's OWN energy sensor
                uf = jnp.where(sscale, fixv * c["E"][tg_j], fixv)
                u = u.at[tg_j].set(jnp.where(fr_T, u_t, jnp.where((fixc | sscale) & same & own_u[tg_j], uf, u[tg_j])))
                ea = policy(u, c, pp); ea = ea.at[tg_j].set(jnp.where(cl_T, ea_t, ea[tg_j]))
                ctl.update(eat_use=sameN, eat_over=ea); u_rec = u[tg_j]; eat_rec = ea[tg_j]
            if haz is not None:
                ctl.update(haz=jnp.float32(haz), hu=jax.random.uniform(hk, (N,)))
            pre_t = c["t"]
            c2 = step(c, prm, ctl)
            own = c2["alive"][tg_j] & (c2["uid"][tg_j] == uid0[tg_j])
            ch = c2["alive"][None, :] & (c2["parent"][None, :] == uid0[tg_j][:, None]) & (c2["birth"][None, :] == pre_t)
            out = dict(E=jnp.where(own, c2["E"][tg_j], 0.0), alive=own, act=c2["act"][tg_j], x8=c2["xprev"][tg_j, 8],
                       u=u_rec, eat=eat_rec, births=ch.sum(1))
            if lay is not None:
                g = S13.unpack(c2["W"][tg_j], lay)
                out.update(xs=c2["xprev"][tg_j], z=(jnp.einsum("nh,nha->na", c2["h"][tg_j], g["W_ho"]) + g["b_o"])[:, :2])
            return c2, out
        _, rec = jax.lax.scan(body, s, (jax.random.split(hkey, T), aov, eov, xrec, urec, xval, tmap))
        return rec
    f = jax.jit(core)
    z8 = jnp.zeros((T, K, 8)); zk = jnp.zeros((T, K)); zb = jnp.zeros((T, K), bool); ztm = jnp.zeros((T, K, 16, 2) if lay is not None else (T, K, 1))

    def run_arm(s, arm, ref=None, drop=0.5, key=None, hkey=None, fix=None, xrec=None, urec=None, pp=None, tmap=None, tg=None):
        """arm in {'ref','cl','open','frozen','ablate','fixown','sscale','gc'}; sscale = sensor-only intervention: sensed E <- fix * own E
        (fix = 1 - d), body untouched (drop forced 0); gc = thrust <- tanh(x . tmap) (tmap (K,16,2) static or (T,K,16,2) per step; needs lay);
        drop = fraction of E removed from targets at step 0 (ignored for ref/fixown/sscale; pass drop=0 for identity checks).
        `xrec`/`urec` override the replayed sensed input (TEST USE ONLY: the deliberate-failure check feeds a reconstructed value)."""
        key = s["key"] if key is None else key; hkey = jax.random.PRNGKey(0) if hkey is None else hkey
        tg_j = tg0 if tg is None else jnp.asarray(np.asarray(tg), jnp.int32)
        d = jnp.float32(0.0 if arm in ("ref", "fixown", "sscale") else drop)
        aov, eov, xr, ur, xv, tm = z8, zk, zk, zk, zb, ztm
        if arm in ("open", "frozen"):
            assert ref is not None, "replay arms need the ref record"
            if gate == "exp27":
                aov = jnp.asarray(np.where(ref["alive"][..., None], ref["act"], 0.0), jnp.float32); xv = jnp.asarray(ref["alive"])
            else:
                aov = jnp.asarray(ref["act"], jnp.float32); xv = jnp.asarray(np.concatenate([np.ones((1, K), bool), ref["alive"][:-1]], 0))
            eov = jnp.asarray(ref["eat"]); xr = jnp.asarray(ref["x8"] if xrec is None else xrec, jnp.float32)
            ur = jnp.asarray(ref["u"] if urec is None else urec, jnp.float32)
        if arm == "gc":
            assert lay is not None and tmap is not None, "gc arm needs build(lay=) and tmap"
            tm = jnp.asarray(np.broadcast_to(tmap, (T,) + tuple(np.shape(tmap)[-3:])), jnp.float32)
        fv = jnp.zeros(K) if fix is None else jnp.broadcast_to(jnp.asarray(fix, jnp.float32), (K,))
        A = lambda n: jnp.bool_(arm == n)
        rec = f(s, tg_j, key, hkey, d, A("open"), A("frozen"), A("ablate"), A("fixown"), A("sscale"), A("gc"),
                aov, eov, xr, ur, xv, fv, jnp.zeros(1) if pp is None else jnp.asarray(pp, jnp.float32), tm)
        return {k: np.asarray(v) for k, v in rec.items()}
    return run_arm

def identical(a, b, keys=("E", "alive", "act")):
    """bit-for-bit equality of two arm records (the no-change check)."""
    return all(np.array_equal(a[k], b[k]) for k in keys)

def post_step_lead_x8(ref):
    """The Exp 25/26 bug, expressed at sense level: the reference's POST-step energy turned into a channel-8 value and fed at the
    same step. Used ONLY by the deliberate-failure test (the identity check must reject it)."""
    return np.log1p(ref["E"]).astype(np.float32) - np.float32(0.7)
