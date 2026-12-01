"""s0_implant.implant (vectorised) == exp19_run.implant (verbatim per-agent loop) on a real fork; additive eat form keeps host eat weights."""
import os, sys, numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mvp"); sys.path.insert(0, HERE)

def test_implant_matches_exp19():
    import exp19_run as X19, s0_implant as SI
    cfg, chunk_one, consts, prm, tmpl, off = X19.world()
    st = X19.load_fork(0, tmpl); W0 = np.asarray(st["W"], np.float32)
    st2, m = X19.implant(st, 0, off)
    Wv, k, _ = SI.implant(W0, off, "rep19")
    assert np.array_equal(np.asarray(st2["W"])[m], Wv[m])          # implanted rows identical to Exp 19's
    We, ke, _ = SI.implant(W0, off, "eat", 3.0)
    g0, _ = X19.views(W0, off); ge, _ = X19.views(We, off); r = np.arange(len(W0))
    assert np.allclose(ge["W_ho"][r, ke, 2], -3.0)
    mask = np.ones(g0["W_ho"].shape[:2], bool); mask[r, ke] = False
    assert np.array_equal(ge["W_ho"][..., 2][mask], g0["W_ho"][..., 2][mask]) and np.array_equal(ge["b_o"][:, 2], g0["b_o"][:, 2])
    W0e, _, _ = SI.implant(W0, off, "eat", 0.0); g00, _ = X19.views(W0e, off)
    assert np.all(g00["W_ho"][r, ke, :] == 0)
