"""s0_shuf.shuffle_row8 permutes only the live agents' W_ih row-8 block; every other weight is bit-identical."""
import os, sys, numpy as np
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mvp"); sys.path.insert(0, HERE)

def test_shuffle_row8():
    import exp19_run as X19, s0_shuf as SS
    cfg, chunk_one, consts, prm, tmpl, off = X19.world()
    st = X19.load_fork(0, tmpl); W0 = np.asarray(st["W"], np.float32); al = np.asarray(st["alive"], bool)
    W, sl = SS.shuffle_row8(W0, al, off, np.random.default_rng(0))
    g0, H = X19.views(W0, off); g1, _ = X19.views(W, off); live = np.nonzero(al)[0]
    assert sl.stop - sl.start == H
    rows0 = {tuple(r) for r in g0["W_ih"][live, 8]}; rows1 = {tuple(r) for r in g1["W_ih"][live, 8]}
    assert rows0 == rows1 and not np.array_equal(g1["W_ih"][live, 8], g0["W_ih"][live, 8])
    m = np.ones(W.shape[1], bool); m[sl] = False
    assert np.array_equal(W[:, m], W0[:, m]) and np.array_equal(W[~al], W0[~al])
    for n in g0:
        if n != "W_ih": assert np.array_equal(g0[n], g1[n])
    assert np.array_equal(np.delete(g1["W_ih"], 8, axis=1), np.delete(g0["W_ih"], 8, axis=1))
