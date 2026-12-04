# CLOSING: ca-adaptive-agency

**Closed 2026-12-04 by Evelyn Campbell ("Kill the project, wrap it up and write a closer").** Nothing is running. No new compute was started to write this. Every number below comes from a file in this repo; the source path is next to it.

## The bottom line

- **No agency claim about an evolved population was established.**
- **No absence claim about an evolved population was established.**
- What we got: a world, a set of instruments that are now checked against known agents, and a clear record of which earlier claims were wrong.
- What we did not get: an answer to the original question.

## What the project asked

Does agency appear for free in evolved populations of small agents (a JAX agent world, `mvp/sim13.py`: recurrent-net brains, energy, mutation, a changing environment)? "Agency" was split into levels (`docs/EPISTEMOLOGY.md`, §1):

- **L0** the brain's action responds causally to a sensed internal variable.
- **L1** homeostatic (negative) feedback.
- **L2** the feedback pays: it helps survival or fitness beyond the best signal-blind policy.
- **L3** goal-directedness across varied perturbations.
- **L4** the policy shifts when the payoffs change.

## Chronology

1. **Exp 0–27 (2026-11-03 → 11-28).** Many experiments on criticality, agency proxies, dark rooms, niche building, selection, and energy feedback (`README.md`, `NIGHTLY_LOG.md`).
2. **The audit (2026-11-28, `docs/AUDIT.md`).** Nothing rerun. All 34 rows re-graded: 12 STANDS, 8 WEAKENED, 5 WITHDRAWN, 9 UNINFORMATIVE. None of the 12 STANDS is a positive agency claim about an evolved population. None is an absence claim that meets the bar.
3. **The assay was nearly deaf on known agents.** In Exp 27 the drop assay detected a hand-built bang-bang thermostat in 1 of 5 replicates and a trained agent that provably uses energy in 0 of 5 (`docs/EPISTEMOLOGY.md` §0; `docs/AUDIT.md` row 27a). So the nulls from Exp 6, 14, 17B, 22–24 say nothing either way.
4. **The Exp 26 positive was withdrawn.** Its "detection" (B_surv +0.072 [+0.041, +0.103]) came from a one-step lead in the FROZEN arm (`mvp/exp26_cond.py:49`, `mvp/exp25_assay.py:47`). With the correct pre-step input it is +0.019 [−0.013, +0.052] (`docs/AUDIT.md` rows 26a, 27b). The same audit also caught a false bug claim in our own log (row 27c / B1).
5. **The recursive rebuild (2026-11-28 → 12-04, `docs/REBUILD_PLAN.md`).** Fix the instrument first, calibrate the metrics on known controllers, get fresh populations, and only then re-test. It stopped at Step 3.

## Final status of each rebuild step

| step | result | source |
|---|---|---|
| **0 Instrument integrity** | **PASS.** Shared harness with identity tests for every arm. Exp 27 regression through it: 720/720 jobs bit-for-bit, report 26/26 rows equal. | `mvp/assay_core.py`, `tests/test_assay_core.py`, `NIGHTLY_LOG.md` 2026-11-29/30 |
| **1 S0 (L0 signal use)** | **PASS, one world only** (haz 0.004, sighted). Unselected-brain false-positive rate 8/180 = 0.044 (CP upper 0.086). ES_HO (ES retrained on held-out forks) detected 100/100. Exp 19 implant: first gate failed (10/180 = 0.056); after the pre-registered 97.5th-percentile fix, 10/360 = 0.028 and the implant was detected 348/360. The row-8 shuffled-weights null is about 3× wider than the random-brain null (sd 0.0157 vs 0.0052). The four-cell calibration was never run. | `figures/s0_ladder/`, `s0_null/`, `s0_implant/`, `s0_shuf/`; `NIGHTLY_LOG.md` 2026-12-01 |
| **2 V (L2 input-ablation value)** | **Ticked under the box rule.** V_med passes at haz 0.004 (δ_TOST 0.0082 survival, g_min P(0.05), ES_HO 10/10, sham 0/20). V_med **fails at haz 0** (no g_min; the median ablation moves the operating point), and fails again on fresh replicates. The fix, V_swap, passes confirmation at haz 0 on fresh replicates: δ_0 0.0098, g_min P(0.1), ES_HO 10/10, sham false positives **1/20, exactly at the bound** (CP upper 0.249). | `figures/v_ablate/v_summary.json`, `v_summary_stage2.json`; `NIGHTLY_LOG.md` 2026-12-02 to 12-04 |
| **3 Fresh lineages (seeds 100–117)** | **GATE FAIL on R17-2 only.** Identity checks (bit-for-bit), R17-1 (rep rate 0.0130 [0.0101, 0.0159]), R17-3 (Price residual < 1e-16), R19-1 (Δshare +0.4969, 18/18) and R19-2 (D +0.9962 [+0.9951, +0.9973]) all passed. R17-2, the seed-matched sighted − blind reproduction–energy correlation, was **+0.02211 [+0.00404, +0.04019]**, 14/18 seeds positive. The pre-registered rule needed the interval to contain 0. It does not. The old 9-seed value was −0.0062 [−0.034, +0.022]. The intervals overlap, so this may be a small effect that n = 9 could not see. | `figures/s3_fresh/tables.md`, `report.json`; `NIGHTLY_LOG.md` 2026-12-04 05:11 |
| **4–11** | **Never run.** | `docs/REBUILD_PLAN.md` |

Note: the raw run data are under `mvp/runs*/`, which is git-ignored. The repo holds the code, summaries, tables and figures, not the pickles.

## What stands, what is withdrawn, what is uninformative

**STANDS** (all descriptive, selection/competition, engineering, or method results):
- Selection under energy cost produces ordered brains (Exp 1, narrow).
- The Price decomposition as accounting (Exp 3a); exact self-built fraction near 0 at default thresholds (Exp 9); the pre-registered Exp 13 build null at its size.
- Brain-gated reproduction fails its pay-check; aware lineages lose in mixed competition, 9/9 (Exp 16).
- A hand-implanted energy-conditioned reproduction rule goes to fixation against sham (Exp 19). It replicated on 18 fresh seeds (D +0.9962, Step 3 R19-2). This is a result about the recipe, not about evolved agency.
- The world can reward energy feedback under a starvation–predation trade-off (Exp 25a).
- The Exp 27 ladder result: the old drop assay is specific but insensitive.
- The instruments built in the rebuild, at the scopes stated in the table above.

**WITHDRAWN:** the Exp 26a "COND replication" and the Exp 25b "does detect" half; the inference in Exp 26b ("nulls were not a metric artifact"); Exp 23's "correction present"; the Exp 27c log claim that evolved-population FROZEN arms had the lead; and the "active beats passive ⇒ agency" decision rule itself (a hand-implanted rule passed it, Exp 20).

**UNINFORMATIVE:** every null from an assay that was never shown to detect known agents. That is Exp 2a, 3b, 4, 5, 6, 7, 10, 14, 22 and the "no recovery beyond passive" part of Exp 24 (`docs/AUDIT.md`). `AUDIT.md` counts are as of 2026-11-28 and were not re-graded after the rebuild steps.

Also withdrawn: Exp 17's old "slightly negative" reproduction–energy correlation. It used post-step energy and was biased negative (`docs/AUDIT.md` row 17). Step 3's R17-2 reused the recipe's own logged `rep_E_corr` unchanged (`mvp/exp16_run.py`, logged around line 122–125; `mvp/s3_fresh.py:38`), by the pre-registration's "verbatim" rule. So R17-2 is a contrast of two numbers carrying that known timing bias. It compares like with like, but the absolute values mean little, and the failure is about the recipe's replication, not about energy use.

**New and open, not a verdict:** at the end, the sighted-vs-blind reproduction–energy correlation is small but above zero in fresh lineages, and the old 9-family result (about 0) did not replicate. Exp 17-based conclusions are therefore labelled **seed-family-specific**. This is exactly what the pre-registration said a failure would mean.

## Not established

- No agency at any level L0–L4 in any evolved population.
- No absence of agency, of energy use, or of regulation in any evolved population. The old "absence" statements came from tests that could not see known agents. The calibrated instruments (S0, V_med, V_swap) were **never applied to an evolved population**.
- The old haz-0 populations: Evelyn's 2026-12-04 call was not to rewrite the 12-02 verdict, and any re-test needs a short confirmatory pre-registration first (`NIGHTLY_LOG.md` 2026-12-04 05:11 entry).

## What's reusable

- `mvp/assay_core.py`: shared harness with sense-level FROZEN replay, ablate, fix-own and sham arms, plus identity tests (`tests/test_assay_core.py`). This is the part most worth keeping.
- Calibrated instruments: S0 (`mvp/s0_null.py`, `s0_shuf.py`, `s0_implant.py`), V_med and V_swap (`mvp/v_ablate.py`), with δ_TOST values in `figures/v_ablate/`.
- A known-controller ladder: P(g) servo, STEP thermostat, blind policies, timers, neutral shams, ES and held-out ES (`mvp/s0_ladder.py`, `mvp/es_heldout.py`, `mvp/exp27_run.py`).
- Exact Price decomposition with logged residual: `mvp/exp3_price.py` (Exp 3), and the Exp 16 driver reused by `mvp/exp17_evo.py` and `mvp/exp19_run.py`. Max residual in Step 3: < 1e-16 for Exp 17 arms, 8.33e-16 for Exp 19 (`figures/s3_fresh/tables.md`).
- Bit-for-bit identity and regression checks (`mvp/exp27_harness.py`, `mvp/exp27_harness_report.py`, `tests/`).
- `docs/PREREG_TEMPLATE.md` and `docs/EPISTEMOLOGY.md` (the L0–L4 framework and the rules in its §5).

## Lessons about method

1. **Validate the instrument on known agents first.** Exp 3–26 ran assays that had never scored a known controller. Exp 27 did, and found them nearly deaf.
2. **A null from a deaf test is not absence.** It needs a calibrated detection limit, a TOST bound in calibrated units, and a world that rewards the capacity (`docs/EPISTEMOLOGY.md` §0, §4).
3. **Percentile cutoffs set the false-positive rate by construction.** A 95th-percentile threshold gives about 5% false positives, so a coin-flip passes a 5% bar. The Exp 19 implant gate failed this way (10/180 = 0.056). Set the threshold at a stricter quantile than the bar. Even then the bounds are loose: CP upper limits sat near 5% (`NIGHTLY_LOG.md` 2026-12-01).
4. **Median ablation can fail at the operating point.** V_med could not be calibrated at haz 0 because the ablation itself moves the world (STEP and P(16) detected 0/5). A different intervention (V_swap) fixed it.
5. **Small-n replication surprises.** R17-2 flipped from "about 0" at n = 9 to a small positive at n = 18. A 9-seed null is weak, even when pre-registered.
6. **Check every manipulated arm with a null-manipulation identity test, and check bug claims against the code.** The lead bug survived because only the OPEN arm had an identity check. A false bug claim got repeated in summaries until the code was read.
7. **Constructed systems calibrate instruments. They are not headline results.**
8. **Pre-registration policy (Evelyn, 2026-12-04):** exploration runs free and is labelled exploratory. Only "it works" / "it's absent" claims get a short pre-registration on fresh data.

## If someone picks this up

**Next step: Step 4 pre-registration** (`docs/REBUILD_PLAN.md`, "Step 4"). Write it **before** any Step 4 code or data, using `docs/PREREG_TEMPLATE.md`, appended to `NIGHTLY_LOG.md` and committed first. It must say:

- Fresh Step 3 lineages are the confirmatory populations. Primary: V in fresh sw_pays at haz 0, using **V_swap, δ_0 = 0.0098**. L0: signed S0 against the unselected-brain null, with the S0 protocol and τ_shuf unchanged (haz 0.004, sighted, births off, warm-up 5, K = 128, k = 3, d = 0.5), or rerun the nulls for any other cell.
- Every row on the **old 9 lineages** (Exp 17 sw_pays t = 3000, Exp 20 TRUE, Exp 19 SHAM) is labelled **seed-family-specific**. Step 3 requires this label.
- TOST with δ from Step 2 for any "no use" claim; Holm correction across the three named populations.
- Reminder: no calibration exists for S0 at haz 0, and V_swap at haz 0 has a loosely bounded false-positive rate (1/20).

**To reproduce the environment and tests:**

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # or ./setup.sh
.venv/bin/python -m pytest -q tests
```

The Step 3 populations live in `mvp/runs_s3/` (git-ignored, so they exist only on the original box). To regenerate (about 1–1.5 h on 8 cores): `bash mvp/run_s3_chain.sh`, then `python mvp/s3_fresh.py`. Instrument summaries: `python mvp/v_ablate.py summary --stage 2`. Step 3 saved final Exp 19 states for Step 4 under `mvp/runs_s3/e19/forks_true` and `forks_sham`. The Exp 17 t = 3000 forks are in `mvp/runs_s3/e17`.

**The alternative:** stop here. The honest summary of this repo is "a careful record of how not to measure agency, plus instruments that now work on known agents."
