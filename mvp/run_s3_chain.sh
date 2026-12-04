#!/bin/bash
# REBUILD_PLAN Step 3 (pre-registered NIGHTLY_LOG 2026-12-04 01:55 PST): Exp 17 + Exp 19 recipes on fresh seeds 100-117,
# plus the recipe-reproduction identity checks (Exp 17 sw_pays s0-2, Exp 19 TRUE s0-2). Resumable: rerun to continue.
cd "$(dirname "$0")"; PY=../.venv/bin/python; R=$PWD/runs_s3; mkdir -p $R/e17 $R/e19 $R/chk17 $R/chk19
B="100,101,102 103,104,105 106,107,108 109,110,111 112,113,114 115,116,117"
echo "start $(date)" >> $R/chain.log
( EXP17_OUT=$R/chk17 EXP16_SEEDS=0,1,2 $PY exp17_evo.py sw_pays >> $R/chk17/evo.log 2>&1 ) &
for V in sw_pays sw_pays_blind sw_full; do
  ( for S in $B; do EXP17_OUT=$R/e17 EXP16_SEEDS=$S $PY exp17_evo.py $V; done ) >> $R/e17/evo_$V.log 2>&1 &
done
wait; echo "exp17 done $(date)" >> $R/chain.log
( EXP19_OUT=$R/chk19 EXP19_SEEDS=0,1,2 $PY exp19_run.py true >> $R/chk19/evo.log 2>&1 ) &
for arm in true sham; do
  ( for S in $B; do EXP19_FORK=$R/e17 EXP19_OUT=$R/e19 EXP19_FORKDIR=$R/e19/forks_$arm EXP19_SEEDS=$S $PY exp19_run.py $arm; done ) >> $R/e19/evo_$arm.log 2>&1 &
done
wait; echo "exp19 done $(date)" >> $R/chain.log
$PY s3_fresh.py >> $R/chain.log 2>&1; echo "chain done $(date)" >> $R/chain.log
