#!/usr/bin/env bash
# Run from revision1/ so OUT_DIR lands in revision1/results/...
cd <path>/revision1
export PYTHONPATH=..
mkdir -p local_logs
for v in single_filler single_newline; do
    log="local_logs/r1_local_google__gemma-4-E2B-it__${v}.log"
    echo "======================================================================" | tee "$log"
    echo "$(date -u +%FT%TZ) start Gemma variant=$v (FP16)" | tee -a "$log"
    echo "======================================================================" | tee -a "$log"
    LMMU_MODEL="google/gemma-4-E2B-it" LMMU_VARIANT="$v" \
        python3 multi_domain_boundary_r1.py >> "$log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        echo "$(date -u +%FT%TZ) done Gemma $v" >> "$log"
    else
        echo "$(date -u +%FT%TZ) FAILED Gemma $v (rc=$rc)" >> "$log"
    fi
    sleep 5
done
echo "$(date -u +%FT%TZ) gemma both done"
