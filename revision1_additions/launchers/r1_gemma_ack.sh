#!/usr/bin/env bash
cd <path>/revision1
export PYTHONPATH=..
# Wait for the OLMo (and any other r1 runner) to complete
while pgrep -f "python3 multi_domain_boundary_r1.py" > /dev/null; do
    sleep 30
done
log="local_logs/r1_local_google__gemma-4-E2B-it__split_ack.log"
echo "======================================================================" | tee "$log"
echo "$(date -u +%FT%TZ) start Gemma split_ack (FP16, local transformers 5.23)" | tee -a "$log"
echo "======================================================================" | tee -a "$log"
LMMU_MODEL="google/gemma-4-E2B-it" LMMU_VARIANT="split_ack" \
    python3 multi_domain_boundary_r1.py >> "$log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
    echo "$(date -u +%FT%TZ) done Gemma split_ack" >> "$log"
else
    echo "$(date -u +%FT%TZ) FAILED Gemma split_ack (rc=$rc)" >> "$log"
fi
