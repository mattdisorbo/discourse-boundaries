#!/usr/bin/env bash
# OLMo 2 1B local runs for the 5 variants not already in the paper's main-run JSON.
# Waits for the running Gemma job to finish by checking the gemma PID.
cd <path>/revision1
export PYTHONPATH=..
mkdir -p local_logs

# Wait for any ongoing python3 running the r1 runner to finish
while pgrep -f "python3 multi_domain_boundary_r1.py" > /dev/null; do
    sleep 30
done

M="allenai/OLMo-2-0425-1B"
SAFE="allenai__OLMo-2-0425-1B"
for v in single_nobound single_filler single_newline split_okay split_ack; do
    log="local_logs/r1_local_${SAFE}__${v}.log"
    echo "======================================================================" | tee "$log"
    echo "$(date -u +%FT%TZ) start OLMo variant=$v" | tee -a "$log"
    echo "======================================================================" | tee -a "$log"
    LMMU_MODEL="$M" LMMU_VARIANT="$v" \
        python3 multi_domain_boundary_r1.py >> "$log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        echo "$(date -u +%FT%TZ) done OLMo $v" >> "$log"
    else
        echo "$(date -u +%FT%TZ) FAILED OLMo $v (rc=$rc)" >> "$log"
    fi
    sleep 5
done
echo "$(date -u +%FT%TZ) OLMo 5 variants done"
