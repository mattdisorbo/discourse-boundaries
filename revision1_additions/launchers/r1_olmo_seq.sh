#!/usr/bin/env bash
# OLMo 2 1B local, 5 variants, strictly sequential. No wait-for-other-python
# loop (nothing else should be running). Fresh launch 2026-11-13 after the
# concurrent attempt OOM'd.
set -u
cd <path>/revision1
export PYTHONPATH=..
mkdir -p local_logs

M="allenai/OLMo-2-0425-1B"
SAFE="allenai__OLMo-2-0425-1B"
for v in single_nobound single_filler single_newline split_okay split_ack; do
    log="local_logs/r1_local_${SAFE}__${v}.log"
    {
        echo "======================================================================"
        echo "$(date -u +%FT%TZ) start OLMo variant=$v (sequential)"
        echo "======================================================================"
    } > "$log"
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
echo "$(date -u +%FT%TZ) OLMo 5 variants done" >> local_logs/r1_olmo_seq_done.log
