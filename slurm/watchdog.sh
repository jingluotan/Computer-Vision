#!/bin/bash
# Watch a group of jobs:  slurm/watchdog.sh <job-name prefix> [log directory, default logs]
# Exits 1 on the first anomaly in any matching log (Python traceback, divergence, out of memory, cancellation,
# time limit), exits 0 when no job with that name prefix is left in the queue.
P=${1:?usage: watchdog.sh <job-name prefix> [log directory]}
L=${2:-logs}
while true; do
  bad=$(grep -lE "Traceback|NON-FINITE|OutOfMemory|CANCELLED|DUE TO TIME" "$L"/${P}*.log 2>/dev/null)
  [ -n "$bad" ] && { echo "ANOMALY: $bad"; exit 1; }
  squeue -u "$USER" -h -o %j | grep -q "^$P" || { echo "ALL DONE"; exit 0; }
  sleep 60
done
