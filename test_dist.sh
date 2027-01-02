#!/bin/bash
# Runs a short 2-process training session with torchrun, on the CPU if there is no GPU,
# and checks that both processes saved their metrics.
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

# Training saves into the current folder, so run it in a temporary one
cd "$out"
torchrun --standalone --nproc_per_node=2 "$root/scripts/train.py" env=needle hydra.run.dir="$out" \
    run.steps=40 run.horizon=20 run.meeting_interval=20 run.meeting_interval_warmup=0 \
    agent.hidden=32 mediator.critic_hidden=32

for rank in 0 1; do
    if [ ! -f "$out/metrics_rank$rank.parquet" ]; then
        echo "Distributed training test FAILED: process $rank saved no metrics"
        exit 1
    fi
done
echo "Distributed training test PASSED"
