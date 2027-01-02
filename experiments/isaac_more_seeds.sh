#!/bin/bash
# Eight new seeds of trust and self for the Isaac-RL sharing study, after results/isaac_sharing.md.
# Run from the CoffeeShop folder that holds the first study. Safe to start again: finished runs are skipped.
set -eo pipefail
PY=.venv/bin/python; S=experiments/isaac_sharing.py; D=results/isaac-study-v2; P=$D/protocol.json
mkdir -p $D
[ -e $P ] || $PY $S plan --arms self,trust --seeds 3,4,5,6,7,8,9,10 --out $P > /dev/null
$PY - <<'PYEOF'
import json
a, b = (json.load(open(f"results/isaac-study-{v}/protocol.json")) for v in ("v1", "v2"))
for p in (a, b):
    p.pop("seeds"), p.pop("study_design"), p["budget"].pop("total_study_transitions")
    p["arms"] = {k: p["arms"][k] for k in ("self", "trust")}
bad = [k for k in a if a[k] != b.get(k)]
if bad:
    raise SystemExit(f"STOP: the code or settings differ from the first study: {bad}")
print("Same code and settings as the first study.")
PYEOF
for seed in 3 4 5 6 7 8 9 10; do for arm in self trust; do
  R=checkpoints/isaac-ranged-$arm-s$seed; O=$D/$arm-s$seed.json; L=$D/$arm-s$seed.log
  [ -e $O ] && continue
  if [ -d $R ] && [ ! -e $R/study_audit.json ]; then mv $R $R-unfinished-$(date +%s); fi
  echo "$(date +%H:%M) $arm seed $seed"
  [ -d $R ] || $PY $S train --protocol $P --arm $arm --seed $seed > $L 2>&1 < /dev/null
  if [ -e $R/study_eval_dev.json ]; then cp $R/study_eval_dev.json $O; else
    $PY $S evaluate --protocol $P --run-dir $R --arm $arm --seed $seed --out $O >> $L 2>&1 < /dev/null
  fi
done; done
[ -e $D/report.json ] || $PY $S report --protocol $P $D/self-s*.json $D/trust-s*.json --out $D/report.json > /dev/null
echo "Finished: $D/report.json"
