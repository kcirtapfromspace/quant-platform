#!/usr/bin/env bash
# Build both images locally. Do not upload images or submit a hosted test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
folder=verification/antithesis/container
docker buildx build --load --platform linux/amd64 -f "$folder/Dockerfile" \
    --target workload -t quant-recovery:pilot .
docker buildx build --load --platform linux/amd64 -f "$folder/Dockerfile" \
    --target config -t quant-recovery-config:pilot .
project="quant-recovery-$$"
compose() { docker compose -p "$project" -f "$folder/docker-compose.yaml" "$@"; }
trap 'compose down --timeout 2' EXIT
compose up --no-build --pull never -d
template=/opt/antithesis/test/v1/quant/singleton_driver_recovery.sh
seed=18446744073709551615
# Setup happens in the entry process. The test template must emit only the
# random input and its two successful assertions, even on repeated invocation.
for n in 1 2; do
    log="/tmp/run-$n.jsonl"
    output=$(compose exec -T -e "ANTITHESIS_SDK_LOCAL_OUTPUT=$log" \
        -e "QUANT_FAULT_SEED=$seed" recovery "$template")
    [[ "$output" == "QUANT_FAULT_OK seed=$seed cases=3 crashes=4 posts=6" ]]
    compose exec -T recovery cat "$log" | python3 -c '
import json, sys
events = [json.loads(line) for line in sys.stdin]
hits = [e["antithesis_assert"] for e in events if e.get("antithesis_assert", {}).get("hit")]
if (len(hits) != 2 or len({a["id"] for a in hits}) != 2
    or any("antithesis_setup" in e for e in events)
    or any(a["condition"] is not True or a["details"]["seed"] != sys.argv[1] for a in hits)):
    raise SystemExit("Invalid container SDK events")
' "$seed"
    echo "$output"
done
