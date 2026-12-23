#!/bin/bash
# Checkpoint 3 measurements, kept as a record. Runs with the code of commit 1d4cfb4, not with later versions.
cd "$(dirname "$0")/.." || exit 1
uv run -m bench.batch_size 2>&1 | grep batch
run() {  # mode, requests per second, repeat
  out=experiments/cp3-continuous/$1-rate$2-rep$3
  mkdir -p "$out"
  .venv/bin/python server.py 8 "$1" > "$out/table.jsonl" 2> "$out/errors.txt" &
  server=$!
  until curl -sf -o /dev/null http://127.0.0.1:8000/v1/models; do kill -0 $server || exit 1; sleep 0.5; done
  uv run -m bench.loadtest run "$out" "$2"
  kill $server; wait $server 2>/dev/null
  grep -iE "error|traceback" "$out/errors.txt"
  rm -f "$out/errors.txt"; sleep 5
}
for rep in 1 2; do for rate in 2 4; do run static $rate $rep; run continuous $rate $rep; done; done
