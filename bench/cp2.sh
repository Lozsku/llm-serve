#!/bin/bash
# Checkpoint 2: one at a time against batches of up to 8. One run at a time, a fresh server for each, about 7 minutes.
cd "$(dirname "$0")/.." || exit 1
uv run -m bench.batch_size 2>&1 | grep batch
run() {  # max batch, requests per second, repeat
  out=experiments/cp2-static/batch$1-rate$2-rep$3
  mkdir -p "$out"
  .venv/bin/python server.py "$1" > "$out/batches.jsonl" 2> "$out/errors.txt" &
  server=$!
  until curl -sf -o /dev/null http://127.0.0.1:8000/v1/models; do kill -0 $server || exit 1; sleep 0.5; done
  uv run -m bench.loadtest run "$out" "$2"
  kill $server; wait $server 2>/dev/null
  [ -s "$out/errors.txt" ] && grep -iE "error|traceback" "$out/errors.txt"
  rm -f "$out/errors.txt"; sleep 8
}
for rep in 1 2 3; do run 1 2 $rep; run 8 2 $rep; run 8 4 $rep; done
