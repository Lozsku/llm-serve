#!/bin/bash
# Checkpoint 4: more people than the server can handle. One run at a time, a fresh server for each, about 7 minutes.
cd "$(dirname "$0")/.." || exit 1
run() {  # name, seats, line, requests per second, copies of the workload, repeat
  out=experiments/cp4-flood/$1-rate$4-rep$6
  mkdir -p "$out"
  .venv/bin/python server.py --seats "$2" --line "$3" > "$out/table.jsonl" 2> "$out/errors.txt" &
  server=$!
  until curl -sf -o /dev/null http://127.0.0.1:8000/v1/models; do kill -0 $server || exit 1; sleep 0.5; done
  uv run -m bench.loadtest run "$out" "$4" "$5"
  kill $server; wait $server 2>/dev/null
  grep -iE "error|traceback" "$out/errors.txt"
  rm -f "$out/errors.txt"; sleep 5
}
for rep in 1 2; do
  run seats8-noline 8 100000 4 1 $rep
  run budget-noline 32 100000 4 1 $rep
  run seats8-noline 8 100000 8 3 $rep
  run budget-noline 32 100000 8 3 $rep
  run budget-line8 32 8 8 3 $rep
done
