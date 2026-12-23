#!/bin/bash
# Checkpoint 5: remembering and reading in pieces, each on its own and together. One run at a time, a fresh server for each, about 8 minutes.
cd "$(dirname "$0")/.." || exit 1
run() {  # name, prefix store, piece, requests per second, workload, repeat
  out=experiments/cp5-prefix/$5-$1-rate$4-rep$6
  mkdir -p "$out"
  .venv/bin/python server.py --line 1000 --prefix "$2" --piece "$3" > "$out/table.jsonl" 2> "$out/errors.txt" &
  server=$!
  until curl -sf -o /dev/null http://127.0.0.1:8000/v1/models; do kill -0 $server || exit 1; sleep 0.5; done
  uv run -m bench.loadtest run "$out" "$4" 1 "$5"
  kill $server; wait $server 2>/dev/null
  grep -iE "error|traceback" "$out/errors.txt"
  rm -f "$out/errors.txt"; sleep 5
}
if [ "$1" != 512 ]; then
for rep in 1 2; do
  run neither 0 0 3 shared $rep
  run pieces 0 128 3 shared $rep
  run remember 4096 0 3 shared $rep
  run both 4096 128 3 shared $rep
  run neither 0 0 4 workload $rep  # the control: requests that share nothing
  run both 4096 128 4 workload $rep
done
fi
# The follow-up: 128 was too small. Is 512 better? (bench/prefix.sh 512 runs only this part, about 3 minutes)
for rep in 1 2; do
  run pieces512 0 512 3 shared $rep
  run both512 4096 512 4 workload $rep
done
