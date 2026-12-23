#!/bin/bash
# Start everything: the small Linux machine, the cluster, the server, Prometheus and Grafana. Safe to run again after a change.
# Needs: brew install colima docker k3d kubernetes-cli helm
set -e
cd "$(dirname "$0")/.."
export KUBECONFIG=$PWD/deploy/.kube  # our own file, so other clusters on this computer are never touched
colima status 2>/dev/null || colima start --cpus 6 --memory 6 --disk 30 --mount none
docker build -q -t llm-serve:7 .
if ! docker volume inspect llm-model > /dev/null 2>&1; then
  docker volume create llm-model
  tar -C ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ -chf - config.json tokenizer.json model.safetensors |
    docker run --rm -i -v llm-model:/model --user 0 --entrypoint tar llm-serve:7 -C /model -xf -
fi
if ! k3d cluster list llm > /dev/null 2>&1; then  # open to this Mac only
  k3d cluster create llm --volume llm-model:/model@server:0 --no-lb --api-port 127.0.0.1:6550 --kubeconfig-update-default=false \
    --port 127.0.0.1:8000:30080@server:0:direct --port 127.0.0.1:9090:30090@server:0:direct --port 127.0.0.1:3000:30030@server:0:direct \
    --k3s-arg "--disable=traefik,metrics-server,servicelb@server:0"
fi
k3d cluster start llm > /dev/null 2>&1 || true
k3d kubeconfig get llm > "$KUBECONFIG"
chmod 600 "$KUBECONFIG"
for i in $(seq 60); do kubectl get nodes 2> /dev/null | grep -q ' Ready' && break; sleep 1; done
if ! kubectl get nodes 2> /dev/null | grep -q ' Ready'; then
  echo "The cluster did not come back (its address can change when Colima restarts). Nothing is stored in it: run deploy/down.sh delete, then this again."
  exit 1
fi
k3d image import llm-serve:7 -c llm
helm upgrade --install llm deploy/chart --wait --timeout 5m \
  --set imageId="$(docker image inspect -f '{{.Id}}' llm-serve:7)" "$@"
until curl -sf -o /dev/null http://127.0.0.1:8000/health && curl -sf -o /dev/null http://127.0.0.1:3000/api/health; do sleep 1; done
echo "server http://127.0.0.1:8000 · dashboard http://127.0.0.1:3000 · Prometheus http://127.0.0.1:9090"
