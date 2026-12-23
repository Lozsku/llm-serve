#!/bin/bash
# Stop our cluster and give its memory back. `down.sh delete` deletes the cluster and our copy of the model as well.
# Colima itself keeps running, because other projects may have containers in it. To stop it too: colima stop
if [ "$1" = delete ]; then
  k3d cluster delete llm && docker volume rm llm-model && rm -f "$(dirname "$0")/.kube"
else
  k3d cluster stop llm
fi
echo "still running in Colima:"
docker ps --format '  {{.Names}}'
