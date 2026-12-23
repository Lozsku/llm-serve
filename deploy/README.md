# Running it like a service

A one-machine Kubernetes cluster on this Mac: the server, Prometheus (collects the numbers) and Grafana (draws them).

```bash
brew install colima docker k3d kubernetes-cli helm   # once
deploy/up.sh                                         # start, or update after a change
open http://127.0.0.1:3000                           # the dashboard, no login; only this Mac can reach it
uv run -m bench.failures experiments/cp7-failures    # break it on purpose, 4 minutes
deploy/down.sh                                       # stop (`down.sh delete` removes the cluster and its copy of the model)
```

| File | What |
|---|---|
| `chart/values.yaml` | The settings |
| `chart/templates/server.yaml` | The server: health checks, memory limit, how new versions roll out |
| `chart/templates/watching.yaml` | Prometheus and Grafana |
| `chart/files/alerts.yml` | One rule per kind of trouble |
| `dashboard.py` | Writes the dashboard |

The server runs on the processor here, because containers on a Mac cannot use its GPU.
