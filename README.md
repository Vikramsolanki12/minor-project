# Intelligent Server Monitoring

## Local demo (historical replay)
Install Docker Desktop (Mac/Windows) or Docker Engine with Compose v2 (Linux). Start Docker. Open a terminal in this directory.

```sh
docker compose build
docker compose run --rm ml python train.py
docker compose up -d
docker compose logs -f ml
```
For a quick smoke training run use `EPOCHS=2 docker compose run --rm ml python train.py` (Bash). Train again with default epochs for evaluation. Ctrl+C exits logs without stopping services.

Open http://localhost:3000 (admin / change-me-local), change password, then Dashboards > Intelligent Server Monitoring. Prometheus: http://localhost:9090; API: http://localhost:8000/docs. `curl http://localhost:8000/predict/server1` returns all 20 forecast steps. `curl http://localhost:8000/evaluation` returns held-out metrics. Replay advances one historical sample every 15 seconds and loops; dashboard time is replay processing time, not original observation time. The forecast panel shows the +5 minute estimate at its issue time, not a future-shifted line. Network features are bytes/second.

## Real Linux server deployment
Install Docker on each monitored Linux host. Run node exporter on each host:

```sh
docker run -d --restart unless-stopped --name node-exporter --net=host --pid=host -v /:/host:ro,rslave prom/node-exporter:v1.8.2 --path.rootfs=/host
```
Allow TCP 9100 only from the monitoring host using a firewall/private network. In prometheus/prometheus.yml uncomment the node job and replace its IP; add a static_configs entry for each additional server with its unique server label. Keep one node exporter per server label. Ensure the monitoring host can reach each address. Start Prometheus first and wait at least 16 minutes for a complete window:

```sh
docker compose up -d prometheus grafana
MODE=live SERVERS=server1 docker compose up -d --force-recreate ml
```
For three real servers use `SERVERS=server1,server2,server3`. Restart Prometheus after config changes (`docker compose restart prometheus`). Verify targets at http://localhost:9090/targets. The live model is trained on historical data; retrain with representative data before trusting alerts. Do not expose exporters or unauthenticated ML API to the internet. For remote dashboard access use an SSH tunnel (`ssh -L 3000:127.0.0.1:3000 user@monitor-host`). Set GRAFANA_PASSWORD before first startup; persisted Grafana passwords are not reset by changing this environment variable.

## Notes
- 16 input metrics; 2 entirely missing application metrics excluded. cAdvisor/GPU integration is not included in this baseline.
- No labelled faults in supplied dataset; anomaly scores are novelty indicators, not validated fault predictions.
- Alerts appear in Prometheus Alerts; external notification routing is not configured.
- `docker compose down` stops services while preserving volumes. Models are stored in ./models.
- Python 3.11 and Docker Compose v2 required. On ARM hosts, if TensorFlow wheel/image build fails, use an x86-64 Linux host or configure the ML service with platform: linux/amd64 (emulation may be slow).
