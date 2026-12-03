# Remote Deployment

The dashboard is a client of a backend that owns the accelerator. Every
hardware value shown in the browser comes from that backend. The browser's own
GPU is never queried and is never displayed.

## Deployment modes

FABLE reports a deployment label in `GET /api/v1/system/environment`
(`deployment.mode`) and in the dashboard's Hardware page:

| `FABLE_DEPLOYMENT` | Reported mode | Use when |
| --- | --- | --- |
| unset | `server`, or `container` if `/.dockerenv` / `KUBERNETES_SERVICE_HOST` is detected | Safe default. |
| `local` | `local` | Backend and browser on the same workstation. |
| `remote` | `remote` | Backend on another machine, accessed over the network. |
| `container` | `container` | Container or Kubernetes deployment. |
| `server` | `server` | Shared server whose topology you do not want to label further. |

`deployment.execution_host` is always `backend`. This is structural: it is not
possible to configure FABLE to report client-side hardware.

## Remote GPU workstation

On the GPU machine:

```bash
export FABLE_DEPLOYMENT=remote
export FABLE_HOST=0.0.0.0
export FABLE_PORT=8000
python server.py
```

From the client, open `http://<gpu-host>:8000`. The Hardware page shows the
GPU workstation's probe: devices, free memory, precision probe results,
Triton status, selected device.

The CORS allow-list in `fable/api/app.py` covers localhost development ports.
Serving the dashboard and API from the same origin — as `server.py` does by
mounting `frontend/dist` — needs no CORS configuration. A separately hosted
frontend must add its origin to that list and be rebuilt/redeployed.

## Remote API only

Headless clients can drive the same workflow over `/api/v1`:

```bash
BASE=http://gpu-host:8000

# 1. What is this machine?
curl $BASE/api/v1/system/hardware
curl $BASE/api/v1/system/capabilities

# 2. Choose a device explicitly (optional; auto picks the freest CUDA device)
#    Use an index printed by system/devices on this host, e.g. "cuda:<index>".
curl -X POST $BASE/api/v1/system/device/select \
  -H "Content-Type: application/json" -d '{"device": "cuda"}'

# 3. Preview whether a fused-MLP workload fits, without executing it
curl "$BASE/api/v1/system/plan?m=512&k=1024&h=4096&n=1024&dtype=float16"

# 4. Analyze, then optimize (template names come from fable/capture/templates.py)
curl -X POST $BASE/api/v1/compiler/analyze \
  -H "Content-Type: application/json" \
  -d '{"template": {"template": "swiglu_mlp", "dims": {"in_dim": 1024, "hidden": 2816, "out_dim": 1024}, "batch": 8, "seq": 512, "dtype": "float16", "device": "auto"}}'

curl -X POST $BASE/api/v1/compiler/optimize \
  -H "Content-Type: application/json" \
  -d '{"template": {"template": "swiglu_mlp", "dims": {"in_dim": 1024, "hidden": 2816, "out_dim": 1024}, "batch": 8, "seq": 512, "dtype": "float16", "device": "auto"}, "background": true}'

# 5. Poll the job; the response carries the execution plan and measured results
curl $BASE/api/v1/compiler/jobs/<job_id>

# 6. Fetch a persisted benchmark record
curl $BASE/api/v1/benchmark/<benchmark_id>
```

Request bodies are validated by Pydantic models in `fable/api/schemas.py`.
Invalid device names, unsupported precisions and oversized workloads return
structured 400 responses (error codes listed in
[TROUBLESHOOTING.md](TROUBLESHOOTING.md)) — not a silent fallback that would
make a remote result look better than it is.

## Latency and interpretation

* Execution happens on the backend. Network latency is not part of the
  measured kernel time; timings come from CUDA events on the backend device.
* A remote result is only comparable with another result from the same
  device/backend/dtype. Every benchmark record embeds an environment snapshot;
  compare those, not just the speedup number.
* If the selected device is `cpu` because someone set an override, remote
  results will be CPU results. The execution plan mode says `cpu_reference`
  explicitly.

## Security

FABLE has no built-in authentication or authorization.

* Bind to `127.0.0.1` (the default) unless remote access is intended.
* For LAN or internet exposure, terminate TLS and require authentication at a
  reverse proxy, and restrict which hosts can reach the backend.
* The API executes kernels on the backend device and reads/writes its
  `data/` and `cache/` directories. Treat access as equivalent to access to
  that machine's GPU.
* Arbitrary user Python is never executed. Analysis accepts supported model
  specifications/templates only; there is no "run my code" endpoint.

## Multi-user considerations

* Device selection is a process-wide override. Two clients sharing a backend
  share that selection; a request can still pass an explicit device, which
  wins over the override.
* Memory checks use free memory at plan time. Concurrent tenants can invalidate
  that estimate between planning and execution; FABLE reports allocation
  failures instead of retrying with silently reduced shapes.

## Related

* [INSTALL.md](INSTALL.md) — base installation
* [CONTAINER.md](CONTAINER.md) — container and Kubernetes recipes
* [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) — what the probe can
  and cannot detect
