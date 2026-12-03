# Free Cloud Deployment Guide (FABLE)

FABLE requires a real NVIDIA GPU backend (`torch` + `triton` + CUDA) for `triton_cuda` kernel compilation and benchmarking, while its UI, FX/AST capture, memory/traffic analysis, and history/research tools also run in `cpu_reference` mode on CPU-only hosts. Because Vercel only hosts static frontends and CPU-only serverless functions, deploy the backend to a cloud host (or combine a 24/7 CPU deployment with an on-demand cloud GPU).

Everything in FABLE probes the host at runtime (`fable/hardware/detector.py`), so whichever cloud machine you deploy to (CPU-only container, Tesla T4, L4, A10G, RTX 3090/4090, etc.) is detected and reported dynamically for all browser visitors.

> **Reality check on free 24/7 GPUs:** No cloud provider currently offers a permanent 24/7 NVIDIA GPU completely free without a credit card on file. The practical zero-card setup used for this repository pairs **Render Free** (24/7 always-on `cpu_reference` web app) with **Google Colab + ngrok** (on-demand live `Tesla T4` + `Triton` GPU sessions).

---

## Live Deployments Summary

| Mode | Host | Public / Notebook Link | Execution Mode | Requirements |
| --- | --- | --- | --- | --- |
| **24/7 Always-On Web App** | Render Free (`Dockerfile.render`) | `https://fable-dhze.onrender.com` | `cpu_reference` | Free, zero credit card (sleeps after 15 min idle) |
| **On-Demand Cloud GPU** | Google Colab (`T4 GPU`) + ngrok | [Colab Notebook](https://colab.research.google.com/drive/1p-rQEOWe78RqD5ayN9__qYi6sQ2nExUo) | `triton_cuda` (`Tesla T4`) | Free, zero credit card (active while Colab session runs) |
| **24/7 Auto-Waking GPU** | Modal (`modal_app.py`) | `https://<user>--fable-web.modal.run` | `triton_cuda` (`T4` / `L4` / `A10G`) | `$0/mo` Starter (`$30/mo` credits; payment method required) |

---

## Option 1 (24/7 Always-On, Zero Card): Render Free Web Service (`cpu_reference`)

Render hosts Docker web services on its Free tier (`750 hrs/month`, `512 MB RAM`, auto-sleeps after 15 min idle, auto-wakes on visit) with no credit card required. It runs FABLE in `cpu_reference` mode (dashboard, FX/AST capture, memory analysis, history, predictions, research, and impact pages work; Triton GPU kernels report unavailable, and `FABLE_ALLOW_DOWNLOAD=0` prevents loading large LLM weights inside 512 MB RAM).

1. Connect your GitHub repo (`Sandy5604G/fable`) on **dashboard.render.com** → **New + → Blueprint** (or **Web Service**).
2. Render reads `render.yaml` and builds `Dockerfile.render` (CPU-only PyTorch + FastAPI + `frontend/dist`).
3. Choose the **`$0 / month (Free)`** instance and set **Health Check Path** to `/api/health`.
4. Live deployment URL: `https://fable-dhze.onrender.com` (works 24/7 on desktop and mobile; first visit after idle takes ~1 min to wake).

---

## Option 2 (Real Cloud GPU + Triton, Zero Card): Google Colab Free T4 + ngrok

Use this whenever you need live **NVIDIA Tesla T4 + Triton (`triton_cuda`)** execution from a public URL without a credit card or local GPU:

- **Colab Notebook:** `https://colab.research.google.com/drive/1p-rQEOWe78RqD5ayN9__qYi6sQ2nExUo`

1. Open Google Colab and choose **Runtime → Change runtime type → T4 GPU → Save**.
2. **Cell 1 — Clone & install FABLE with GPU + UI dependencies:**
   ```bash
   !git clone https://github.com/Sandy5604G/fable.git fable
   %cd fable
   !pip install -q -e ".[gpu,ui]"
   ```
3. **Cell 2 — Start `server.py` cleanly and expose it via ngrok:**
   *(Uses `pyngrok` because `*.trycloudflare.com` TLS connections may be reset by some ISPs. Sign up free at `ngrok.com` with Google/GitHub—no card required for HTTP tunnels—and optionally claim one free static domain under Universal Gateway → Domains.)*
   ```python
   import os, subprocess, time, urllib.request
   !pip install -q pyngrok
   from pyngrok import ngrok

   subprocess.run(["pkill", "-f", "server.py"], check=False)
   ngrok.kill()
   time.sleep(1)

   env = {**os.environ, "FABLE_HOST": "0.0.0.0", "FABLE_PORT": "8000", "FABLE_DEPLOYMENT": "remote"}
   server = subprocess.Popen(["python", "server.py"], env=env)

   for _ in range(30):
       try:
           with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2) as r:
               if r.status == 200:
                   break
       except Exception:
           time.sleep(1)

   ngrok.set_auth_token("YOUR_NGROK_AUTHTOKEN")
   # Optional: pass domain="your-static-domain.ngrok-free.dev"
   print("Public URL:", ngrok.connect(8000, "http").public_url)
   ```
4. Open the printed HTTPS URL (e.g. `https://green-grafted-winking.ngrok-free.dev` when running) and click **Visit Site** once on ngrok's interstitial page.
   > **Note:** Colab runtimes disconnect after browser inactivity or session time limits, so the tunnel remains online only while the Colab session is running.

---

## Option 3 (24/7 Auto-Waking GPU, Card Required): Modal ($30/mo Free Credits)

Modal's Starter plan is **$0/month** and includes **$30/month in free credits** (~50 hours/month of active NVIDIA T4 time), though Modal requires adding a payment method on file to unlock GPU execution. Containers scale to zero when idle ($0 cost while unused) and persist `data/`, `cache/`, and `reports/` in a Modal Volume (`fable-state`).

### 1. Build the frontend locally
FastAPI serves `frontend/dist` directly:
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 2. Install Modal and authenticate (one-time)
```powershell
pip install modal
modal setup
```

### 3. Deploy to a cloud GPU
```powershell
modal deploy modal_app.py
```
(Default GPU is `T4`. To use an `L4` or `A10G`, set `$env:FABLE_MODAL_GPU="L4"` before deploying.)

Modal prints your public HTTPS URL, e.g.:
`https://<your-username>--fable-web.modal.run`

Open that link in any browser:
- **Full React dashboard** loads at `/`
- **API & Swagger docs** work at `/api/health` and `/api/docs`
- **Hardware & Environment** dynamically shows the cloud NVIDIA GPU (e.g., `Tesla T4`), not your local GPU.

### 4. (Optional) Put the UI on Vercel (`*.vercel.app`)
If you specifically want a `*.vercel.app` link:
1. Create `frontend/vercel.json`:
   ```json
   {
     "rewrites": [
       { "source": "/api/(.*)", "destination": "https://<your-username>--fable-web.modal.run/api/$1" },
       { "source": "/(.*)", "destination": "/index.html" }
     ]
   }
   ```
2. Deploy `frontend/` to Vercel:
   ```powershell
   cd frontend
   npx vercel --prod
   ```
> **Note:** Direct `*.modal.run` links handle long-running autotune/benchmark/SSE requests directly without Vercel's serverless proxy timeout limits.

---

## Option 4: Hugging Face Spaces (Requires PRO for Docker/Gradio)

Hugging Face Spaces restricts free `cpu-basic` Docker and Gradio Spaces to **PRO** accounts (`Static Spaces` remain free, which cannot run the Python/FastAPI backend). If you have a Hugging Face PRO account, `Dockerfile.hf` and `scripts/deploy_hf_space.py` are included to stage and upload a CPU Docker Space (`2 vCPU, 16 GB RAM`) running FABLE in `cpu_reference` mode:

1. Install the Hugging Face CLI and log in (create a **Write** access token at https://huggingface.co/settings/tokens):
   ```powershell
   python -m pip install huggingface_hub
   python -m huggingface_hub.commands.huggingface_cli login
   ```
2. Deploy directly using the helper script (stages `Dockerfile.hf` as `Dockerfile`, adds Space YAML metadata, and uploads):
   ```powershell
   python scripts/deploy_hf_space.py --repo-id YOUR_HF_USERNAME/fable
   ```
3. Open your live Space URL:
   - `https://huggingface.co/spaces/YOUR_HF_USERNAME/fable`
   - Direct app URL: `https://YOUR_HF_USERNAME-fable.hf.space`

---

## Option 5: Docker / RunPod (CUDA)

A production CUDA `Dockerfile` and `.dockerignore` are included at the repo root:
```bash
docker build -t fable:cuda .
docker run --rm --gpus all -p 8000:8000 -v "$(pwd)/cache:/app/cache" -v "$(pwd)/data:/app/data" fable:cuda
```

---

## Security Note
FABLE has no built-in user authentication. Only share your public link with trusted reviewers, keep `HF_TOKEN` / `NGROK_AUTHTOKEN` / GitHub PATs private (never commit them), and remove or pause deployments when not actively demoing.
