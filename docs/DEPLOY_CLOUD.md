# Free Cloud GPU Deployment Guide (FABLE)

FABLE requires a real NVIDIA GPU backend (`torch` + `triton` + CUDA). Because Vercel only hosts static frontends and CPU-only serverless functions, deploy the **GPU backend** to a free cloud GPU host, and optionally connect **Vercel** in front of it.

Everything in FABLE probes the GPU at runtime (`fable/hardware/detector.py`), so whichever cloud GPU you deploy to (T4, L4, A10G, RTX 3090/4090, etc.) will be detected and used dynamically for all browser visitors.

---

## Option 1 (Recommended): Modal — Permanent Free Public Link ($30/mo Free Credits)

Modal's Starter plan is **$0/month** and includes **$30/month in free credits** (~50 hours/month of active NVIDIA T4 time). Containers scale to zero when idle ($0 cost while unused) and persist `data/`, `cache/`, and `reports/` in a Modal Volume (`fable-state`).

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
- **Hardware & Environment** dynamically shows the cloud NVIDIA GPU (e.g., `Tesla T4`), not your local RTX 2050.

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

## Option 2 (Zero Credit Card): Google Colab Free T4 + Cloudflare Tunnel

If you want a quick live demo without card/phone verification:
1. Make sure `frontend/dist` is built and your project is on GitHub (or uploaded to Google Drive).
2. Open Google Colab and choose **Runtime -> Change runtime type -> T4 GPU**.
3. Run in a Colab cell:
   ```bash
   !git clone https://github.com/<YOUR_USER>/<YOUR_REPO>.git fable
   %cd fable
   !pip install -q -e ".[gpu,ui]"
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
   !chmod +x /usr/local/bin/cloudflared
   ```
4. Start FABLE + Cloudflare Tunnel:
   ```python
   import os, subprocess, time
   server = subprocess.Popen(["python", "server.py"], env={**os.environ, "FABLE_HOST": "0.0.0.0", "FABLE_DEPLOYMENT": "remote"})
   time.sleep(5)
   !cloudflared tunnel --url http://127.0.0.1:8000
   ```
5. Open the printed `https://....trycloudflare.com` URL.

---

## Option 3: Render Free Web Service (24/7 CPU Tier, Zero Credit Card)

Render hosts Docker web services on its Free tier (`750 hrs/month`, `512 MB RAM`, auto-sleeps after 15 min idle, auto-wakes on visit) with no credit card required. It runs FABLE in `cpu_reference` mode (dashboard, FX/AST capture, memory analysis, history, predictions, research, and impact pages work; Triton GPU kernels report unavailable, and `FABLE_ALLOW_DOWNLOAD=0` prevents loading large LLM weights inside 512 MB RAM).

1. Connect your GitHub repo (`Sandy5604G/fable`) on **dashboard.render.com** → **New + → Blueprint** (or **Web Service**).
2. Render automatically reads `render.yaml` and builds `Dockerfile.render` (CPU-only PyTorch + FastAPI + `frontend/dist`).
3. Once deployed, Render gives you a permanent HTTPS link like `https://fable-xxxx.onrender.com` (works 24/7 on laptop and mobile).

---

## Option 4: Hugging Face Spaces (Requires PRO for Docker/Gradio)

Hugging Face Spaces provides a free 24/7 CPU Basic Docker Space (`2 vCPU, 16 GB RAM`) with no credit card required. It runs FABLE in `cpu_reference` mode (dashboard, FX/AST capture, memory analysis, history, predictions, research, and impact pages all work; Triton GPU kernels report unavailable).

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

## Option 4: Docker / RunPod (CUDA)

A production CUDA `Dockerfile` and `.dockerignore` are included at the repo root:
```bash
docker build -t fable:cuda .
docker run --rm --gpus all -p 8000:8000 -v "$(pwd)/cache:/app/cache" -v "$(pwd)/data:/app/data" fable:cuda
```

---

## Security Note
FABLE has no built-in user authentication. Only share your public link with trusted reviewers, and remove/pause the deployment (or add Cloudflare Access / proxy auth) when not actively demoing.
