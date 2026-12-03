"""HTML/CSS generators for crisp 1920x1080 Code Explorer and Live Terminal scenes."""

from __future__ import annotations

import html
import json


def build_code_explorer_html(files: list[dict[str, str]], title: str = "FABLE 3.0.0 — Project Architecture") -> str:
    """Return a VS-Code-inspired 1920x1080 HTML page that switches between real FABLE source files."""
    files_json = json.dumps(files)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1920px; height: 1080px; overflow: hidden;
    background: #0b1120; color: #e2e8f0;
    font-family: "Segoe UI", system-ui, sans-serif;
    display: flex; flex-direction: column;
  }}
  .titlebar {{
    height: 44px; background: #0f172a; border-bottom: 1px solid #1e293b;
    display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
    font-size: 14px; color: #94a3b8;
  }}
  .titlebar .dots {{ display: flex; gap: 8px; }}
  .dot {{ width: 12px; height: 12px; border-radius: 50%; }}
  .workspace {{ flex: 1; display: flex; min-height: 0; }}
  .sidebar {{
    width: 340px; background: #0d1424; border-right: 1px solid #1e293b;
    padding: 16px 12px; font-family: "Consolas", monospace; font-size: 14px; overflow: hidden;
  }}
  .side-hdr {{
    font-family: "Segoe UI", sans-serif; font-size: 11px; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; color: #64748b; margin-bottom: 12px; padding-left: 8px;
  }}
  .tree-item {{
    padding: 6px 10px; border-radius: 6px; color: #94a3b8; display: flex; align-items: center; gap: 8px;
    margin-bottom: 2px; transition: background 0.2s, color 0.2s;
  }}
  .tree-item.dir {{ color: #38bdf8; font-weight: 600; }}
  .tree-item.active {{ background: rgba(56, 189, 248, 0.14); color: #f8fafc; border-left: 3px solid #38bdf8; }}
  .indent1 {{ padding-left: 24px; }}
  .editor-col {{ flex: 1; display: flex; flex-direction: column; min-width: 0; }}
  .tabs {{
    height: 42px; background: #0f172a; border-bottom: 1px solid #1e293b;
    display: flex; align-items: center; gap: 2px; padding: 0 12px;
  }}
  .tab {{
    padding: 8px 16px; font-family: "Consolas", monospace; font-size: 13px; color: #64748b;
    border-top: 2px solid transparent; background: #0d1424;
  }}
  .tab.active {{ color: #f8fafc; background: #0b1120; border-top-color: #38bdf8; }}
  .code-wrap {{
    flex: 1; padding: 20px 28px; overflow: hidden; background: #0b1120;
    font-family: "Consolas", monospace; font-size: 16px; line-height: 1.55;
  }}
  .code-line {{ display: flex; white-space: pre; }}
  .ln {{ width: 52px; color: #475569; user-select: none; text-align: right; padding-right: 18px; }}
  .src {{ color: #e2e8f0; }}
  .kw {{ color: #c084fc; }}
  .str {{ color: #34d399; }}
  .cmt {{ color: #64748b; font-style: italic; }}
  .statusbar {{
    height: 30px; background: #1e293b; color: #cbd5e1; font-size: 12px;
    display: flex; align-items: center; justify-content: space-between; padding: 0 18px;
  }}
  .pill {{ background: #0284c7; color: #fff; padding: 2px 10px; border-radius: 4px; font-weight: 600; }}
</style>
</head>
<body>
  <div class="titlebar">
    <div class="dots">
      <div class="dot" style="background:#ef4444"></div>
      <div class="dot" style="background:#f59e0b"></div>
      <div class="dot" style="background:#10b981"></div>
    </div>
    <div>fable — Visual Studio Code · D:\\02_Coding_and_Projects\\AI_and_Machine_Learning\\Projects_Collection\\fable</div>
    <div class="pill">FABLE 3.0.0 · RTX 2050</div>
  </div>
  <div class="workspace">
    <div class="sidebar" id="sidebar">
      <div class="side-hdr">Explorer · FABLE</div>
      <div class="tree-item dir">▾ fable/</div>
      <div class="tree-item indent1 active" data-file="engine.py">engine.py</div>
      <div class="tree-item indent1" data-file="sdk.py">sdk.py</div>
      <div class="tree-item indent1" data-file="cli.py">cli.py</div>
      <div class="tree-item indent1 dir">▸ hardware/ (runtime probe)</div>
      <div class="tree-item indent1 dir">▸ capture/ (FX + AST)</div>
      <div class="tree-item indent1 dir">▸ compiler/ (patterns + plan)</div>
      <div class="tree-item indent1 dir">▸ kernels/ (Triton kernels)</div>
      <div class="tree-item indent1 dir">▸ optimizer/ (autotune + cache)</div>
      <div class="tree-item indent1 dir">▸ correctness/ &amp; benchmark/</div>
      <div class="tree-item indent1 dir">▸ explanation/ (Why Engine)</div>
      <div class="tree-item indent1 dir">▸ research/ &amp; prediction/</div>
      <div class="tree-item indent1 dir">▸ impact/ &amp; repro/</div>
      <div class="tree-item indent1 dir">▸ api/ (FastAPI REST v1)</div>
      <div class="tree-item dir" style="margin-top:8px;">▸ frontend/ (React 18 UI)</div>
      <div class="tree-item dir">▸ data/ (fable.db SQLite)</div>
      <div class="tree-item dir">▸ tests/ (unit + contract)</div>
    </div>
    <div class="editor-col">
      <div class="tabs" id="tabs"></div>
      <div class="code-wrap" id="codeWrap"></div>
    </div>
  </div>
  <div class="statusbar">
    <div id="statusLeft">Python 3.14.0 (.venv) · PyTorch 2.9.1+cu128 · Triton 3.9.0</div>
    <div>UTF-8 · LF · Spaces: 4</div>
  </div>
<script>
const FILES = {files_json};
function esc(s) {{
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}
function colorize(line) {{
  const t = line.trimStart();
  if (t.startsWith("#")) return `<span class="cmt">${{esc(line)}}</span>`;
  let h = esc(line);
  h = h.replace(/\\b(def|class|import|from|return|if|else|elif|for|in|with|as|True|False|None|raise)\\b/g, '<span class="kw">$1</span>');
  h = h.replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, '<span class="str">$1</span>');
  return h;
}}
window.showFile = function(idx, scrollLines = 0) {{
  const f = FILES[idx];
  const tabs = document.getElementById("tabs");
  tabs.innerHTML = FILES.map((x, i) => `<div class="tab ${{i===idx?'active':''}}">${{x.name}}</div>`).join("");
  document.querySelectorAll(".tree-item[data-file]").forEach(el => {{
    el.classList.toggle("active", el.getAttribute("data-file") === f.short);
  }});
  const lines = f.code.split("\\n").slice(scrollLines, scrollLines + 34);
  document.getElementById("codeWrap").innerHTML = lines.map((ln, i) =>
    `<div class="code-line"><span class="ln">${{scrollLines + i + 1}}</span><span class="src">${{colorize(ln)}}</span></div>`
  ).join("");
  document.getElementById("statusLeft").textContent = `${{f.name}} · ${{f.subtitle || "FABLE Core Engine"}}`;
}};
window.showFile(0, 0);
</script>
</body>
</html>"""


def build_terminal_html(title: str, subtitle: str) -> str:
    """Return a crisp 1920x1080 dark Windows Terminal HTML page controlled via JS."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1920px; height: 1080px; overflow: hidden;
    background: #070b14; color: #e2e8f0;
    font-family: "Segoe UI", system-ui, sans-serif;
    padding: 28px; display: flex; flex-direction: column;
  }}
  .win {{
    flex: 1; background: #0c1220; border: 1px solid #1e293b; border-radius: 14px;
    display: flex; flex-direction: column; overflow: hidden;
    box-shadow: 0 24px 60px rgba(0,0,0,0.65);
  }}
  .hdr {{
    height: 52px; background: #111a2e; border-bottom: 1px solid #1e293b;
    display: flex; align-items: center; justify-content: space-between; padding: 0 22px;
  }}
  .hdr-left {{ display: flex; align-items: center; gap: 14px; }}
  .dots {{ display: flex; gap: 8px; }}
  .dot {{ width: 13px; height: 13px; border-radius: 50%; }}
  .tab {{
    background: #0c1220; border: 1px solid #334155; border-bottom: none;
    padding: 7px 18px; border-radius: 8px 8px 0 0; font-size: 14px; color: #38bdf8; font-weight: 600;
  }}
  .badge {{
    background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.35);
    padding: 5px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
  }}
  .banner {{
    background: #0f172a; border-bottom: 1px solid #1e293b;
    padding: 12px 26px; font-size: 15px; color: #94a3b8; display: flex; justify-content: space-between;
  }}
  .term {{
    flex: 1; padding: 24px 30px; overflow-y: auto;
    font-family: "Consolas", "Cascadia Mono", monospace; font-size: 18px; line-height: 1.5;
  }}
  .prompt {{ color: #34d399; font-weight: 700; }}
  .cmd {{ color: #f8fafc; font-weight: 700; }}
  .out-line {{ color: #cbd5e1; white-space: pre-wrap; word-break: break-word; }}
  .ok {{ color: #34d399; }}
  .warn {{ color: #fbbf24; }}
  .info {{ color: #38bdf8; }}
  .head {{ color: #a78bfa; font-weight: 700; }}
  .cursor {{ display: inline-block; width: 10px; height: 20px; background: #38bdf8; vertical-align: middle; }}
</style>
</head>
<body>
  <div class="win">
    <div class="hdr">
      <div class="hdr-left">
        <div class="dots">
          <div class="dot" style="background:#ef4444"></div>
          <div class="dot" style="background:#f59e0b"></div>
          <div class="dot" style="background:#10b981"></div>
        </div>
        <div class="tab">{html.escape(title)}</div>
      </div>
      <div class="badge">{html.escape(subtitle)}</div>
    </div>
    <div class="banner">
      <span>PS D:\\02_Coding_and_Projects\\AI_and_Machine_Learning\\Projects_Collection\\fable&gt; (.venv)</span>
      <span style="color:#38bdf8;">Live Hardware: NVIDIA GeForce RTX 2050 · CUDA 12.8 · Triton 3.9.0</span>
    </div>
    <div class="term" id="term"></div>
  </div>
<script>
const term = document.getElementById("term");
function esc(s) {{
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}
function styleLine(line) {{
  const s = esc(line);
  if (/\\b(ok|True|full_fusion|verified|cuda_execution|1\\.48x|Wrote)\\b/i.test(line)) {{
    return `<div class="out-line ok">${{s}}</div>`;
  }}
  if (/\\b(Warning|available_unverified|block_fusion|Insufficient|slower|0\\.21x|Parity)\\b/i.test(line)) {{
    return `<div class="out-line warn">${{s}}</div>`;
  }}
  if (/^(FABLE|Model:|Ops:|Sequence:|Decision:|Dims:|Why:|Warnings:|Experiment|Dry run|Selected:|Analyze|Optimized:|Executable:|Output)/.test(line.trim())) {{
    return `<div class="out-line info">${{s}}</div>`;
  }}
  return `<div class="out-line">${{s}}</div>`;
}}
window.clearTerm = () => {{ term.innerHTML = ""; }};
window.addSection = (label) => {{
  const d = document.createElement("div");
  d.className = "head";
  d.style.margin = "14px 0 6px 0";
  d.textContent = label;
  term.appendChild(d);
  term.scrollTop = term.scrollHeight;
}};
window.startCmd = (cmd) => {{
  const row = document.createElement("div");
  row.style.margin = "8px 0 6px 0";
  row.innerHTML = `<span class="prompt">(.venv) PS fable&gt; </span><span class="cmd">${{esc(cmd)}}</span>`;
  term.appendChild(row);
  term.scrollTop = term.scrollHeight;
}};
window.appendLine = (line) => {{
  const tmp = document.createElement("div");
  tmp.innerHTML = styleLine(line);
  term.appendChild(tmp.firstChild);
  term.scrollTop = term.scrollHeight;
}};
window.appendCodeBlock = (title, code) => {{
  const pre = document.createElement("pre");
  pre.style.cssText = "background:#090e1a;border:1px solid #1e293b;border-radius:8px;padding:14px 18px;margin:8px 0 12px 0;color:#93c5fd;font-size:15px;line-height:1.45;";
  pre.textContent = "# " + title + "\\n" + code;
  term.appendChild(pre);
  term.scrollTop = term.scrollHeight;
}};
</script>
</body>
</html>"""
