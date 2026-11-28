"""Spin(8) Safetensors Quantizer Desktop Web UI + CLI Application.

Run as CLI:
  uv run --with numpy --with tqdm python spin8_quantizer_app.py --input model.safetensors --output model-spin8.gguf --mode nvfp4

Run as Local Drag-and-Drop Web App:
  uv run --with numpy --with tqdm python spin8_quantizer_app.py --serve --port 8788
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import tempfile
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from spin8_quantizer_core import (
    create_demo_safetensors,
    quantize_safetensors_to_spin8_gguf,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("spin8_app")

OUT_DIR = Path(__file__).resolve().parent / "outputs"

HTML_UI = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SO(8)T Spin(8) Safetensors Quantizer</title>
<style>
  :root { --bg:#070b12; --card:#0f172a; --border:#1e293b; --em:#10b981; --cy:#06b6d4; --gd:#f59e0b; --tx:#e2e8f0; --mut:#94a3b8; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--tx); }
  .wrap { max-width:960px; margin:28px auto; padding:0 18px; }
  h1 { margin:0 0 6px; font-size:26px; background:linear-gradient(90deg,#fff,var(--cy),var(--em)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
  .sub { color:var(--mut); margin-bottom:20px; font-size:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; margin-bottom:16px; }
  .drop { border:2px dashed #334155; border-radius:12px; padding:30px; text-align:center; cursor:pointer; transition:.2s; }
  .drop.over { border-color:var(--em); background:rgba(16,185,129,.08); }
  .row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-top:14px; }
  select, input[type=text] { background:#020617; color:var(--tx); border:1px solid #334155; border-radius:8px; padding:9px 12px; font-size:14px; }
  input[type=text] { flex:1; min-width:260px; }
  button { background:linear-gradient(90deg,var(--em),var(--cy)); color:#020617; font-weight:700; border:none; border-radius:8px; padding:10px 18px; cursor:pointer; font-size:14px; }
  button.sec { background:#1e293b; color:var(--tx); }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-top:14px; }
  .stat { background:#020617; border:1px solid var(--border); border-radius:10px; padding:12px; }
  .stat .k { font-size:12px; color:var(--mut); }
  .stat .v { font-size:22px; font-weight:800; color:var(--gd); margin-top:4px; }
  table { width:100%; border-collapse:collapse; margin-top:14px; font-size:13px; }
  th, td { text-align:left; padding:8px; border-bottom:1px solid var(--border); }
  th { color:var(--cy); }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:rgba(16,185,129,.18); color:var(--em); }
  #log { font-family:ui-monospace,monospace; font-size:12px; color:var(--mut); margin-top:10px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>SO(8)T Spin(8) Safetensors Quantizer</h1>
  <div class="sub">通常の <code>.safetensors</code>（F16 / BF16 / F32）をドラッグ＆ドロップまたはパス指定するだけで、八元数フロベニウス射影 + Spin(8) Triality 量子化 GGUF v3 を即座に生成（最大 76.8× 圧縮）</div>

  <div class="card">
    <div id="drop" class="drop">
      <div style="font-size:16px;font-weight:700;">ここに <code>.safetensors</code> ファイルをドロップ（またはクリックして選択）</div>
      <div style="font-size:12px;color:#94a3b8;margin-top:6px;">大容量モデル（数GB〜）は下の「ローカルパス指定」を使うとコピー無しで超高速変換できます</div>
      <input id="fileInput" type="file" accept=".safetensors" style="display:none" />
    </div>

    <div class="row">
      <select id="mode">
        <option value="nvfp4">SO8T_OCT_NVFP4 (Type 109: 25.6x / Triality 76.8x)</option>
        <option value="f16">SO8T_OCT_F16 (Type 108: 8.0x / Triality 24.0x, TC直結)</option>
      </select>
      <label style="font-size:13px;"><input id="triality" type="checkbox" checked /> Spin(8) Triality 三重推論モード (V8/S8+/S8-)</label>
      <button class="sec" onclick="runDemo()">デモ .safetensors で即テスト</button>
    </div>

    <div class="row">
      <input id="localPath" type="text" placeholder="大容量モデル用ローカルパス (例: C:\models\model.safetensors)" />
      <button onclick="runLocalPath()">ローカルパスを Spin(8) 量子化</button>
    </div>
    <div id="log">待機中...</div>
  </div>

  <div id="resultCard" class="card" style="display:none;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <strong style="font-size:16px;">変換完了レポート</strong>
      <a id="dlLink" href="#" style="color:#10b981;font-weight:700;text-decoration:none;">⬇ 生成された .gguf をダウンロード</a>
    </div>
    <div class="stats" id="stats"></div>
    <table>
      <thead><tr><th>Tensor</th><th>Shape</th><th>Input</th><th>Output Type</th><th>Size</th><th>SQNR / Energy</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('fileInput');
const logEl = document.getElementById('log');

drop.onclick = () => fileInput.click();
drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); };
fileInput.onchange = () => { if (fileInput.files[0]) uploadFile(fileInput.files[0]); };

function getOpts() {
  return { mode: document.getElementById('mode').value, triality: document.getElementById('triality').checked ? '1' : '0' };
}

async function uploadFile(file) {
  const { mode, triality } = getOpts();
  logEl.textContent = `量子化中: ${file.name} (${(file.size/1048576).toFixed(2)} MB)...`;
  const res = await fetch(`/api/upload?filename=${encodeURIComponent(file.name)}&mode=${mode}&triality=${triality}`, {
    method: 'POST', body: file
  });
  const data = await res.json();
  renderResult(data);
}

async function runLocalPath() {
  const path = document.getElementById('localPath').value.trim();
  if (!path) return;
  const { mode, triality } = getOpts();
  logEl.textContent = `ローカルファイルを並列 Spin(8) 量子化中: ${path} ...`;
  const res = await fetch('/api/quantize-path', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ path, mode, triality: triality === '1' })
  });
  renderResult(await res.json());
}

async function runDemo() {
  const { mode, triality } = getOpts();
  logEl.textContent = 'デモ .safetensors を生成して Spin(8) 量子化中...';
  const res = await fetch(`/api/demo?mode=${mode}&triality=${triality}`, { method: 'POST' });
  renderResult(await res.json());
}

function renderResult(d) {
  if (d.error) { logEl.textContent = 'エラー: ' + d.error; return; }
  logEl.textContent = `完了 (${d.elapsed_sec.toFixed(3)}s) -> ${d.output_path}`;
  document.getElementById('resultCard').style.display = 'block';
  const fname = d.output_path.split(/[\\\\/]/).pop();
  const dl = document.getElementById('dlLink');
  dl.href = `/api/download?file=${encodeURIComponent(fname)}`;
  dl.textContent = `⬇ ${fname} をダウンロード`;

  document.getElementById('stats').innerHTML = `
    <div class="stat"><div class="k">実圧縮率 (vs 入力)</div><div class="v">${d.compression_ratio.toFixed(1)}x</div></div>
    <div class="stat"><div class="k">Triality 実効圧縮率</div><div class="v">${d.triality_effective_ratio.toFixed(1)}x</div></div>
    <div class="stat"><div class="k">NVFP4 平均 SQNR</div><div class="v">${d.avg_nvfp4_sqnr_db ? d.avg_nvfp4_sqnr_db.toFixed(2)+' dB' : 'FP16 Exact'}</div></div>
    <div class="stat"><div class="k">出力サイズ</div><div class="v">${(d.total_quantized_bytes/1024).toFixed(1)} KB</div></div>
  `;
  document.getElementById('tbody').innerHTML = d.tensors.map(t => `
    <tr>
      <td><code>${t.name}</code></td>
      <td>[${t.shape.join(', ')}]</td>
      <td>${t.original_dtype}</td>
      <td><span class="badge">${t.output_type}</span></td>
      <td>${(t.original_bytes/1024).toFixed(1)}KB → ${(t.quantized_bytes/1024).toFixed(1)}KB</td>
      <td>${t.sqnr_db ? t.sqnr_db.toFixed(2)+' dB' : '-'}</td>
    </tr>
  `).join('');
}
</script>
</body>
</html>
"""


class Spin8Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        LOGGER.info("HTTP %s", format % args)

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_UI.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if parsed.path == "/api/download":
            qs = parse_qs(parsed.query)
            fname = Path(qs.get("file", [""])[0]).name
            target = OUT_DIR / fname
            if not target.is_file():
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path == "/api/demo":
                mode = qs.get("mode", ["nvfp4"])[0]
                triality = qs.get("triality", ["1"])[0] == "1"
                demo_in = OUT_DIR / "demo_input.safetensors"
                create_demo_safetensors(demo_in)
                out_gguf = OUT_DIR / f"demo_spin8_{mode}.gguf"
                summary = quantize_safetensors_to_spin8_gguf(demo_in, out_gguf, mode=mode, triality_enabled=triality)
                self._send_json(dataclasses.asdict(summary))
                return

            if parsed.path == "/api/upload":
                fname = Path(qs.get("filename", ["model.safetensors"])[0]).name
                mode = qs.get("mode", ["nvfp4"])[0]
                triality = qs.get("triality", ["1"])[0] == "1"
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                with tempfile.TemporaryDirectory() as td:
                    tmp_in = Path(td) / fname
                    tmp_in.write_bytes(body)
                    out_gguf = OUT_DIR / f"{tmp_in.stem}-spin8-{mode}.gguf"
                    summary = quantize_safetensors_to_spin8_gguf(tmp_in, out_gguf, mode=mode, triality_enabled=triality)
                self._send_json(dataclasses.asdict(summary))
                return

            if parsed.path == "/api/quantize-path":
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                in_path = Path(req["path"])
                if not in_path.is_file():
                    self._send_json({"error": f"File not found: {in_path}"}, HTTPStatus.BAD_REQUEST)
                    return
                mode = req.get("mode", "nvfp4")
                triality = bool(req.get("triality", True))
                out_gguf = OUT_DIR / f"{in_path.stem}-spin8-{mode}.gguf"
                summary = quantize_safetensors_to_spin8_gguf(in_path, out_gguf, mode=mode, triality_enabled=triality)
                self._send_json(dataclasses.asdict(summary))
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            LOGGER.exception("Quantization request failed")
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    parser = argparse.ArgumentParser(description="SO(8)T Spin(8) Safetensors Quantizer App")
    parser.add_argument("--input", type=Path, help="Input .safetensors path (CLI mode)")
    parser.add_argument("--output", type=Path, help="Output .gguf path (CLI mode)")
    parser.add_argument("--mode", choices=["f16", "nvfp4"], default="nvfp4")
    parser.add_argument("--no-triality", action="store_true")
    parser.add_argument("--serve", action="store_true", help="Launch local drag-and-drop Web UI")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.serve:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Spin8Handler)
        url = f"http://127.0.0.1:{args.port}/"
        LOGGER.info("SO(8)T Spin(8) Quantizer Web App running at %s", url)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            LOGGER.info("Shutting down server")
        return

    if not args.input:
        demo_in = OUT_DIR / "demo_input.safetensors"
        create_demo_safetensors(demo_in)
        args.input = demo_in
    out_path = args.output or (OUT_DIR / f"{args.input.stem}-spin8-{args.mode}.gguf")
    quantize_safetensors_to_spin8_gguf(
        args.input,
        out_path,
        mode=args.mode,
        triality_enabled=not args.no_triality,
    )


if __name__ == "__main__":
    main()
