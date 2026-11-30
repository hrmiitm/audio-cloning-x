"""X-VC Studio: local web UI for file conversion and the live virtual mic.

One process holds one copy of the model (~2.6 GB RAM, ~2.5-3.1 GB GPU) and shares it
between file conversion and live mode. Standard library HTTP server, no extra deps;
ffmpeg decodes uploads (any audio or video), PipeWire/PulseAudio tools drive the mic.

    uv run python -m webapp            # http://127.0.0.1:7860
"""
import argparse
import atexit
import gc
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DATA = ROOT / "outputs" / "webapp"
VOICES, SOURCES, RESULTS, RECORDINGS, TMP = (DATA / d for d in ("voices", "sources", "results", "recordings", "tmp"))
STATE_DIR = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "xvc-virtual-mic"
SR = 16000
REF_SECONDS = 30.0          # longer references don't improve similarity and slow live chunks
MAX_UPLOAD = 1024 ** 3      # 1 GiB
SINK, MIC = "xvc_out", "xvc_mic"
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}

for d in (VOICES, SOURCES, RESULTS, RECORDINGS, TMP):
    d.mkdir(parents=True, exist_ok=True)


def slug(name, default="audio"):
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(name).stem).strip("-")[:40]
    return s or default


def sh(*cmd, check=True):
    return subprocess.run(cmd, capture_output=True, text=True, check=check).stdout.strip()


def decode_to_wav(src: Path, dst: Path):
    """Any audio/video -> 16 kHz mono wav."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                        "-vn", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not dst.exists():
        raise ValueError(f"could not read audio from this file: {r.stderr.strip()[-200:]}")
    info = sf.info(str(dst))
    if info.frames < SR * 0.5:
        dst.unlink(missing_ok=True)
        raise ValueError("audio is shorter than 0.5 s")
    return info.frames / SR


def has_video(path: Path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_type", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return "video" in r.stdout


def pid_alive(pidfile: Path):
    try:
        os.kill(int(pidfile.read_text().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def file_entry(path: Path, kind):
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    try:
        dur = sf.info(str(path)).duration if path.suffix == ".wav" else meta.get("duration", 0)
    except RuntimeError:
        dur = 0
    rel = path.relative_to(ROOT).as_posix()
    return dict(id=rel, name=meta.get("name", path.stem), kind=kind, duration=round(dur, 2),
                url="/files/" + rel, mtime=path.stat().st_mtime, **{k: v for k, v in meta.items() if k != "name"})


class Backend:
    def __init__(self, config, ckpt, device, threads):
        self.config, self.ckpt, self.device_id = config, ckpt, device
        self.threads = threads
        self.gpu = threading.Lock()
        self.state_lock = threading.Lock()
        self.status, self.error = "loading", None
        self.cond_cache = OrderedDict()
        self.live, self.live_info, self.modules, self.monitor_module = None, None, [], None
        self.jobs = {}
        threading.Thread(target=self._load, daemon=True).start()

    # ---------------- model ----------------
    def _load(self):
        try:
            import torch
            torch.set_num_threads(self.threads)
            from bins.infer_utils import load_xvc
            self.torch = torch
            self.cfg, self.model, self.dev = load_xvc(self.config, self.ckpt, self.device_id, False)
            gc.collect()
            self.status = "ready"
            print("[webapp] model ready", flush=True)
        except Exception as e:
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()

    def require_ready(self):
        if self.status != "ready":
            raise ValueError("model is still loading" if self.status == "loading" else f"model failed: {self.error}")

    def wav_tensor(self, path):
        from models.codec.sac.utils import process_audio
        w = process_audio(str(path), self.cfg, 1280)
        return self.torch.from_numpy(w).float().view(1, 1, -1).to(self.dev)

    def conditions(self, voice_path: Path):
        """(target_wav, speaker_condition, frame_condition), cached for the last few voices."""
        key = (str(voice_path), voice_path.stat().st_mtime)
        if key in self.cond_cache:
            self.cond_cache.move_to_end(key)
            return self.cond_cache[key]
        from bins.infer_utils import precompute_conditions
        tgt = self.wav_tensor(voice_path)[..., : int(REF_SECONDS * SR)]
        with self.gpu:
            spk, frm = precompute_conditions(self.model, tgt, tgt)
        self.cond_cache[key] = (tgt, spk, frm)
        while len(self.cond_cache) > 3:
            self.cond_cache.popitem(last=False)
        return self.cond_cache[key]

    def window_converter(self, spk, frm):
        from bins.infer_utils import run_stream_chunk_forward
        torch = self.torch

        def convert(window):
            x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32)).to(self.dev).view(1, 1, -1)
            with self.gpu, torch.inference_mode():
                y = run_stream_chunk_forward(self.model, x, spk, frm)
                return y[0, 0].float().cpu().numpy()
        return convert

    # ---------------- files ----------------
    def voices(self):
        out = []
        for p in sorted(ROOT.glob("*.wav")) + sorted((ROOT / "examples").glob("*.wav")):
            out.append(dict(file_entry(p, "preset"), name=p.stem if p.parent == ROOT else f"examples/{p.stem}"))
        out += sorted((file_entry(p, "uploaded") for p in VOICES.glob("*.wav")), key=lambda e: -e["mtime"])
        return out

    def resolve(self, rel, allowed):
        p = (ROOT / rel).resolve()
        if p.suffix != ".wav" or not p.exists() or not any(p.parent == a.resolve() for a in allowed):
            raise ValueError(f"unknown file: {rel}")
        return p

    def voice_path(self, rel):
        return self.resolve(rel, [ROOT, ROOT / "examples", VOICES])

    def save_upload(self, kind, name, rfile, length):
        if length <= 0 or length > MAX_UPLOAD:
            raise ValueError("empty or too large upload")
        ext = Path(name).suffix.lower() or ".bin"
        raw = TMP / f"{uuid.uuid4().hex}{ext}"
        with open(raw, "wb") as f:
            left = length
            while left > 0:
                chunk = rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        try:
            base = f"{slug(name)}-{uuid.uuid4().hex[:6]}"
            dest_dir = VOICES if kind == "voice" else SOURCES
            wav = dest_dir / f"{base}.wav"
            dur = decode_to_wav(raw, wav)
            meta = dict(name=Path(name).stem, original=name)
            if kind == "source" and ext in VIDEO_EXT and has_video(raw):
                video = SOURCES / f"{base}.video{ext}"
                shutil.move(raw, video)
                meta["video"] = video.name
            if kind == "voice" and dur > REF_SECONDS:
                meta["note"] = f"only the first {int(REF_SECONDS)} s are used"
            wav.with_suffix(".json").write_text(json.dumps(meta))
            return file_entry(wav, kind)
        finally:
            raw.unlink(missing_ok=True)

    def listing(self, folder, kind):
        return sorted((file_entry(p, kind) for p in folder.glob("*.wav")), key=lambda e: -e["mtime"])

    def delete(self, rel):
        p = self.resolve(rel, [VOICES, SOURCES, RESULTS, RECORDINGS])
        meta = p.with_suffix(".json")
        if meta.exists():
            m = json.loads(meta.read_text())
            for k in ("video", "video_out"):
                if m.get(k):
                    (p.parent / m[k]).unlink(missing_ok=True)
            meta.unlink()
        p.unlink()

    # ---------------- conversion ----------------
    def start_convert(self, source_rel, voice_rel, mode):
        self.require_ready()
        src, voice = self.resolve(source_rel, [SOURCES, RECORDINGS]), self.voice_path(voice_rel)
        job = uuid.uuid4().hex[:10]
        self.jobs[job] = dict(state="running", progress=0.0)
        threading.Thread(target=self._convert, args=(job, src, voice, mode), daemon=True).start()
        return job

    def _convert(self, job, src, voice, mode):
        from bins.infer_utils import run_offline
        from bins.live_engine import FILE_STREAM_SETTINGS, OFFLINE_MAX_SECONDS, LiveParams, stream_convert_array
        torch = self.torch
        try:
            t0 = time.time()
            tgt, spk, frm = self.conditions(voice)
            dur = sf.info(str(src)).frames / SR
            if mode == "auto":
                mode = "offline" if dur <= OFFLINE_MAX_SECONDS and not (self.live and self.live.running()) else "stream"
            if mode == "offline" and dur > OFFLINE_MAX_SECONDS:
                raise ValueError(f"offline mode supports up to {int(OFFLINE_MAX_SECONDS)} s; use auto or streaming")
            if mode == "offline":
                src_t = self.wav_tensor(src)
                with self.gpu, torch.inference_mode():
                    y = run_offline(self.model, src_t, tgt, tgt)[0, 0].float().cpu().numpy()
                del src_t
            else:
                from models.codec.sac.utils import process_audio
                wav = process_audio(str(src), self.cfg, 1280)
                y = stream_convert_array(self.window_converter(spk, frm), wav, LiveParams(**FILE_STREAM_SETTINGS),
                                         progress=lambda f: self.jobs[job].update(progress=f))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            src_meta_p = src.with_suffix(".json")
            src_meta = json.loads(src_meta_p.read_text()) if src_meta_p.exists() else {}
            src_name, voice_name = src_meta.get("name", src.stem), file_entry(voice, "voice")["name"]
            out = RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug(voice_name)}_{slug(src_name)}.wav"
            sf.write(str(out), np.clip(y, -1, 1), SR)
            meta = dict(name=f"{src_name} → {voice_name}", mode=mode, seconds=round(time.time() - t0, 1))
            if src_meta.get("video"):
                vid_in = src.parent / src_meta["video"]
                vid_out = out.with_suffix(".mp4")
                r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(vid_in), "-i", str(out),
                                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                                    "-shortest", str(vid_out)], capture_output=True, text=True)
                if r.returncode != 0:  # source codec not mp4-compatible: re-encode video
                    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(vid_in), "-i", str(out),
                                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
                                    "-c:a", "aac", "-shortest", str(vid_out)], capture_output=True)
                if vid_out.exists():
                    meta["video_out"] = vid_out.name
                    meta["video_url"] = "/files/" + vid_out.relative_to(ROOT).as_posix()
            out.with_suffix(".json").write_text(json.dumps(meta))
            self.jobs[job] = dict(state="done", progress=1.0, result=file_entry(out, "result"))
        except Exception as e:
            traceback.print_exc()
            self.jobs[job] = dict(state="error", error=str(e))

    # ---------------- live virtual mic ----------------
    def input_devices(self):
        try:
            srcs = json.loads(sh("pactl", "-f", "json", "list", "sources"))
            default = sh("pactl", "get-default-source")
        except Exception:
            return [], None
        devs = [dict(name=s["name"], label=s.get("description", s["name"])) for s in srcs
                if not s["name"].endswith(".monitor") and not s["name"].startswith("xvc_")]
        return devs, default if any(d["name"] == default for d in devs) else (devs[0]["name"] if devs else None)

    def cli_running(self):
        return pid_alive(STATE_DIR / "pid")

    def _create_devices(self):
        if self.cli_running():
            raise ValueError("the CLI virtual mic is running (scripts/virtual_mic.sh); stop it first")
        sinks = sh("pactl", "list", "short", "sinks", check=False)
        if re.search(rf"\b{SINK}\b", sinks):  # stale device left by a crash
            for line in sh("pactl", "list", "short", "modules", check=False).splitlines():
                if f"sink_name={SINK}" in line or f"source_name={MIC}" in line:
                    sh("pactl", "unload-module", line.split()[0], check=False)
        def_sink, def_src = sh("pactl", "get-default-sink"), sh("pactl", "get-default-source")
        self.modules = [
            sh("pactl", "load-module", "module-null-sink", f"sink_name={SINK}", "rate=16000", "channels=1",
               "channel_map=mono", "sink_properties=device.description=XVC_Output_internal"),
            sh("pactl", "load-module", "module-remap-source", f"master={SINK}.monitor", f"source_name={MIC}",
               "source_properties=device.description=XVC_Virtual_Mic"),
        ]
        sh("pactl", "set-default-sink", def_sink, check=False)
        sh("pactl", "set-default-source", def_src, check=False)

    def _remove_devices(self):
        for m in [self.monitor_module] + self.modules[::-1]:
            if m:
                sh("pactl", "unload-module", m, check=False)
        self.modules, self.monitor_module = [], None

    def live_start(self, voice_rel, input_device, preset):
        from bins.live_engine import LIVE_PRESETS, LiveEngine, LiveParams
        self.require_ready()
        with self.state_lock:
            if self.live and self.live.running():
                raise ValueError("live mic is already on")
            devs, default = self.input_devices()
            input_device = input_device or default
            if input_device not in {d["name"] for d in devs}:
                raise ValueError("choose a real microphone")
            voice = self.voice_path(voice_rel)
            _, spk, frm = self.conditions(voice)
            params = LiveParams(**LIVE_PRESETS.get(preset, LIVE_PRESETS["low_latency"]))
            convert = self.window_converter(spk, frm)
            hist, cur, sm, fut = params.lengths()
            for _ in range(2):
                convert(np.zeros(hist + cur + sm + fut, np.float32))
            self._create_devices()
            try:
                self.live = LiveEngine(convert, input_device, SINK, params,
                                       highpass_hz=float(self.cfg.get("highpass_cutoff_freq", 40)),
                                       log=lambda m: print("[live]", m, flush=True))
                self.live.start()
            except Exception:
                self._remove_devices()
                raise
            self.live_info = dict(voice=voice_rel, voice_name=file_entry(voice, "voice")["name"], input=input_device, preset=preset,
                                  latency_ms=self.live.latency_ms, started=time.time())

    def live_stop(self):
        with self.state_lock:
            saved = None
            if self.live:
                if self.live.recording:
                    saved = self._save_recording()
                self.live.stop()
            self.live, self.live_info = None, None
            self._remove_devices()
            return saved

    def live_monitor(self, on):
        with self.state_lock:
            if on and not self.monitor_module:
                if not (self.live and self.live.running()):
                    raise ValueError("turn the live mic on first")
                self.monitor_module = sh("pactl", "load-module", "module-loopback", f"source={MIC}",
                                         f"sink={sh('pactl', 'get-default-sink')}", "latency_msec=60")
            elif not on and self.monitor_module:
                sh("pactl", "unload-module", self.monitor_module, check=False)
                self.monitor_module = None

    def live_record(self, on):
        if not (self.live and self.live.running()):
            raise ValueError("turn the live mic on first")
        if on:
            self.live.set_recording(True)
            self.live_info["rec_started"] = time.time()
            return None
        return self._save_recording()

    def _save_recording(self):
        inp, out = self.live.set_recording(False)
        self.live_info.pop("rec_started", None)
        if len(inp) < SR * 0.3:
            return []
        stamp, voice = time.strftime("%Y%m%d-%H%M%S"), slug(self.live_info["voice_name"])
        entries = []
        for tag, data, label in (("in", inp, "Live input (your mic)"), ("out", out, f"Live output → {self.live_info['voice_name']}")):
            p = RECORDINGS / f"{stamp}_{voice}_{tag}.wav"
            sf.write(str(p), data, SR)
            p.with_suffix(".json").write_text(json.dumps(dict(name=f"{label} · {time.strftime('%H:%M:%S')}")))
            entries.append(file_entry(p, "recording"))
        return entries

    def live_status(self):
        if not self.live:
            return dict(on=False, cli_running=self.cli_running())
        s = dict(self.live.stats)
        return dict(on=self.live.running(), error=self.live.error, monitor=bool(self.monitor_module),
                    recording=self.live.recording, budget_ms=self.live.p.current, **self.live_info, **s)

    def state(self):
        devs, default = self.input_devices()
        gpu = None
        if self.status == "ready" and self.torch.cuda.is_available():
            free, total = self.torch.cuda.mem_get_info()
            gpu = dict(used_gb=round((total - free) / 2**30, 1), total_gb=round(total / 2**30, 1))
        try:
            import psutil
            rss = round(psutil.Process().memory_info().rss / 2**30, 1)
        except Exception:
            rss = None
        return dict(model=self.status, error=self.error, gpu=gpu, ram_gb=rss,
                    voices=self.voices(), sources=self.listing(SOURCES, "source"),
                    results=self.listing(RESULTS, "result"), recordings=self.listing(RECORDINGS, "recording"),
                    inputs=devs, default_input=default, live=self.live_status())

    def shutdown(self):
        try:
            self.live_stop()
        except Exception:
            pass
        (STATE_DIR / "webapp.pid").unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    backend: Backend = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if not self.path.startswith(("/api/state", "/api/live/status", "/api/job")):
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def send_file(self, path: Path, download=False):
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else end
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        u = urlparse(self.path)
        b = self.backend
        try:
            if u.path in ("/", "/index.html"):
                return self.send_file(STATIC / "index.html")
            if u.path.startswith("/static/"):
                p = (STATIC / u.path[len("/static/"):]).resolve()
                if p.parent == STATIC.resolve() and p.exists():
                    return self.send_file(p)
            if u.path.startswith("/files/"):
                rel = unquote(u.path[len("/files/"):])
                p = (ROOT / rel).resolve()
                allowed = [ROOT, ROOT / "examples", VOICES, SOURCES, RESULTS, RECORDINGS]
                if p.exists() and p.suffix in (".wav", ".mp4") and any(p.parent == a.resolve() for a in allowed):
                    return self.send_file(p, download="download" in parse_qs(u.query))
            if u.path == "/api/state":
                return self.send_json(b.state())
            if u.path == "/api/live/status":
                return self.send_json(b.live_status())
            if u.path == "/api/job":
                return self.send_json(b.jobs.get(parse_qs(u.query).get("id", [""])[0], dict(state="missing")))
            self.send_json(dict(error="not found"), 404)
        except Exception as e:
            traceback.print_exc()
            self.send_json(dict(error=str(e)), 500)

    def do_POST(self):
        u = urlparse(self.path)
        b = self.backend
        try:
            if u.path == "/api/upload":
                q = parse_qs(u.query)
                kind = q.get("kind", ["source"])[0]
                if kind not in ("voice", "source"):
                    raise ValueError("bad kind")
                entry = b.save_upload(kind, q.get("name", ["upload.wav"])[0], self.rfile,
                                      int(self.headers.get("Content-Length") or 0))
                return self.send_json(entry)
            body = self.read_json()
            if u.path == "/api/convert":
                return self.send_json(dict(job=b.start_convert(body["source"], body["voice"], body.get("mode", "auto"))))
            if u.path == "/api/delete":
                b.delete(body["id"])
                return self.send_json(dict(ok=True))
            if u.path == "/api/live/start":
                b.live_start(body["voice"], body.get("input"), body.get("preset", "low_latency"))
                return self.send_json(b.live_status())
            if u.path == "/api/live/stop":
                return self.send_json(dict(saved=b.live_stop() or []))
            if u.path == "/api/live/monitor":
                b.live_monitor(bool(body.get("on")))
                return self.send_json(b.live_status())
            if u.path == "/api/live/record":
                return self.send_json(dict(saved=b.live_record(bool(body.get("on"))) or []))
            self.send_json(dict(error="not found"), 404)
        except (ValueError, KeyError) as e:
            self.send_json(dict(error=str(e).strip("'")), 400)
        except Exception as e:
            traceback.print_exc()
            self.send_json(dict(error=f"{type(e).__name__}: {e}"), 500)


def main():
    ap = argparse.ArgumentParser(description="X-VC Studio web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--config", default="configs/xvc.yaml")
    ap.add_argument("--ckpt", default="ckpts/xvc.pt")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads (keeps the desktop responsive)")
    a = ap.parse_args()
    os.chdir(ROOT)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if pid_alive(STATE_DIR / "webapp.pid"):
        raise SystemExit(f"web app already running (pid {(STATE_DIR / 'webapp.pid').read_text().strip()})")
    (STATE_DIR / "webapp.pid").write_text(str(os.getpid()))

    backend = Backend(a.config, a.ckpt, a.device, a.threads)
    Handler.backend = backend
    atexit.register(backend.shutdown)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True

    def stop(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"[webapp] X-VC Studio on http://{a.host}:{a.port}  (model loading in background)", flush=True)
    srv.serve_forever()
    backend.shutdown()


if __name__ == "__main__":
    main()
