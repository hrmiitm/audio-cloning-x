# AGENTS.md

Guide for coding agents working in this repo: how to run things, where the code is, and what
was measured. Users start from [README.md](README.md); the upstream research README is
[README.backup.md](README.backup.md).

## Environment

- Python 3.10 in `.venv`, managed with uv. There is no `pyproject.toml`, so dependencies come
  from `requirements.txt`. Run everything as `uv run python -m ...` from the repo root.
- Target machine: RTX 4050 6 GB, 15 GB RAM with zram swap that is often half full, Fedora with
  PipeWire. **System RAM is the tight resource, not VRAM.**
- External tools: `ffmpeg`/`ffprobe` (decoding uploads, muxing video), and `pactl`/`parec`/`pacat`
  (virtual mic).
- Weights:
  - `ckpts/xvc.pt` is 4.7 GB: `generator` + `ema_generator` (2.25 GB each) + `discriminator`.
  - `pretrained/speech_eres2net_sv_en_voxceleb_16k/` is the speaker encoder.
  - The GLM-4 voice tokenizer is pulled from the Hugging Face cache.

## Commands

```bash
uv venv --python 3.10 && uv pip install -r requirements.txt          # install
uv run python -m webapp [--port 7860] [--threads 2]                    # web UI, http://127.0.0.1:7860
uv run python -m bins.infer_single --config configs/xvc.yaml --ckpt ckpts/xvc.pt --device 0 \
  --source_wav_path SRC.wav --target_wav_path TGT.wav --save_dir outputs/x --current 0   # offline file, any length
#   explicit streaming: --current 480 --chunk 2400 --future 160 --smooth 80
scripts/virtual_mic.sh start TGT.wav [--current 480 --smooth 80] | stop | status | logs   # CLI live mic
```

Run the offline stitching checks with `uv run python -m unittest discover -s tests`. To verify
model changes, run a real conversion and listen to it or compare it numerically against a
previous output, for example with `np.abs(a-b).max()`.

## Layout

| Path | What it is |
|---|---|
| `models/codec/sac/model.py` | `XVC` model. `load_from_checkpoint` was changed to save RAM (see below). |
| `bins/infer_utils.py` | `load_xvc`, `run_offline`, `run_streaming`, `run_stream_chunk_forward` (upstream code). |
| `bins/infer_single.py` | CLI for converting a single file in offline or streaming mode. |
| `bins/file_inference.py` | Offline file rendering shared by the CLI and web app. |
| `bins/live_engine.py` | Real-time engine (`LiveEngine`), chunked file conversion (`stream_convert_array`), presets. |
| `bins/virtual_mic.py` | CLI live mic, started by `scripts/virtual_mic.sh`. |
| `scripts/virtual_mic.sh` | Creates the `xvc_out` null sink and the `xvc_mic` remap source, runs the CLI mic under nohup; state in `$XDG_RUNTIME_DIR/xvc-virtual-mic/`. |
| `webapp/server.py` | Standard-library HTTP server. One `Backend` holds the model and handles files and live mode. |
| `webapp/static/` | `index.html`, `style.css`, `app.js`: plain JavaScript with no build step. |
| `outputs/webapp/{voices,sources,results,recordings}` | Web app data: wav files with `.json` sidecars (gitignored). |

## Rules that matter

- **Load the model once per process.** A second copy on a 6 GB GPU runs out of memory. The web
  app and the CLI virtual mic refuse to run together: they check each other's PID files in
  `$XDG_RUNTIME_DIR/xvc-virtual-mic/` (`pid` and `webapp.pid`).
- **Checkpoint loading:** `load_from_checkpoint` moves the model to the GPU first, then loads the
  checkpoint with `torch.load(mmap=True)` and frees the CPU copies. Peak RAM went from 7.6 GB to
  4.5 GB, with identical output. Don't go back to a plain `torch.load`.
- **The semantic encoder supports up to 30 s per pass.** The checkpoint has 1,500 positions at
  50 frames per second. Offline files that fit use one pass. Longer files, including multi-minute
  videos, use `convert_offline_array`. Web Auto uses Offline while the live mic is off and
  Streaming while it is running.
- **Jarring syllables in file conversions.** The streaming file preset crossfades separate
  predictions every 480 ms. When the 80 ms blend lands mid-syllable, waveform cancellation can
  cause brief dips. In one 226 s video across three target voices, speech at those joins was
  typically 0.9–1.3 dB quieter than speech outside the joins. Re-rendering with the offline
  approach reduced that dip to below 0.2 dB. The fix searches for quiet cuts 16–20 s apart,
  keeps up to 1.6 s of context on each side, and crossfades one 80 ms hop around each cut. This
  keeps long-file model windows at or below 23.2 s. Keep model windows hop-aligned and trim only
  the final padding so audio timing stays intact.
- **Target references:** voice similarity stops improving after about 20 s. Live compute per
  chunk grows with reference length (160 s gives 401 ms per 320 ms step, too slow), so the web
  app and CLI cap references at 30 s.
- **GPU sharing:** the GPU lock (`Backend.gpu`) is taken **per chunk**, so a long file
  conversion interleaves with live chunks instead of blocking them.
- **Keep the desktop responsive:** `torch.set_num_threads(2)`, and the CLI runs under `nice -n 5`.
- **Equivalence:** `stream_convert_array` and `LiveEngine` mirror `run_streaming`'s windowing.
  Measured against `run_streaming` the max difference is 2e-4, which is float noise. Keep them
  in sync if the streaming logic changes.
- **Audio devices:** creating them must not change the user's default sink or source (the code
  saves and restores both). Input-device lists exclude `*.monitor` and `xvc_*`, which prevents
  feedback loops.

## Measured on the RTX 4050 (23 s source)

| Mode | Settings | Time / per chunk | GPU | RAM |
|---|---|---|---|---|
| Offline | `--current 0` | 1.0–1.5 s total | 3.1–4.2 GB | 2.6 GB (4.5 GB peak while loading) |
| Streaming file | 2400/480/160/80 | ~5 s total | 2.5 GB | 2.5 GB |
| Live, low latency (default) | 2400/320/0/40, prebuffer 150 | 35–90 ms per 320 ms step, ~0.5 s delay | 2.9 GB | 2.6 GB |
| Live, smoother | 2400/480/0/80 | ~90 ms per 480 ms step, ~0.7 s delay | 2.9 GB | 2.6 GB |

Settings are chunk/current/future/smooth, in ms.

Quality, scored as speaker similarity to the target plus how well the source's speech pattern
is kept: offline default is best, giving 0.835 and 0.90. `--ema_load` and
`--mask_target_condition` gave no improvement. Streaming keeps slightly less of the source
(0.85–0.86).
