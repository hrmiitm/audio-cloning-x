"""Real-time x-vc voice conversion into a virtual microphone (CLI).

Normally started via `scripts/virtual_mic.sh start`, which creates the PipeWire devices.
The web app (`python -m webapp`) has the same live mode built in; run only one of them.
"""
import argparse
import signal
import sys
import threading

import numpy as np
import torch

from bins.infer_utils import load_pair_as_tensors, load_xvc, precompute_conditions, run_stream_chunk_forward
from bins.live_engine import LiveEngine, LiveParams


def parse_args():
    p = argparse.ArgumentParser(description="x-vc live virtual microphone")
    p.add_argument("--config", default="configs/xvc.yaml")
    p.add_argument("--ckpt", default="ckpts/xvc.pt")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--target_wav_path", required=True, help="reference voice to convert into")
    p.add_argument("--input_device", required=True, help="PulseAudio source name of the real mic")
    p.add_argument("--output_sink", default="xvc_out", help="null sink feeding the virtual mic")
    p.add_argument("--chunk", type=int, default=2400, help="model window in ms (history + current + smooth + future)")
    p.add_argument("--current", type=int, default=320, help="new audio emitted per step, ms")
    p.add_argument("--future", type=int, default=0, help="lookahead ms (adds latency)")
    p.add_argument("--smooth", type=int, default=40, help="crossfade between chunks, ms (adds latency)")
    p.add_argument("--prebuffer", type=int, default=150, help="output safety buffer ms (absorbs compute jitter)")
    p.add_argument("--gate_db", type=float, default=-55.0, help="output silence when input is quieter (dBFS); -120 disables")
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads (keeps the desktop responsive)")
    p.add_argument("--ref_seconds", type=float, default=30.0, help="use at most this much of the reference (longer = slower chunks)")
    p.add_argument("--ema_load", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    torch.set_num_threads(a.threads)
    params = LiveParams(a.chunk, a.current, a.future, a.smooth, a.prebuffer, a.gate_db)
    try:
        hist, cur, sm, fut = params.lengths()
    except ValueError as e:
        sys.exit(str(e))

    cfg, model, dev = load_xvc(a.config, a.ckpt, a.device, a.ema_load)
    _, tgt, _ = load_pair_as_tensors(a.target_wav_path, a.target_wav_path, cfg, dev, 1280, False)
    tgt = tgt[..., : int(a.ref_seconds * 16000)]
    spk, frm = precompute_conditions(model, tgt, tgt)
    del tgt

    def convert(window):
        x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32)).to(dev).view(1, 1, -1)
        with torch.inference_mode():
            y = run_stream_chunk_forward(model, x, spk, frm)
        return y[0, 0].float().cpu().numpy()

    for _ in range(3):  # warm up CUDA kernels so the first real chunks are on time
        convert(np.zeros(hist + cur + sm + fut, np.float32))

    engine = LiveEngine(convert, a.input_device, a.output_sink, params,
                        highpass_hz=float(cfg.get("highpass_cutoff_freq", 40)),
                        log=lambda m: print(m, flush=True))
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    engine.start()
    print(f"READY input={a.input_device} target={a.target_wav_path} chunk={a.chunk} current={a.current} "
          f"smooth={a.smooth} future={a.future} -> algorithmic latency ~{engine.latency_ms} ms", flush=True)

    while not done.wait(30):
        if not engine.running():
            print(f"engine stopped: {engine.error}", flush=True)
            break
        s = engine.stats
        print(f"chunks={s['chunks']} compute avg={s['avg_ms']:.0f}ms p95={s['p95_ms']:.0f}ms "
              f"budget={a.current}ms backlog={s['backlog_ms']}ms skips={s['skips']}", flush=True)
    engine.stop()
    print("stopped", flush=True)


if __name__ == "__main__":
    main()
