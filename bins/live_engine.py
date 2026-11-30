"""Live / chunked x-vc conversion shared by bins.virtual_mic (CLI) and webapp (browser UI).

The chunk windowing mirrors bins.infer_utils.run_streaming exactly; the difference is that
audio arrives from PipeWire (`parec`) and leaves into a null sink (`pacat`) in real time.
"""
import math
import queue
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, lfilter_zi

SR = 16000

# Settings measured on an RTX 4050 6 GB (see AGENTS.md): compute ~60-100 ms per chunk.
LIVE_PRESETS = {
    "low_latency": dict(chunk=2400, current=320, future=0, smooth=40),   # ~0.5 s delay
    "smooth": dict(chunk=2400, current=480, future=0, smooth=80),        # ~0.7 s delay, fewer seams
}
FILE_STREAM_SETTINGS = dict(chunk=2400, current=480, future=160, smooth=80)  # best streaming quality for files
OFFLINE_MAX_SECONDS = 30.0  # offline mode fails on longer sources (semantic encoder window)


@dataclass
class LiveParams:
    chunk: int = 2400
    current: int = 320
    future: int = 0
    smooth: int = 40
    prebuffer: int = 150
    gate_db: float = -55.0

    def lengths(self):
        hist = self.chunk - self.current - self.smooth - self.future
        if hist < 0:
            raise ValueError("chunk must be >= current + smooth + future")
        ms = lambda v: v * SR // 1000
        return ms(hist), ms(self.current), ms(self.smooth), ms(self.future)


class HighPass:
    """Stateful biquad high-pass, same coefficients as torchaudio.functional.highpass_biquad."""

    def __init__(self, sr, cutoff, q=0.707):
        w0 = 2 * math.pi * cutoff / sr
        alpha = math.sin(w0) / (2 * q)
        cos = math.cos(w0)
        b = np.array([(1 + cos) / 2, -(1 + cos), (1 + cos) / 2])
        a = np.array([1 + alpha, -2 * cos, 1 - alpha])
        self.b, self.a = b / a[0], a / a[0]
        self.zi = lfilter_zi(self.b, self.a) * 0.0

    def __call__(self, x):
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y


class AutoGain:
    """Streaming version of utils.audio.audio_volume_normalize (target 0.2, gain 0.1..10)."""

    def __init__(self, window_s=3.0, coeff=0.2):
        self.hist = np.zeros(0, dtype=np.float32)
        self.win = int(window_s * SR)
        self.coeff = coeff
        self.gain = 1.0

    def __call__(self, x):
        self.hist = np.concatenate([self.hist, np.abs(x)])[-self.win:]
        sig = self.hist[self.hist > 0.01]
        if sig.size > 10:
            sig = np.sort(sig)
            lo = int(0.9 * sig.size)
            vol = float(np.mean(sig[lo: max(int(0.99 * sig.size), lo + 1)]))
            want = float(np.clip(self.coeff / max(vol, 1e-4), 0.1, 10.0))
            self.gain += 0.2 * (want - self.gain)  # smooth so gain doesn't pump
        return np.clip(x * self.gain, -1.0, 1.0)


def db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -120.0


def stream_convert_array(convert_window, wav, params: LiveParams, progress=None):
    """Chunked conversion of a whole array, identical windowing to run_streaming.

    convert_window(window_np) -> output_np of the same length. It takes its own GPU lock,
    so a live session can interleave its chunks with a long file conversion.
    """
    hist, cur, sm, fut = params.lengths()
    n = len(wav)
    padded = np.concatenate([np.zeros(hist, np.float32), wav.astype(np.float32),
                             np.zeros(cur + sm + fut, np.float32)])
    fade_in = (0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, sm)))).astype(np.float32) if sm else None
    out, tail = [], None
    steps = (n + cur - 1) // cur
    for i in range(steps):
        y = convert_window(padded[i * cur: i * cur + hist + cur + sm + fut])
        piece = y[hist:hist + cur].copy()
        if sm:
            if tail is not None:
                piece[:sm] = tail * (1 - fade_in) + piece[:sm] * fade_in
            tail = y[hist + cur: hist + cur + sm]
        out.append(piece)
        if progress:
            progress((i + 1) / steps)
    return np.concatenate(out)[:n]


class LiveEngine:
    """Real mic -> x-vc -> null sink, in background threads."""

    def __init__(self, convert_window, input_device, output_sink, params: LiveParams,
                 highpass_hz=40.0, log=print):
        self.convert_window = convert_window
        self.input_device = input_device
        self.output_sink = output_sink
        self.p = params
        self.highpass_hz = highpass_hz
        self.log = log
        self._stop = threading.Event()
        self._rec_lock = threading.Lock()
        self._rec_in, self._rec_out, self.recording = [], [], False
        self.stats = dict(chunks=0, avg_ms=0.0, p95_ms=0.0, backlog_ms=0, in_db=-120.0, out_db=-120.0, skips=0)
        self.error = None
        self._procs = []
        self._thread = None

    @property
    def latency_ms(self):
        return self.p.current + self.p.smooth + self.p.future + self.p.prebuffer

    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        fmt = ["--rate=16000", "--channels=1", "--format=float32le", "--raw"]
        self.rec = subprocess.Popen(["parec", f"--device={self.input_device}", "--latency-msec=20",
                                     "--client-name=xvc-capture", *fmt], stdout=subprocess.PIPE)
        self.play = subprocess.Popen(["pacat", "--playback", f"--device={self.output_sink}",
                                      f"--latency-msec={self.p.prebuffer}", "--client-name=xvc-output", *fmt],
                                     stdin=subprocess.PIPE)
        self._procs = [self.rec, self.play]
        self._q = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        for p in self._procs:
            p.terminate()
        for p in self._procs:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()

    def set_recording(self, on):
        """Start/stop capturing mic input and converted output. Returns (input, output) on stop."""
        with self._rec_lock:
            if on:
                self._rec_in, self._rec_out, self.recording = [], [], True
                return None
            self.recording = False
            cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.float32)
            res = (cat(self._rec_in), cat(self._rec_out))
            self._rec_in, self._rec_out = [], []
            return res

    def _reader(self):
        blk = SR * 20 // 1000 * 4  # 20 ms of float32
        while not self._stop.is_set():
            data = self.rec.stdout.read(blk)
            if not data:
                break
            self._q.put(np.frombuffer(data, dtype=np.float32))

    def _loop(self):
        try:
            self._run()
        except Exception as e:  # surfaced via status()
            self.error = f"{type(e).__name__}: {e}"
            self.log(f"live engine error: {self.error}")

    def _run(self):
        hist, cur, sm, fut = self.p.lengths()
        win = hist + cur + sm + fut
        fade_in = (0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, sm)))).astype(np.float32) if sm else None
        tail = None
        hp, agc = HighPass(SR, self.highpass_hz), AutoGain()
        gate = 10 ** (self.p.gate_db / 20)
        self.play.stdin.write(np.zeros(SR * self.p.prebuffer // 1000, np.float32).tobytes())
        buf = np.zeros(hist, np.float32)  # history starts as silence, like run_streaming's left pad
        lat = []

        while not self._stop.is_set():
            try:
                x = self._q.get(timeout=0.5)
            except queue.Empty:
                if self.rec.poll() is not None:
                    raise RuntimeError("microphone capture stopped (parec exited)")
                continue
            if self.recording:
                with self._rec_lock:
                    self._rec_in.append(x.copy())
            self.stats["in_db"] = db(x)
            buf = np.concatenate([buf, agc(hp(x)).astype(np.float32)])

            if len(buf) - win > SR:  # >1 s behind (GPU busy): drop old audio instead of drifting
                self.stats["skips"] += 1
                buf = buf[-win:]

            while len(buf) >= win and not self._stop.is_set():
                window = buf[:win]
                t0 = time.time()
                if np.sqrt(np.mean(window[hist:hist + cur] ** 2)) < gate:
                    y_cur = np.zeros(cur, np.float32)
                    y_tail = np.zeros(sm, np.float32) if sm else None
                else:
                    y = self.convert_window(window)
                    y_cur = y[hist:hist + cur].copy()
                    y_tail = y[hist + cur:hist + cur + sm] if sm else None
                if sm and tail is not None:
                    y_cur[:sm] = tail * (1 - fade_in) + y_cur[:sm] * fade_in
                tail = y_tail
                y_cur = np.clip(y_cur, -1, 1).astype(np.float32)
                try:
                    self.play.stdin.write(y_cur.tobytes())
                    self.play.stdin.flush()
                except BrokenPipeError:
                    raise RuntimeError("virtual mic output stopped (pacat exited)")
                if self.recording:
                    with self._rec_lock:
                        self._rec_out.append(y_cur)
                lat.append((time.time() - t0) * 1000)
                lat = lat[-100:]
                self.stats.update(chunks=self.stats["chunks"] + 1, avg_ms=float(np.mean(lat)),
                                  p95_ms=float(np.percentile(lat, 95)), out_db=db(y_cur))
                buf = buf[cur:]
            self.stats["backlog_ms"] = max(0, len(buf) - win) * 1000 // SR
