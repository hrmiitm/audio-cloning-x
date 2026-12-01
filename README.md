# X-VC: voice conversion on your own computer

Make any recording, video or live mic sound like another person's voice, using
[X-VC](https://arxiv.org/abs/2604.12456). Runs locally on an NVIDIA GPU (6 GB is enough).
The original project README is kept in [README.backup.md](README.backup.md).

## 1. Install

Needs Linux with PipeWire, `ffmpeg`, and [uv](https://docs.astral.sh/uv/).

```bash
sudo dnf install ffmpeg pulseaudio-utils      # Ubuntu: sudo apt install ffmpeg pulseaudio-utils
uv venv --python 3.10
uv pip install -r requirements.txt
```

Download the models:

```bash
uv run hf download chenxie95/X-VC xvc.pt --local-dir ckpts
git clone https://www.modelscope.cn/iic/speech_eres2net_sv_en_voxceleb_16k.git pretrained/speech_eres2net_sv_en_voxceleb_16k
```

The Whisper tokenizer (`zai-org/glm-4-voice-tokenizer`) downloads by itself on the first run.

## 2. Web app (everything in one place)

```bash
uv run python -m webapp
```

Open <http://127.0.0.1:7860>. On the left, pick, upload or record the **target voice**. On the right:

- **Convert a file:** upload or record your audio (video works too and keeps its picture), press
  **Convert**, then play or download the result.
- **File modes.** **Auto** uses **Offline** when the live mic is off and **Streaming** when it is
  on. **Offline** handles long files and is the best choice for smooth speech.
- **Live mic:** turn it on, then choose **XVC_Virtual_Mic** as the microphone in Google Meet,
  Zoom or Discord. You can record the session and listen to the output (with headphones).

## 3. Convert a file from the command line

```bash
uv run python -m bins.infer_single --config configs/xvc.yaml --ckpt ckpts/xvc.pt --device 0 \
  --source_wav_path my_speech.wav --target_wav_path target_voice.wav \
  --save_dir outputs/my_test --current 0
```

The result is `outputs/my_test/target_voice_my_speech_offline.wav`.

- `--source_wav_path` is your speech (the words to keep).
- `--target_wav_path` is the voice to sound like.

`--current 0` uses offline conversion for both short and long files. To explicitly use
streaming, pass `--current 480 --chunk 2400 --future 160 --smooth 80`.

### Brief dips or jarring syllables in cloned audio

The file streaming preset joins separate model outputs every 480 ms. If an 80 ms crossfade lands
inside a word, the two versions of the syllable can partially cancel and briefly lower its volume.

Reconvert the original file using **Offline**, **Auto** with the live mic off, or `--current 0`
in the CLI. Offline runs one model pass for clips up to 30 s. For longer files it renders roughly
16–20 s sections with extra speech context and crossfades at the quietest nearby points. The
speech encoder limits each pass to 30 s, so a video several minutes long is processed in sections.
This keeps GPU memory bounded and preserves the original audio timing. Streaming uses short
windows to keep the live mic responsive.

## 4. Virtual mic from the command line

```bash
scripts/virtual_mic.sh start target_voice.wav   # runs in the background
scripts/virtual_mic.sh status
scripts/virtual_mic.sh stop
```

Then choose **XVC_Virtual_Mic** in your call app. Run either this or the web app, not both: each
one loads the model onto the GPU.

## Tips

- **Target voice:** 20–30 s of clean speech from one person, with no music or echo. Longer
  doesn't sound better, and it slows down the live mic.
- **Delay:** the live mic lags about 0.5 s behind you (0.7 s on the "Smoother" setting).
- **Memory:** about 2.6 GB of RAM and 2.5–3.1 GB of GPU memory.

## Credits

The model and the original training and inference code come from
[X-VC](https://github.com/Jerrister/X-VC) ([paper](https://arxiv.org/abs/2604.12456)); see
[LICENSE](LICENSE). This repo adds the web app ([webapp/](webapp/)), the real-time engine
([bins/live_engine.py](bins/live_engine.py)), the virtual mic
([scripts/virtual_mic.sh](scripts/virtual_mic.sh)) and lower-RAM checkpoint loading.
Only convert voices you have permission to use.
