#!/bin/bash
# Live x-vc voice changer exposed as a virtual microphone ("XVC_Virtual_Mic").
#
#   scripts/virtual_mic.sh start [target.wav] [extra bins.virtual_mic args...]
#   scripts/virtual_mic.sh stop | status | logs
#
# Then pick "XVC_Virtual_Mic" as the microphone in Google Meet / Zoom / Discord.
# Env overrides: INPUT_DEVICE (real mic source name), CUDA_DEVICE (default 0).

set -euo pipefail
cd "$(dirname "$0")/.."

STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/xvc-virtual-mic"
LOG="$STATE_DIR/virtual_mic.log"
SINK=xvc_out
MIC=xvc_mic
mkdir -p "$STATE_DIR"

is_running() { [[ -f "$STATE_DIR/pid" ]] && kill -0 "$(cat "$STATE_DIR/pid")" 2>/dev/null; }

unload_devices() {
  for f in "$STATE_DIR/mod_mic" "$STATE_DIR/mod_sink"; do
    [[ -f "$f" ]] && pactl unload-module "$(cat "$f")" 2>/dev/null || true
    rm -f "$f"
  done
}

start() {
  if is_running; then echo "already running (pid $(cat "$STATE_DIR/pid"))"; exit 0; fi
  if [[ -f "$STATE_DIR/webapp.pid" ]] && kill -0 "$(cat "$STATE_DIR/webapp.pid")" 2>/dev/null; then
    echo "the web app is running and already holds the model; use its Live mic tab instead"; exit 1
  fi
  [[ -n "${1:-}" ]] || { echo "usage: $0 start TARGET.wav [options]"; exit 1; }
  local target="$1"; shift
  [[ -f "$target" ]] || { echo "target wav not found: $target"; exit 1; }

  local def_sink def_src input
  def_sink=$(pactl get-default-sink)
  def_src=$(pactl get-default-source)
  input="${INPUT_DEVICE:-$def_src}"
  if [[ "$input" == "$MIC" || "$input" == *.monitor ]]; then
    echo "input '$input' is not a real mic; set INPUT_DEVICE (see: pactl list short sources)"; exit 1
  fi

  unload_devices
  pactl load-module module-null-sink sink_name=$SINK rate=16000 channels=1 channel_map=mono \
    sink_properties=device.description=XVC_Output_internal > "$STATE_DIR/mod_sink"
  pactl load-module module-remap-source master=$SINK.monitor source_name=$MIC \
    source_properties=device.description=XVC_Virtual_Mic > "$STATE_DIR/mod_mic"
  # creating devices must not change what you hear or which mic is default
  pactl set-default-sink "$def_sink"; pactl set-default-source "$def_src"

  echo "real mic : $input"
  echo "target   : $target"
  nohup nice -n 5 "${PYTHON:-.venv/bin/python}" -m bins.virtual_mic \
    --device "${CUDA_DEVICE:-0}" --target_wav_path "$target" \
    --input_device "$input" --output_sink $SINK "$@" > "$LOG" 2>&1 &
  echo $! > "$STATE_DIR/pid"

  echo -n "loading model"
  for _ in $(seq 1 180); do
    if grep -q '^READY' "$LOG" 2>/dev/null; then
      echo; grep '^READY' "$LOG"
      echo "Select \"XVC_Virtual_Mic\" as the microphone in Meet. Stop with: $0 stop"
      return 0
    fi
    if ! is_running; then echo; echo "failed to start:"; tail -20 "$LOG"; unload_devices; exit 1; fi
    echo -n "."; sleep 1
  done
  echo; echo "still loading, check: $0 logs"
}

stop() {
  if is_running; then
    local pid; pid=$(cat "$STATE_DIR/pid")
    kill "$pid"; for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$STATE_DIR/pid"
  unload_devices
  echo "stopped, virtual mic removed"
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  status) if is_running; then echo "running (pid $(cat "$STATE_DIR/pid"))"; tail -3 "$LOG"; else echo "not running"; fi ;;
  logs) tail -f "$LOG" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
