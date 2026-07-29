#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/assets/audio"
mkdir -p "$OUT"
if command -v espeak-ng >/dev/null 2>&1; then
  TTS=espeak-ng
elif command -v espeak >/dev/null 2>&1; then
  TTS=espeak
else
  echo "未找到 espeak-ng 或 espeak。请先运行 install_dependencies.sh。" >&2
  exit 1
fi
"$TTS" -v zh -s 145 -p 45 -a 165 -w "$OUT/fire_call.wav" "检测到火灾，附近有没有人？"
"$TTS" -v zh -s 145 -p 45 -a 165 -w "$OUT/rescue_call.wav" "请跟随巡检小车，前往安全位置。"
"$TTS" -v zh -s 145 -p 45 -a 165 -w "$OUT/arrival_safe.wav" "已经到达安全位置。"
printf '已生成三段离线机械语音：%s\n' "$OUT"
