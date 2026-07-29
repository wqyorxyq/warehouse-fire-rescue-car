#!/usr/bin/env bash
set -euo pipefail
sudo apt-get update
sudo apt-get install -y python3-opencv python3-numpy python3-serial alsa-utils
# The release already contains pre-generated WAV files. eSpeak NG is installed
# only so the fixed mechanical prompts can be regenerated offline when needed.
sudo apt-get install -y espeak-ng espeak-ng-data 2>/dev/null || sudo apt-get install -y espeak
# Raspberry Pi OS Bookworm with a CSI camera normally already has picamera2.
# Install it when available; failure is not fatal for a USB camera.
sudo apt-get install -y python3-picamera2 2>/dev/null || true
printf '\n依赖安装完成。可选重新生成机械语音：./tools/generate_tts_audio.sh\n下一步：python3 self_check.py\n'
