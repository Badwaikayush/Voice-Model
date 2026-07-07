#!/bin/bash
# ==============================================================================
# setup_server.sh — Run this ONCE on your server (~/Desktop/Voice-model)
# Sets up folder structure + Python venv + dependencies for training a
# from-scratch VITS TTS model with Coqui TTS.
# ==============================================================================
set -e

ROOT_DIR="$HOME/Desktop/Voice-model"
cd "$ROOT_DIR"

echo "[Setup] Creating folder structure..."
mkdir -p dataset/raw_audio        # put your raw long-form audio file(s) here
mkdir -p dataset/wavs             # auto-generated: segmented, 22050Hz mono clips
mkdir -p dataset/transcripts      # put your raw transcript file(s) here (.txt)
mkdir -p training_output          # model checkpoints will be saved here
mkdir -p templates                # your existing Flask templates folder (already have this)

echo "[Setup] Creating Python virtual environment (.venv)..."
python3 -m venv .venv
source .venv/bin/activate

echo "[Setup] Upgrading pip..."
pip install --upgrade pip setuptools wheel

echo "[Setup] Installing PyTorch (CUDA build)..."
# Driver reports CUDA 13.2 -> use the latest stable CUDA 12.x wheel index,
# which is backward-compatible with newer drivers.
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

echo "[Setup] Installing Coqui TTS (VITS training framework)..."
pip install coqui-tts

echo "[Setup] Installing dataset-prep dependencies..."
pip install faster-whisper soundfile pydub

echo "[Setup] Verifying GPU visibility to PyTorch..."
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo ""
echo "============================================================"
echo " Setup complete. Folder structure:"
echo "   $ROOT_DIR/dataset/raw_audio/     <- drop your raw audio file(s) here"
echo "   $ROOT_DIR/dataset/transcripts/   <- drop your raw transcript .txt here"
echo "   $ROOT_DIR/dataset/wavs/          <- auto-filled by prepare_dataset.py"
echo "   $ROOT_DIR/training_output/       <- checkpoints saved here during training"
echo "============================================================"
