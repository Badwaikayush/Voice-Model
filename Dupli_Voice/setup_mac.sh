#!/bin/bash
# ============================================================================
# Dupli_Voice - Mac Mini M4 setup script
# ----------------------------------------------------------------------------
# Run this from INSIDE the Dupli_Voice folder after copying it over from
# Windows (AirDrop / USB / scp - doesn't matter how it got here).
#
# Usage:
#   cd ~/Desktop/Dupli_Voice        # or wherever you dropped the folder
#   chmod +x setup_mac.sh
#   ./setup_mac.sh
#
# What it does, in order:
#   1. Checks/installs Xcode CLI tools, Homebrew, ffmpeg, python3.11
#   2. Creates a venv (.venv) inside this folder
#   3. Installs torch/torchaudio (MPS-enabled build on Apple Silicon)
#   4. Installs the rest of requirements.txt
#   5. Verifies MPS is actually detected
#   6. Makes sure uploads/outputs dirs exist (app.py expects these)
#   7. Prints the exact command to run app.py afterward
#
# Safe to re-run - every step checks before it acts.
# ============================================================================

set -e  # stop on first real error

say() { printf "\n\033[1;36m==> %s\033[0m\n" "$1"; }
warn() { printf "\033[1;33m[warn] %s\033[0m\n" "$1"; }
fail() { printf "\033[1;31m[error] %s\033[0m\n" "$1"; exit 1; }

# --- 0. sanity: are we on Apple Silicon macOS? -----------------------------
if [[ "$(uname -s)" != "Darwin" ]]; then
    fail "This script is for macOS. You're on $(uname -s)."
fi
if [[ "$(uname -m)" != "arm64" ]]; then
    warn "uname -m reports $(uname -m), not arm64 - are you sure this is Apple Silicon (M4)?"
fi

# --- 0.5 sanity: are we in the right folder? --------------------------------
if [[ ! -f "app.py" ]]; then
    fail "No app.py found in $(pwd). Run this script from inside the Dupli_Voice folder."
fi
if [[ ! -f "requirements.txt" ]]; then
    fail "No requirements.txt found in $(pwd)."
fi

PROJECT_DIR="$(pwd)"
say "Working in: $PROJECT_DIR"

# --- 1. Xcode CLI tools ------------------------------------------------------
say "Checking Xcode Command Line Tools"
if ! xcode-select -p &>/dev/null; then
    echo "Installing Xcode Command Line Tools (a GUI popup will appear - click Install, then re-run this script)."
    xcode-select --install
    exit 0
else
    echo "Already installed."
fi

# --- 2. Homebrew --------------------------------------------------------------
say "Checking Homebrew"
if ! command -v brew &>/dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    # Apple Silicon Homebrew lives in /opt/homebrew - make sure this shell sees it
    if [[ -x /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
else
    echo "Already installed: $(brew --version | head -1)"
fi

# --- 3. ffmpeg ------------------------------------------------------------
say "Checking ffmpeg"
if ! command -v ffmpeg &>/dev/null; then
    echo "Installing ffmpeg..."
    brew install ffmpeg
else
    echo "Already installed: $(ffmpeg -version | head -1)"
fi

# --- 4. Python 3.11 ---------------------------------------------------------
say "Checking Python 3.11"
if ! command -v python3.11 &>/dev/null; then
    echo "Installing python@3.11..."
    brew install python@3.11
else
    echo "Already installed: $(python3.11 --version)"
fi

# --- 5. Create venv -----------------------------------------------------------
say "Setting up virtual environment (.venv)"
if [[ ! -d ".venv" ]]; then
    python3.11 -m venv .venv
    echo "Created .venv"
else
    echo ".venv already exists, reusing it"
fi

source .venv/bin/activate
echo "Active python: $(which python) ($(python --version))"

# --- 6. Upgrade pip -------------------------------------------------------
say "Upgrading pip/setuptools/wheel"
pip install --upgrade pip setuptools wheel --quiet

# --- 7. torch/torchaudio (MPS build) ----------------------------------------
say "Installing torch + torchaudio (MPS-enabled build)"
pip install torch torchaudio

# --- 8. Rest of requirements.txt --------------------------------------------
say "Installing requirements.txt"
pip install -r requirements.txt

# --- 9. Verify MPS is detected ----------------------------------------------
say "Verifying MPS availability"
python - <<'EOF'
import torch
ok = torch.backends.mps.is_available()
print(f"MPS available: {ok}")
if not ok:
    print("MPS NOT available - check macOS version (needs 12.3+) and torch install.")
EOF

# --- 10. Ensure runtime dirs exist -------------------------------------------
say "Ensuring uploads/ and outputs/ exist"
mkdir -p uploads outputs
echo "Ready."

# --- 11. Done -----------------------------------------------------------------
say "Setup complete"
cat <<EOF

Next time you open a terminal, from this folder run:

    source .venv/bin/activate
    python app.py

Right now, venv is already active in THIS shell, so you can just run:

    python app.py

EOF
