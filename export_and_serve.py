"""
export_and_serve.py — Two things:

  1. export_onnx(): converts your trained VITS .pth checkpoint to ONNX
     (portable format, likely what "okl" meant — runs without the full
     Coqui TTS + PyTorch stack installed, useful for lighter deployment).

  2. synthesize(): shows how to load the trained model (either the native
     .pth checkpoint or the exported ONNX) and generate speech, so you can
     wire this straight into your existing app.py Flask routes.

NOTE ON FORMAT: .pth is the native, full-fidelity, easiest-to-use format.
Only bother exporting to ONNX if you specifically need to deploy without
a full PyTorch/Coqui TTS environment (e.g. a lighter container, or a
non-Python runtime). If you're deploying with the same app.py + Flask
setup on the same server, just use the .pth checkpoint directly — the
ONNX export step is unnecessary extra work.
"""
import sys
from pathlib import Path

BASE_DIR       = Path(__file__).parent
OUTPUT_DIR     = BASE_DIR / "training_output"
BEST_MODEL     = None   # set below once you know your run folder name
CONFIG_JSON    = None


def find_latest_checkpoint():
    """Locate the most recent run folder + its best_model.pth + config.json."""
    runs = sorted(OUTPUT_DIR.glob("vits_custom_voice-*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(
            f"No training runs found under {OUTPUT_DIR}. Train the model first "
            f"(python train_vits.py)."
        )
    latest = runs[-1]
    model_path = latest / "best_model.pth"
    config_path = latest / "config.json"
    if not model_path.exists():
        # fall back to the most recent checkpoint if best_model.pth isn't there yet
        checkpoints = sorted(latest.glob("checkpoint_*.pth"), key=lambda p: p.stat().st_mtime)
        if not checkpoints:
            raise SystemExit(f"No checkpoints found in {latest}")
        model_path = checkpoints[-1]
    return model_path, config_path


def export_onnx(model_path: Path, config_path: Path, onnx_out: Path):
    """Export the trained checkpoint to ONNX using Coqui TTS's built-in exporter."""
    from TTS.utils.synthesizer import Synthesizer

    synthesizer = Synthesizer(
        tts_checkpoint=str(model_path),
        tts_config_path=str(config_path),
        use_cuda=False,   # export step itself doesn't need GPU
    )

    # Coqui TTS's VITS model exposes an ONNX export helper on the underlying model
    synthesizer.tts_model.export_onnx(str(onnx_out))
    print(f"[Export] ONNX model written to: {onnx_out}")


def synthesize(model_path: Path, config_path: Path, text: str, out_wav: Path, use_cuda=True):
    """Generate speech from the trained .pth checkpoint. Wire this into
    your app.py's /api/synthesize route in place of the Chatterbox call."""
    from TTS.utils.synthesizer import Synthesizer

    synthesizer = Synthesizer(
        tts_checkpoint=str(model_path),
        tts_config_path=str(config_path),
        use_cuda=use_cuda,
    )
    wav = synthesizer.tts(text)
    synthesizer.save_wav(wav, str(out_wav))
    print(f"[Synth] Saved: {out_wav}")


if __name__ == "__main__":
    model_path, config_path = find_latest_checkpoint()
    print(f"[Info] Using checkpoint: {model_path}")
    print(f"[Info] Using config:     {config_path}")

    if len(sys.argv) > 1 and sys.argv[1] == "export_onnx":
        export_onnx(model_path, config_path, OUTPUT_DIR / "model.onnx")
    else:
        test_text = "Hello, this is a test of my custom trained voice model."
        synthesize(model_path, config_path, test_text, BASE_DIR / "test_output.wav")
