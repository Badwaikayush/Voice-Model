"""
train_vits.py — Train a VITS TTS model from scratch on your own dataset.

Expects:
  dataset/wavs/*.wav          (22050Hz mono clips — from prepare_dataset.py)
  dataset/metadata.csv         (filename|transcript, no header, pipe-separated)

Sized for: NVIDIA L40S, ~29GB free VRAM (16.7GB already used by other
processes on this shared box). batch_size=32 with mixed precision should
fit comfortably; drop to 16 if you see CUDA OOM errors once other
processes on the GPU grow.

Run:
  python train_vits.py

Monitor:
  Training logs + checkpoints land in training_output/vits_run-<date>/
  tensorboard --logdir training_output   (then port-forward or open on server)

Resume after interruption (SSH drop, server reboot, etc.):
  python train_vits.py --continue_path training_output/vits_run-<date>/
"""
import argparse
from pathlib import Path

from trainer import Trainer, TrainerArgs

from TTS.tts.configs.shared_configs import BaseDatasetConfig, BaseAudioConfig
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import Vits, VitsArgs
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor

BASE_DIR      = Path(__file__).parent
DATASET_DIR   = BASE_DIR / "dataset"
OUTPUT_DIR    = BASE_DIR / "training_output"

parser = argparse.ArgumentParser()
parser.add_argument("--continue_path", type=str, default=None,
                     help="Path to an existing run folder to resume from")
args = parser.parse_args()


# ── Dataset config ────────────────────────────────────────────────────────────
dataset_config = BaseDatasetConfig(
    formatter="ljspeech",              # metadata.csv is in LJSpeech format
    meta_file_train="metadata.csv",
    path=str(DATASET_DIR),
)

# ── Audio config ───────────────────────────────────────────────────────────────
audio_config = BaseAudioConfig(
    sample_rate=22050,
    win_length=1024,
    hop_length=256,
    num_mels=80,
    mel_fmin=0,
    mel_fmax=None,
    resample=False,        # clips are already resampled by prepare_dataset.py
)

# ── VITS model args ────────────────────────────────────────────────────────────
vits_args = VitsArgs(
    use_speaker_embedding=False,   # single-speaker model
)

# ── Main training config ──────────────────────────────────────────────────────
config = VitsConfig(
    model_args=vits_args,
    audio=audio_config,
    run_name="vits_custom_voice",
    run_description="From-scratch VITS training on custom voice dataset",

    # -- Batch / hardware sizing for L40S w/ ~29GB free --
    batch_size=32,
    eval_batch_size=16,
    num_loader_workers=8,
    num_eval_loader_workers=4,
    mixed_precision=True,

    # -- Training schedule --
    epochs=1000,                  # VITS is typically trained by steps; epochs
                                   # here is a high ceiling — you'll stop based
                                   # on eval loss / listening tests well before
                                   # this, using --continue_path once satisfied.
    save_step=2000,
    save_n_checkpoints=5,
    save_best_after=2000,
    print_step=100,
    plot_step=500,

    # -- Text / language --
    text_cleaner="english_cleaners",
    use_phonemes=True,
    phoneme_language="en-us",
    phoneme_cache_path=str(OUTPUT_DIR / "phoneme_cache"),
    compute_input_seq_cache=True,

    # -- Data --
    output_path=str(OUTPUT_DIR),
    datasets=[dataset_config],

    # -- Eval split --
    eval_split_size=0.02,          # ~2% held out for validation

    # -- Misc --
    test_sentences=[
        "This is a test sentence to check how the model is progressing.",
        "The quick brown fox jumps over the lazy dog.",
    ],
)


def main():
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config_ = TTSTokenizer.init_from_config(config)

    train_samples, eval_samples = load_tts_samples(
        dataset_config,
        eval_split=True,
        eval_split_size=config.eval_split_size,
    )

    print(f"[Train] {len(train_samples)} training samples, "
          f"{len(eval_samples)} eval samples.")

    if len(train_samples) < 50:
        print("[Train] WARNING: very few training samples detected. "
              "Double-check dataset/metadata.csv and dataset/wavs/ are populated.")

    model = Vits(config_, ap, tokenizer, speaker_manager=None)

    trainer = Trainer(
        TrainerArgs(continue_path=args.continue_path),
        config_,
        output_path=str(OUTPUT_DIR),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
