"""
prepare_dataset.py — Turns raw audio into a Coqui-TTS-ready dataset.

WHAT THIS DOES
================
1. Reads every audio file in dataset/raw_audio/
2. Splits each one into individual utterance-length clips using silence
   detection (same approach as your VoiceForge silence-gap logic).
3. Transcribes EACH CLIP independently using faster-whisper.
   -> We re-transcribe per-clip rather than trying to force-align your
      original transcript file to auto-detected silence boundaries.
      Forced alignment (e.g. Montreal Forced Aligner) gives more exact
      wording, but is a much heavier setup. Per-clip ASR transcription is
      the standard, practical approach used by most TTS dataset pipelines
      and is generally accurate enough for training — it also guarantees
      the transcript text always matches what's actually audible in that
      exact clip, which matters more for TTS quality than matching your
      original script word-for-word.
4. Resamples every clip to 22050 Hz mono (VITS's expected input rate).
5. Writes dataset/wavs/*.wav + dataset/metadata.csv in the LJSpeech format
   Coqui TTS expects: filename|transcript

IF YOU ALREADY HAVE PRE-SEGMENTED CLIPS + transcripts:
   Skip this script. Just place your clips in dataset/wavs/ (22050Hz mono
   WAV) and write dataset/metadata.csv yourself as:
       clip_0001|Your transcript text for this clip.
       clip_0002|Another transcript line.
   (no header row, pipe-separated, filename WITHOUT the .wav extension)

USAGE
======
  python prepare_dataset.py
"""
import re
import subprocess
import uuid
from pathlib import Path

from faster_whisper import WhisperModel

BASE_DIR      = Path(__file__).parent
RAW_AUDIO_DIR = BASE_DIR / "dataset" / "raw_audio"
WAVS_DIR      = BASE_DIR / "dataset" / "wavs"
METADATA_PATH = BASE_DIR / "dataset" / "metadata.csv"

TARGET_SR       = 22050          # VITS's expected sample rate
MIN_CLIP_SEC    = 1.0            # discard clips shorter than this
MAX_CLIP_SEC    = 15.0           # split anything longer than this further
SILENCE_DB      = -40            # silence threshold for splitting
SILENCE_MIN_DUR = 0.4            # minimum silence gap to split on

WHISPER_MODEL_SIZE = "medium"    # "small" if you want faster/lighter prep
WHISPER_DEVICE      = "cuda"
WHISPER_COMPUTE     = "float16"


def run(cmd, label="ffmpeg"):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{r.stderr[-800:]}")
    return r


def get_duration(path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True
    )
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def detect_silence_boundaries(path):
    """Return list of (silence_start, silence_end) tuples."""
    r = subprocess.run(
        ["ffmpeg", "-i", str(path),
         "-af", f"silencedetect=n={SILENCE_DB}dB:d={SILENCE_MIN_DUR}",
         "-f", "null", "-"],
        capture_output=True, text=True
    )
    silences, cur = [], None
    for line in r.stderr.split("\n"):
        if "silence_start" in line:
            try:
                cur = float(line.split("silence_start: ")[1])
            except Exception:
                pass
        elif "silence_end" in line and cur is not None:
            try:
                end = float(line.split("silence_end: ")[1].split(" |")[0])
                silences.append((cur, end))
                cur = None
            except Exception:
                pass
    return silences


def build_clip_ranges(path):
    """Convert silence gaps into a list of (start, end) speech ranges,
    splitting anything longer than MAX_CLIP_SEC at the nearest silence."""
    total = get_duration(path)
    silences = detect_silence_boundaries(path)

    raw_ranges, prev = [], 0.0
    for ss, se in silences:
        if ss - prev >= MIN_CLIP_SEC:
            raw_ranges.append((prev, ss))
        prev = se
    if total - prev >= MIN_CLIP_SEC:
        raw_ranges.append((prev, total))

    # Split any range longer than MAX_CLIP_SEC into equal sub-chunks
    final_ranges = []
    for (s, e) in raw_ranges:
        dur = e - s
        if dur <= MAX_CLIP_SEC:
            final_ranges.append((s, e))
        else:
            n_parts = int(dur // MAX_CLIP_SEC) + 1
            step = dur / n_parts
            for i in range(n_parts):
                final_ranges.append((s + i * step, min(s + (i + 1) * step, e)))

    return final_ranges


def extract_clip(src_path, start, end, dst_path):
    run([
        "ffmpeg", "-y", "-ss", str(start), "-to", str(end),
        "-i", str(src_path),
        "-ar", str(TARGET_SR), "-ac", "1", "-sample_fmt", "s16",
        str(dst_path)
    ], "clip extract")


def clean_transcript_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def main():
    if not RAW_AUDIO_DIR.exists() or not any(RAW_AUDIO_DIR.iterdir()):
        raise SystemExit(
            f"No audio found in {RAW_AUDIO_DIR}. "
            f"Drop your raw audio file(s) there first."
        )

    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Prep] Loading faster-whisper ({WHISPER_MODEL_SIZE}) on {WHISPER_DEVICE}...")
    asr = WhisperModel(WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)

    audio_files = sorted([
        p for p in RAW_AUDIO_DIR.iterdir()
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    ])
    print(f"[Prep] Found {len(audio_files)} raw audio file(s).")

    metadata_lines = []
    clip_idx = 0
    skipped = 0

    for src in audio_files:
        print(f"\n[Prep] Processing {src.name} ...")
        ranges = build_clip_ranges(src)
        print(f"  -> {len(ranges)} candidate clip(s) detected")

        for (start, end) in ranges:
            clip_idx += 1
            clip_name = f"clip_{clip_idx:05d}"
            clip_path = WAVS_DIR / f"{clip_name}.wav"

            try:
                extract_clip(src, start, end, clip_path)
            except Exception as e:
                print(f"  [skip] extraction failed for {clip_name}: {e}")
                skipped += 1
                continue

            # Transcribe this clip independently
            try:
                segments, _ = asr.transcribe(str(clip_path), language="en", beam_size=5)
                text = " ".join(seg.text for seg in segments)
                text = clean_transcript_text(text)
            except Exception as e:
                print(f"  [skip] transcription failed for {clip_name}: {e}")
                clip_path.unlink(missing_ok=True)
                skipped += 1
                continue

            if not text or len(text) < 2:
                print(f"  [skip] {clip_name}: empty/near-empty transcript (likely non-speech)")
                clip_path.unlink(missing_ok=True)
                skipped += 1
                continue

            metadata_lines.append(f"{clip_name}|{text}")
            print(f"  [ok] {clip_name}: \"{text[:70]}{'...' if len(text) > 70 else ''}\"")

    METADATA_PATH.write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")

    total_dur = sum(get_duration(WAVS_DIR / f"{l.split('|')[0]}.wav") for l in metadata_lines)
    print("\n" + "=" * 60)
    print(f"[Prep] Done. {len(metadata_lines)} clips written, {skipped} skipped.")
    print(f"[Prep] Total usable audio: {total_dur / 60:.1f} minutes ({total_dur / 3600:.2f} hours)")
    print(f"[Prep] Metadata written to: {METADATA_PATH}")
    print("=" * 60)

    if total_dur < 30 * 60:
        print("\n[Prep] WARNING: under 30 minutes of usable audio.")
        print("        From-scratch VITS training typically needs several")
        print("        hours of clean single-speaker audio for good quality.")
        print("        Consider gathering more source audio before training,")
        print("        or expect noticeably lower speech quality/stability.")


if __name__ == "__main__":
    main()
