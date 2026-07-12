"""
VoiceForge v8 - low-latency Chatterbox TTS backend (FastAPI, no chunking)
MPS-PATCHED VARIANT
==========================================================================

This is the CUDA-oriented v8 backend with a set of MPS-specific
correctness and stability fixes layered on top. Nothing about the CUDA
code path changes - on `cuda` this file behaves identically to the
original. On `mps` it behaves differently in ways described below.

WHY THIS FILE EXISTS
---------------------
Quality degradation on MPS but not CUDA, with this codebase, points away
from precision (this file never casts to fp16 on non-CUDA devices - see
`_to_half` gating) and toward two other things:

1. torch.multinomial has had real correctness bugs on MPS across several
   PyTorch releases. Chatterbox's T3 stage samples the next token
   autoregressively at every single step, so a biased/incorrect sample
   here doesn't just cause one bad frame - it compounds, because each
   token conditions on all previous ones. This is the single most likely
   cause of audible degradation that CUDA doesn't show, since CUDA's
   multinomial implementation doesn't have the same history of bugs.

2. MPS's allocator does not reclaim unified-memory buffers as eagerly as
   CUDA's caching allocator. If degradation gets WORSE over a session
   (first call is fine, fifth call is garbled) rather than being present
   from the very first generate() call, this is the more likely cause -
   and it's a different failure signature than (1), which would be
   present immediately and consistently.

Changes in this file, concretely:
  * `PYTORCH_ENABLE_MPS_FALLBACK=1` is set BEFORE `import torch`, so any
    op Chatterbox needs that isn't implemented on MPS falls back to CPU
    instead of crashing outright. A warnings capture logs exactly which
    ops triggered a fallback, since that's diagnostic information you
    want, not something to hide.
  * `torch.multinomial` is monkey-patched to round-trip through CPU only
    when the input tensor is on `mps`. CUDA and CPU tensors go through
    the original implementation, untouched.
  * `torch.mps.empty_cache()` is called after every generate() on MPS,
    to rule out allocator drift as a cause of within-session degradation.
  * fp16 casting and torch.compile remain CUDA-only (as in the original),
    but startup now logs explicitly which precision/compile mode is
    active per device, instead of leaving it implicit.
  * A device-consistency assertion runs after conditioning tensors are
    cached, to catch a silent CPU-fallback-induced device mismatch
    between `model.conds` and the model's own parameters before it
    shows up as degraded audio instead of a clear error.

Profile with `/api/synthesize` and read the `X-Latency-*` headers as
before - none of the above changes the latency-vs-token-count constraint
described in the original module docstring, they only address MPS output
correctness/stability.
"""

from __future__ import annotations

import os

# Must happen before `import torch` - this is read at torch's MPS backend
# init time, setting it after import has no effect.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import asyncio
import io
import json
import logging
import random
import re
import subprocess
import time
import uuid
import warnings
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torchaudio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

# ── logging ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [VF] %(message)s")
log = logging.getLogger("voiceforge")

# Surface MPS fallback warnings through our own logger instead of letting
# them print to stderr and get lost - if an op silently fell back to CPU,
# you want to know which one.
_orig_showwarning = warnings.showwarning


def _mps_warning_logger(message, category, filename, lineno, file=None, line=None):
    msg = str(message)
    if "MPS backend" in msg or "not currently supported on the MPS" in msg:
        log.warning(f"[MPS FALLBACK] {msg}")
    else:
        _orig_showwarning(message, category, filename, lineno, file, line)


warnings.showwarning = _mps_warning_logger

# ── dirs ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
TMPL_DIR = BASE_DIR / "templates"
for d in (UPLOAD_DIR, OUTPUT_DIR, TMPL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── config ───────────────────────────────────────────────────────────────
MAX_TEXT_LEN = 8000
ALLOWED_AUDIO = {"mp3", "wav", "flac", "ogg", "m4a", "webm", "aac"}
ALLOWED_TEXT = {"txt"}
ENABLE_TORCH_COMPILE = True  # only ever applies on cuda - see _maybe_compile

# ── GPU / kernel setup - CUDA-only flags, guarded so they're inert
#    (and stay inert even if a future torch build errors on non-CUDA) ────
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ── MPS multinomial correctness patch ────────────────────────────────────
# torch.multinomial has a history of MPS-specific correctness bugs across
# several PyTorch releases (biased sampling / incorrect results for some
# input shapes and dtypes). T3's autoregressive decode calls this once per
# generated token, so an incorrect sample here compounds across the whole
# utterance rather than just corrupting one frame. This patch is scoped
# strictly to tensors that are actually on an `mps` device; CUDA and CPU
# tensors are untouched and go through the original implementation.
_orig_multinomial = torch.multinomial


def _mps_safe_multinomial(input, num_samples, replacement=False, *, generator=None, out=None):
    if isinstance(input, torch.Tensor) and input.device.type == "mps":
        cpu_input = input.detach().cpu()
        result = _orig_multinomial(cpu_input, num_samples, replacement=replacement, generator=generator)
        result = result.to(input.device)
        if out is not None:
            out.copy_(result)
            return out
        return result
    return _orig_multinomial(input, num_samples, replacement=replacement, generator=generator, out=out)


torch.multinomial = _mps_safe_multinomial


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if filename and "." in filename else ""


# ── emotion classification (now applied once, to the whole request) ─────
EMOTION_PROFILES = {
    "question": (0.45, 0.60, 0.75),
    "excited":  (0.75, 0.50, 0.85),
    "sad":      (0.55, 0.65, 0.55),
    "neutral":  (0.35, 0.70, 0.60),
}
SAD_WORDS = {
    "sad", "alas", "grief", "dead", "died", "mourn", "sorrow",
    "loss", "tragic", "regret", "cry", "tears", "sorry", "heartbroken",
    "depressed", "depression", "unhappy", "miserable", "gloomy", "hopeless",
    "lonely", "alone", "hurt", "pain", "painful", "devastated", "broken",
    "shattered", "crushed", "upset", "disappointed", "despair", "desperate",
    "melancholy", "blue", "down", "downcast", "distressed", "anguish",
    "suffering", "suffer", "weeping", "sob", "sobbing", "mourning",
    "bereaved", "funeral", "death", "fatal", "victim", "misfortune",
    "disaster", "catastrophe", "collapse", "failure", "abandoned",
    "rejected", "heartache", "heartbreak", "guilt", "remorse", "ashamed",
    "frustrated", "anxious", "worried", "fear", "afraid", "terrified",
    "helpless", "hopelessness", "empty", "brokenhearted", "desolate",
    "grieving", "crying"
}

EXCITED_WORDS = {
    "wow", "oh", "amazing", "exciting", "yay", "great", "awesome",
    "incredible", "fantastic", "wonderful",
    "excellent", "brilliant", "superb", "spectacular", "marvelous",
    "fabulous", "phenomenal", "epic", "legendary", "outstanding",
    "perfect", "best", "cool", "nice", "sweet", "lovely", "beautiful",
    "stunning", "magnificent", "remarkable", "impressive", "extraordinary",
    "breathtaking", "unbelievable", "mindblowing", "thrilled", "thrilling",
    "delighted", "ecstatic", "overjoyed", "elated", "cheerful", "happy",
    "joyful", "glad", "pleased", "celebrate", "celebration", "victory",
    "success", "winner", "winning", "congratulations", "congrats",
    "hooray", "woohoo", "yippee", "yes", "yeah", "letsgo", "fire",
    "lit", "hype", "energized", "enthusiastic", "motivated", "inspired",
    "excited", "astonishing", "astounding", "radiant", "vibrant",
    "dream", "dreamcome true", "achievement", "triumph", "boom"
}


def classify_emotion(text: str) -> str:
    text = text.strip()
    lower = text.lower()
    words = set(re.findall(r"[a-z']+", lower))
    if words & SAD_WORDS:
        return "sad"
    if text.endswith("!") or words & EXCITED_WORDS:
        return "excited"
    if text.endswith("?"):
        return "question"
    return "neutral"


def get_synthesis_params(text: str):
    emotion = classify_emotion(text)
    exag, cfg, temp = EMOTION_PROFILES[emotion]
    return exag, cfg, temp, emotion


# ── random benchmark text (unchanged - not on the latency-critical path) ─
_SENTENCES = [
    "The quick brown fox jumps over the lazy dog while the sun sets slowly "
    "behind the distant mountains, painting the sky in brilliant shades of "
    "orange and crimson that reflect softly on the calm surface of the lake.",
    "Artificial intelligence continues to reshape how people work and solve "
    "problems, offering tools that were unimaginable a decade ago, yet "
    "raising real questions about ethics, privacy, and responsibility today.",
    "In a small village nestled between rolling hills, the bakery opened "
    "before dawn every single day, filling the narrow streets with the warm "
    "smell of fresh bread that drew sleepy villagers out of their homes.",
    "The old library stood quietly at the edge of town, its tall wooden "
    "shelves holding centuries of stories and forgotten knowledge that "
    "patiently waited for curious readers to rediscover on rainy afternoons.",
    "Deep beneath the ocean waves, countless creatures thrive in total "
    "darkness, adapted over millions of years to survive extreme pressure, "
    "freezing temperatures, and a near total absence of light from above.",
]


def get_random_text(min_len=250, max_len=300):
    pool = _SENTENCES[:]
    random.shuffle(pool)
    text = pool[0]
    i = 1
    while len(text) < min_len and i < len(pool):
        text = text + " " + pool[i]
        i += 1
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0]
    return text


# ── ffmpeg helpers (clone-time only - not on the synthesis hot path) ────
def run_ff(args, label="ffmpeg"):
    r = subprocess.run(["ffmpeg", "-y"] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{r.stderr[-600:]}")
    return r


def get_duration(path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def find_best_speech_start(wav_path, clip_dur=10) -> float:
    total = get_duration(wav_path)
    r = subprocess.run(
        ["ffmpeg", "-i", str(wav_path), "-af", "silencedetect=n=-45dB:d=1.0", "-f", "null", "-"],
        capture_output=True, text=True,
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

    speech, prev = [], 0.0
    for ss, se in silences:
        if ss - prev >= clip_dur:
            speech.append((prev, ss, ss - prev))
        prev = se
    if total - prev >= clip_dur:
        speech.append((prev, total, total - prev))

    if not speech:
        log.info("No long segment found, defaulting to t=5s")
        return 5.0

    speech.sort(key=lambda x: x[2], reverse=True)
    best_s, best_e, best_dur = speech[0]
    mid = (best_s + best_e) / 2
    start = max(best_s, mid - clip_dur / 2)
    start = min(start, best_e - clip_dur)
    log.info(f"Best speech block: {best_s:.1f}-{best_e:.1f}s ({best_dur:.1f}s) -> clip at {start:.1f}s")
    return start


def preprocess_reference(src: Path, dst: Path):
    tmp = dst.parent / f"_tmp_{uuid.uuid4().hex}.wav"
    run_ff(["-i", str(src), "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(tmp)], "convert->16kHz")
    clip_start = find_best_speech_start(tmp, clip_dur=10)
    run_ff([
        "-ss", str(clip_start), "-t", "10", "-i", str(tmp),
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=8",
        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(dst),
    ], "extract+normalize")
    tmp.unlink(missing_ok=True)
    dur = get_duration(dst)
    if dur < 3:
        raise RuntimeError(f"Reference clip too short ({dur:.1f}s) - check audio.")
    log.info(f"Reference ready: {dur:.1f}s @ 16kHz -> {dst.name}")


def wav_bytes(tensor: torch.Tensor, sr: int) -> bytes:
    """In-memory WAV encode - no temp file touches disk on the hot path."""
    buf = io.BytesIO()
    torchaudio.save(buf, tensor.detach().float().cpu(), sr, format="wav")
    return buf.getvalue()


# ── clone state ──────────────────────────────────────────────────────────
@dataclass
class CloneState:
    state: str = "idle"
    message: str = "No voice cloned yet."
    audio_file: Optional[str] = None
    transcript: Optional[str] = None
    ref_path: Optional[str] = None
    conds: Optional[object] = None  # cached conditioning tensors for the current voice


# ── model manager: owns both models, GPU serialization, and the cache ───
class ModelManager:
    def __init__(self):
        self.device = self._pick_device()
        self.english = None
        self.multilingual = None
        self.ml_unavailable_reason: Optional[str] = None
        self._gpu_lock = asyncio.Lock()
        self.clone = CloneState()

    @staticmethod
    def _pick_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _to_half(model):
        """CUDA-only path (see resolve()/load_english() call sites - this
        is never invoked when self.device == 'mps'). ChatterboxTTS is a
        plain wrapper, not an nn.Module itself, so each submodule has to
        be cast individually and each cast wrapped separately since some
        internal ops don't tolerate fp16."""
        for name, val in list(vars(model).items()):
            if isinstance(val, torch.nn.Module):
                try:
                    setattr(model, name, val.half())
                except Exception as e:
                    log.warning(f"Could not cast model.{name} to fp16, leaving fp32: {e}")
        return model

    def _maybe_compile(self, model):
        # torch.compile's MPS support has historically lagged CUDA and can
        # itself introduce numerical differences vs eager mode. Kept
        # strictly CUDA-only, same as fp16 casting above.
        if not ENABLE_TORCH_COMPILE or self.device != "cuda":
            return model
        for attr in ("t3", "s3gen"):
            sub = getattr(model, attr, None)
            if isinstance(sub, torch.nn.Module):
                try:
                    setattr(model, attr, torch.compile(sub, mode="max-autotune"))
                    log.info(f"torch.compile enabled for model.{attr}")
                except Exception as e:
                    log.warning(f"torch.compile skipped for model.{attr} (falling back to eager): {e}")
        return model

    # -- sync loaders, run via asyncio.to_thread from the async lifespan --
    def load_english(self, fp16: bool = True, compile_: bool = True):
        from chatterbox.tts import ChatterboxTTS
        t0 = time.perf_counter()
        model = ChatterboxTTS.from_pretrained(self.device)
        actual_fp16 = False
        if self.device == "cuda" and fp16:
            model = self._to_half(model)
            actual_fp16 = True
        if compile_:
            model = self._maybe_compile(model)
        self.english = model
        log.info(f"English model loaded in {time.perf_counter() - t0:.2f}s "
                  f"| device={self.device} | sr={model.sr} | fp16={actual_fp16} "
                  f"| compile={compile_ and self.device == 'cuda'}")
        if self.device == "mps":
            log.info("MPS device: running fp32/eager by design "
                      "(see module docstring for why).")

    def load_multilingual(self):
        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        except ImportError as e:
            self.ml_unavailable_reason = (
                "chatterbox.mtl_tts.ChatterboxMultilingualTTS not found in your "
                f"installed chatterbox-tts package. ({e})"
            )
            log.warning(self.ml_unavailable_reason)
            return
        try:
            t0 = time.perf_counter()
            model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            if self.device == "cuda":
                model = self._to_half(model)
            self.multilingual = self._maybe_compile(model)
            log.info(f"Multilingual model loaded in {time.perf_counter() - t0:.2f}s | sr={model.sr}")
        except Exception as e:
            self.ml_unavailable_reason = f"Failed to load multilingual model: {e}"
            log.warning(self.ml_unavailable_reason)

    async def warm_up(self):
        """Runs a real generate() call at startup so the first request
        from a user doesn't pay for backend init (CUDA/cuDNN/compile, or
        on MPS, the Metal shader compilation that happens on first use of
        each op). If the fp16+compiled model fails here on CUDA, fall
        back to a plain fp32/eager reload instead of taking the whole
        server down."""
        if self.english is None:
            return
        try:
            async with self._gpu_lock:
                await asyncio.to_thread(self._warm_up_sync)
            log.info("Warm-up generation complete (absorbs first-call backend init).")
        except Exception as e:
            log.error(f"Warm-up failed on English model ({e}); "
                      f"reloading in fp32/eager mode as a fallback.")
            await asyncio.to_thread(self.load_english, False, False)
            async with self._gpu_lock:
                await asyncio.to_thread(self._warm_up_sync)
            log.info("Warm-up generation complete on fp32/eager fallback.")

    def _warm_up_sync(self):
        with torch.inference_mode():
            self.english.generate("Warm up.", exaggeration=0.4, cfg_weight=0.6, temperature=0.6)
        if self.device == "mps":
            torch.mps.empty_cache()

    def _ensure_conds(self):
        """Defensive re-attach: if something reset model.conds, restore the
        cached embedding instead of recomputing it from the reference wav."""
        if self.clone.conds is not None and getattr(self.english, "conds", None) is None:
            self.english.conds = self.clone.conds

    def resolve(self, lang: str):
        """Returns (model, extra_generate_kwargs, cross_language) or raises
        ValueError with a message suitable for a 400 response."""
        if lang == "en":
            if self.english is None:
                raise RuntimeError("English model not loaded.")
            if self.clone.state != "ready":
                raise ValueError("Clone a voice first.")
            self._ensure_conds()
            return self.english, {}, False
        if self.multilingual is None:
            raise ValueError(
                f"Language '{lang}' requires Chatterbox's multilingual model, "
                f"which isn't available: {self.ml_unavailable_reason}"
            )
        if self.clone.state != "ready" or not self.clone.ref_path:
            raise ValueError("Clone a voice first.")
        return self.multilingual, {"language_id": lang, "audio_prompt_path": self.clone.ref_path}, True

    async def generate(self, model, text, exag, cfg, temp, extra_kwargs):
        async with self._gpu_lock:
            return await asyncio.to_thread(self._generate_sync, model, text, exag, cfg, temp, extra_kwargs)

    def _generate_sync(self, model, text, exag, cfg, temp, extra_kwargs):
        with torch.inference_mode():
            out = model.generate(text=text, exaggeration=exag, cfg_weight=cfg,
                                  temperature=temp, **extra_kwargs)
        if self.device == "mps":
            # MPS's allocator reclaims unified-memory buffers less
            # aggressively than CUDA's caching allocator. Clearing here
            # rules out cross-request allocator drift as a cause of
            # degradation that gets worse over a session.
            torch.mps.empty_cache()
        return out

    async def prepare_conditionals(self, ref_path: str):
        async with self._gpu_lock:
            await asyncio.to_thread(self._prepare_conditionals_sync, ref_path)

    def _prepare_conditionals_sync(self, ref_path: str):
        # Computed once, here, at clone time. Cached on self.clone.conds so
        # every later /api/synthesize call reuses it instead of recomputing.
        self.english.prepare_conditionals(ref_path, exaggeration=0.4)
        self.clone.conds = getattr(self.english, "conds", None)
        self._assert_conds_device_consistent()

    def _assert_conds_device_consistent(self):
        """Catches a silent CPU-fallback-induced device mismatch between
        cached conds and the model's own parameters - this would otherwise
        surface only as degraded audio, not a clear error."""
        conds = self.clone.conds
        if conds is None or self.english is None:
            return
        try:
            model_device = next(self.english.t3.parameters()).device
        except (StopIteration, AttributeError):
            return

        def _walk(obj):
            if isinstance(obj, torch.Tensor):
                if obj.device.type != model_device.type:
                    log.warning(
                        f"Conditioning tensor on {obj.device} but model params on "
                        f"{model_device} - a fallback likely left something on the "
                        f"wrong device. This can produce degraded audio."
                    )
            elif hasattr(obj, "__dict__"):
                for v in vars(obj).values():
                    _walk(v)

        _walk(conds)


manager = ModelManager()


# ── FastAPI app / lifespan ───────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(f"Device: {manager.device}")
    await asyncio.to_thread(manager.load_english)
    await asyncio.to_thread(manager.load_multilingual)
    await manager.warm_up()
    log.info("VoiceForge ready.")
    yield
    log.info("Shutting down.")


app = FastAPI(title="VoiceForge", version="8.0-mps", lifespan=lifespan)


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "en"


# ── routes: pages / status ───────────────────────────────────────────────
@app.get("/")
async def index():
    path = TMPL_DIR / "index.html"
    if not path.exists():
        raise HTTPException(404, "index.html not found in templates/.")
    return FileResponse(path)


@app.get("/api/status")
async def status():
    c = manager.clone
    payload = {"state": c.state, "message": c.message}
    if c.state == "ready":
        payload["audio_file"] = c.audio_file
        payload["transcript"] = c.transcript
    return payload


@app.get("/api/languages")
async def languages():
    return {
        "en": {"name": "English", "experimental": False},
        "hi": {"name": "Hindi", "experimental": True,
               "note": "Requires Chatterbox's multilingual model. May be "
                       "unavailable depending on your install."},
        "es": {"name": "Spanish", "experimental": True},
        "fr": {"name": "French", "experimental": True},
        "de": {"name": "German", "experimental": True},
        "it": {"name": "Italian", "experimental": True},
        "pt": {"name": "Portuguese", "experimental": True},
        "ru": {"name": "Russian", "experimental": True},
        "zh-cn": {"name": "Chinese", "experimental": True},
        "ja": {"name": "Japanese", "experimental": True},
        "ko": {"name": "Korean", "experimental": True},
    }


@app.get("/api/random-text")
async def random_text():
    return {"text": get_random_text()}


# ── routes: cloning ──────────────────────────────────────────────────────
@app.post("/api/clone")
async def clone_voice(audio: UploadFile = File(...), transcript: Optional[UploadFile] = File(None)):
    if _ext(audio.filename) not in ALLOWED_AUDIO:
        raise HTTPException(400, "Unsupported audio format.")

    uid = uuid.uuid4().hex
    raw_path = UPLOAD_DIR / f"raw_{uid}.{_ext(audio.filename)}"
    raw_path.write_bytes(await audio.read())

    transcript_text = None
    if transcript is not None and transcript.filename and _ext(transcript.filename) in ALLOWED_TEXT:
        transcript_text = (await transcript.read()).decode("utf-8", errors="ignore").strip()

    manager.clone.state = "loading"
    manager.clone.message = "Analyzing recording…"
    asyncio.create_task(_run_clone(uid, raw_path, transcript_text))
    return {"message": "Cloning started.", "status": "loading"}


async def _run_clone(uid: str, raw_path: Path, transcript_text: Optional[str]):
    try:
        ref_path = UPLOAD_DIR / f"ref_{uid}.wav"
        await asyncio.to_thread(preprocess_reference, raw_path, ref_path)

        manager.clone.message = "Building voice embedding…"
        await manager.prepare_conditionals(str(ref_path))
        manager.clone.ref_path = str(ref_path)

        preview = transcript_text
        if preview and len(preview) > 200:
            preview = preview[:200] + "…"

        manager.clone.audio_file = raw_path.name
        manager.clone.transcript = preview or ""
        manager.clone.state = "ready"
        manager.clone.message = "Voice cloned with Chatterbox! Ready to synthesize."
        log.info("Voice embedding ready.")
    except Exception as e:
        manager.clone.state = "error"
        manager.clone.message = str(e)
        log.exception("Clone failed")


# ── routes: synthesis (single generate() call, no chunking) ─────────────
def _validate_text(req: SynthesizeRequest) -> str:
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "No text provided.")
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(400, f"Text too long (max {MAX_TEXT_LEN} chars).")
    if manager.clone.state != "ready":
        raise HTTPException(400, "No cloned voice ready. Clone a voice first.")
    return text


@app.post("/api/synthesize")
async def synthesize(req: SynthesizeRequest):
    text = _validate_text(req)
    t_start = time.perf_counter()

    try:
        model, extra_kwargs, cross_language = manager.resolve(req.language)
    except ValueError as e:
        raise HTTPException(400, str(e))

    exag, cfg, temp, emotion = get_synthesis_params(text)
    if cross_language:
        cfg = min(cfg, 0.2)

    t_gen0 = time.perf_counter()
    try:
        wav = await manager.generate(model, text, exag, cfg, temp, extra_kwargs)
    except TypeError as e:
        raise HTTPException(500, f"generate() rejected arguments: {e}")
    except Exception as e:
        log.exception("Synthesis failed")
        raise HTTPException(500, str(e))
    t_gen1 = time.perf_counter()

    audio = wav_bytes(wav, model.sr)
    t_end = time.perf_counter()

    headers = {
        "X-Emotions": emotion,
        "X-Language": req.language,
        "X-Latency-Generate-Ms": f"{(t_gen1 - t_gen0) * 1000:.1f}",
        "X-Latency-Encode-Ms": f"{(t_end - t_gen1) * 1000:.1f}",
        "X-Latency-Total-Ms": f"{(t_end - t_start) * 1000:.1f}",
    }
    log.info(f"synthesize: {len(text)} chars | gen={headers['X-Latency-Generate-Ms']}ms "
              f"total={headers['X-Latency-Total-Ms']}ms")
    return Response(content=audio, media_type="audio/wav", headers=headers)


@app.post("/api/synthesize-stream")
async def synthesize_stream(req: SynthesizeRequest):
    """
    Wire format kept identical to the old chunked implementation for
    client compatibility:
        [4 bytes big-endian header_len][header JSON][4 bytes audio_len][WAV]
    but there is now exactly ONE frame (total=1), since there's no chunk
    boundary to stream between.
    """
    text = _validate_text(req)

    try:
        model, extra_kwargs, cross_language = manager.resolve(req.language)
    except ValueError as e:
        raise HTTPException(400, str(e))

    exag, cfg, temp, emotion = get_synthesis_params(text)
    if cross_language:
        cfg = min(cfg, 0.2)

    async def gen():
        t0 = time.perf_counter()
        wav = await manager.generate(model, text, exag, cfg, temp, extra_kwargs)
        gen_ms = (time.perf_counter() - t0) * 1000
        audio = wav_bytes(wav, model.sr)

        header = {"index": 0, "total": 1, "emotion": emotion, "gen_ms": round(gen_ms, 1)}
        h = json.dumps(header).encode()
        log.info(f"synthesize-stream: {len(text)} chars | gen={gen_ms:.0f}ms")
        yield len(h).to_bytes(4, "big") + h + len(audio).to_bytes(4, "big") + audio

    return StreamingResponse(gen(), media_type="application/octet-stream")


# ── routes: download cloned voice package ────────────────────────────────
def _build_voice_zip() -> bytes:
    uid = uuid.uuid4().hex
    conds_path = OUTPUT_DIR / f"conds_{uid}.pt"
    try:
        manager.english.conds.save(str(conds_path))
    except AttributeError:
        torch.save(manager.english.conds, str(conds_path))

    meta = {
        "app": "VoiceForge",
        "backend": "chatterbox-tts",
        "device": manager.device,
        "note": "conditioning tensors only - zero-shot clone, not a trained model",
        "reference_audio": Path(manager.clone.ref_path).name,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(conds_path, arcname="conditionals.pt")
        zf.write(manager.clone.ref_path, arcname="reference.wav")
        zf.writestr("metadata.json", json.dumps(meta, indent=2))
    conds_path.unlink(missing_ok=True)
    return buf.getvalue()


@app.get("/api/download-voice")
async def download_voice():
    if manager.clone.state != "ready" or not manager.clone.ref_path:
        raise HTTPException(400, "No cloned voice ready to download. Clone a voice first.")
    try:
        data = await asyncio.to_thread(_build_voice_zip)
    except Exception as e:
        log.exception("Voice package build failed")
        raise HTTPException(500, str(e))
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=voiceforge_cloned_voice.zip"},
    )


# ── entry ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print(f"\nVoiceForge v8 (MPS-patched) -> http://localhost:5001  [device={manager.device}]")
    uvicorn.run(app, host="0.0.0.0", port=5001)
