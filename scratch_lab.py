import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile

# --- TUNABLE CONTROLS ---
INPUT_WAV = "doomsday.wav"
OUTPUT_WAV = "scratched_vocal.wav"
OUTPUT_DIR = "output"
VINYL_DIR = "vinyl_samples"
SEED = None

# Scratch intensity / sparseness control (0.0 = very sparse, 0.5 = balanced, 1.0 = heavy)
SCRATCH_INTENSITY = 0.55

# Output BPM / tempo & beat-grid controls
SOURCE_BPM = None                # Set input BPM (e.g., 120.0) to enable beat-grid snapping
TARGET_BPM = None                # Set output BPM (e.g., 96.0) or None to keep original tempo
GRID_SNAP = True                 # Snap chop durations & cooldowns to beats when SOURCE_BPM is set
SCRUB_BEATS = [0.25, 0.5]        # Musical beat lengths for vocal scrubs (1/4 or 1/8 note at 4/4)
CHOP_BEATS = [0.5, 1.0, 1.5]     # Musical beat lengths for hook phrase chops
COOLDOWN_BEATS = (2.0, 6.0)      # Cooldown range in beats (scaled by SCRATCH_INTENSITY)

# Base pacing & phrasing controls (used when SOURCE_BPM is None, and as intensity multipliers)
TRIGGER_PROBABILITY = 0.24       # Base chance a transient starts a DJ move
MIN_COOLDOWN_SEC = 0.90          # Base clean gap after a move
MAX_COOLDOWN_SEC = 2.40          # Base max gap so dry phrases can breathe
DOUBLE_HIT_CHANCE = 0.35         # Base chance a move chains a quick follow-up cut

# Optional pitch / playback-rate controls
PITCH_MODE = "down"              # "off" | "down" | "up" | "both"
PITCH_APPLY_CHANCE = 0.55        # Chance a hook chop or scrub shifts pitch
PITCH_DOWN_RANGE = (0.78, 0.90)  # Screwed / slowed weight
PITCH_UP_RANGE = (1.10, 1.26)    # Lifted chirp / accent

# Move weights (how often each DJ technique is chosen)
MOVE_WEIGHTS = {
    "vocal_scrub": 0.40,         # Forward/back turntable hand-scrub on your vocal
    "hook_chop": 0.40,           # Phrase chop with asymmetric fader cuts
    "vinyl_cue": 0.20,           # Tight vinyl chirp/flare leading into the vocal
}

# Vinyl sample accent controls (short cue/punctuation, never replaces long vocal)
VINYL_ACCENT_MS = (45, 115)      # Trims vinyl samples to crisp DJ chirps/flares
VINYL_ACCENT_GAIN = 0.65         # Base blend gain for vinyl cues

# Batch presets for DAW workflow (intensity, seed)
BATCH_PRESETS = {
    "sparse": (0.25, 101),
    "balanced": (0.55, 202),
    "heavy": (0.88, 303),
}
# --------------------------


def load_wav_float(path):
    sr, data = wavfile.read(path)
    orig_dtype = data.dtype
    if np.issubdtype(orig_dtype, np.integer):
        max_val = float(np.iinfo(orig_dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)
    return sr, audio, orig_dtype


def save_wav_float(path, sr, audio, orig_dtype):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.clip(audio, -1.0, 1.0)
    if np.issubdtype(orig_dtype, np.integer):
        max_val = float(np.iinfo(orig_dtype).max)
        out = (audio * max_val).astype(orig_dtype)
    else:
        out = audio.astype(orig_dtype)
    wavfile.write(str(out_path), sr, out)


def match_channels(buf, target_ndim, target_ch):
    if target_ndim == 1:
        return np.mean(buf, axis=1).astype(np.float32) if buf.ndim == 2 else buf.astype(np.float32)
    if buf.ndim == 1:
        return np.repeat(buf[:, None], target_ch, axis=1).astype(np.float32)
    if buf.shape[1] == target_ch:
        return buf.astype(np.float32)
    if buf.shape[1] == 1:
        return np.repeat(buf, target_ch, axis=1).astype(np.float32)
    return buf[:, :target_ch].astype(np.float32)


def resample_linear(buf, target_len):
    n = len(buf)
    if n == 0 or target_len <= 0:
        return np.zeros((0,) + buf.shape[1:], dtype=np.float32)
    if n == target_len:
        return buf.astype(np.float32)
    idx = np.linspace(0, n - 1, target_len)
    if buf.ndim == 2:
        return np.column_stack([
            np.interp(idx, np.arange(n), buf[:, ch])
            for ch in range(buf.shape[1])
        ]).astype(np.float32)
    return np.interp(idx, np.arange(n), buf).astype(np.float32)


def apply_output_bpm(audio, source_bpm, target_bpm):
    if not source_bpm or not target_bpm or source_bpm <= 0 or target_bpm <= 0:
        return audio
    if abs(source_bpm - target_bpm) < 1e-4:
        return audio
    stretch_factor = float(source_bpm) / float(target_bpm)
    new_len = max(16, int(round(len(audio) * stretch_factor)))
    return resample_linear(audio, new_len)


def resolve_intensity_params(intensity):
    k = float(np.clip(intensity, 0.0, 1.0))
    trig_prob = float(np.clip(TRIGGER_PROBABILITY * (0.35 + 1.45 * k), 0.02, 0.95))
    min_cd = max(0.15, MIN_COOLDOWN_SEC * (1.85 - 1.15 * k))
    max_cd = max(min_cd + 0.15, MAX_COOLDOWN_SEC * (1.85 - 1.10 * k))
    double_hit = float(np.clip(DOUBLE_HIT_CHANCE * (0.40 + 1.20 * k), 0.0, 0.90))
    vinyl_gain = VINYL_ACCENT_GAIN * (0.75 + 0.55 * k)
    return trig_prob, min_cd, max_cd, double_hit, vinyl_gain


def beats_to_samples(beats, sr, source_bpm):
    sec_per_beat = 60.0 / float(source_bpm)
    return max(32, int(round(float(beats) * sec_per_beat * sr)))


def pick_slice_samples(kind, sr, source_bpm, rng):
    if GRID_SNAP and source_bpm and source_bpm > 0:
        beats_list = SCRUB_BEATS if kind == "scrub" else CHOP_BEATS
        chosen_beats = float(beats_list[int(rng.integers(0, len(beats_list)))])
        return beats_to_samples(chosen_beats, sr, source_bpm)
    if kind == "scrub":
        ms = float(rng.uniform(85, 165))
    else:
        ms = float(rng.uniform(220, 420))
    return max(32, int(sr * (ms / 1000.0)))


def pick_cooldown_samples(intensity, sr, source_bpm, min_cd, max_cd, rng):
    k = float(np.clip(intensity, 0.0, 1.0))
    if GRID_SNAP and source_bpm and source_bpm > 0:
        scale = 1.65 - 1.05 * k
        lo_beats = max(0.5, COOLDOWN_BEATS[0] * scale)
        hi_beats = max(lo_beats + 0.5, COOLDOWN_BEATS[1] * scale)
        # Snap to 1/4-beat grid
        raw_beats = float(rng.uniform(lo_beats, hi_beats))
        snapped_beats = max(0.5, round(raw_beats * 4.0) / 4.0)
        return beats_to_samples(snapped_beats, sr, source_bpm)
    return int(sr * rng.uniform(min_cd, max_cd))


def warp_turntable_stroke(buf, start_speed, end_speed, reverse=False):
    """Simulates a hand push/pull on vinyl with curved velocity."""
    n = len(buf)
    if n < 16:
        return buf
    src = buf[::-1] if reverse else buf
    u = np.linspace(0.0, 1.0, n)
    speeds = start_speed + (end_speed - start_speed) * (0.5 - 0.5 * np.cos(np.pi * u))
    speeds = np.clip(speeds, 0.35, 2.2)
    positions = np.cumsum(1.0 / speeds)
    positions = (positions - positions[0]) / max(1e-6, positions[-1] - positions[0]) * (n - 1)
    out_len = max(16, int(round(positions[-1])) + 1)
    warped_pos = np.interp(np.linspace(0, positions[-1], out_len), positions, np.arange(n))
    if src.ndim == 2:
        return np.column_stack([
            np.interp(warped_pos, np.arange(n), src[:, ch])
            for ch in range(src.shape[1])
        ]).astype(np.float32)
    return np.interp(warped_pos, np.arange(n), src).astype(np.float32)


def load_vinyl_bank(folder_path, target_sr, target_ndim, target_ch):
    bank = []
    folder = Path(folder_path)
    if not folder.exists():
        return bank
    for wav_path in sorted(folder.glob("*.wav")):
        try:
            sr, sample, _ = load_wav_float(wav_path)
            if len(sample) == 0:
                continue
            if sr != target_sr:
                new_len = max(1, int(len(sample) * (target_sr / sr)))
                sample = resample_linear(sample, new_len)
            sample = match_channels(sample, target_ndim, target_ch)
            bank.append((wav_path.name, sample))
        except Exception as exc:
            print(f"Skipping {wav_path.name}: {exc}")
    return bank


def apply_micro_fade(buf, fade_samples=36):
    n = len(buf)
    f = min(fade_samples, n // 4)
    if f <= 1:
        return buf
    env = np.ones(n, dtype=np.float32)
    env[:f] = np.linspace(0.0, 1.0, f)
    env[-f:] = np.linspace(1.0, 0.0, f)
    if buf.ndim == 2:
        return buf * env[:, None]
    return buf * env


def choose_pitch_ratio(rng):
    mode = PITCH_MODE.lower()
    if mode == "off" or rng.random() > PITCH_APPLY_CHANCE:
        return 1.0
    if mode == "down":
        return float(rng.uniform(*PITCH_DOWN_RANGE))
    if mode == "up":
        return float(rng.uniform(*PITCH_UP_RANGE))
    if mode == "both":
        return float(rng.uniform(*(PITCH_DOWN_RANGE if rng.random() < 0.5 else PITCH_UP_RANGE)))
    return 1.0


def move_vocal_scrub(slice_buf, rng):
    """Scrubs the user's own vocal syllable back and forth like a DJ baby/chirp scratch."""
    ratio = choose_pitch_ratio(rng)
    base = slice_buf if abs(ratio - 1.0) < 1e-4 else resample_linear(
        slice_buf, max(16, int(round(len(slice_buf) / ratio)))
    )
    fwd1 = apply_micro_fade(warp_turntable_stroke(base, 0.85, 1.35, reverse=False), 28)
    back = apply_micro_fade(warp_turntable_stroke(base, 1.40, 0.80, reverse=True), 28)
    fwd2 = apply_micro_fade(warp_turntable_stroke(base, 0.95, 1.15, reverse=False), 28)

    if rng.random() < 0.45:
        cut = max(12, int(len(fwd1) * 0.65))
        fwd1[cut:] *= 0.0

    return np.concatenate([fwd1, back, fwd2], axis=0)


def move_hook_chop(phrase_buf, rng):
    """Chops a vocal phrase with asymmetric fader cuts and optional pitch drop."""
    ratio = choose_pitch_ratio(rng)
    base = phrase_buf if abs(ratio - 1.0) < 1e-4 else resample_linear(
        phrase_buf, max(24, int(round(len(phrase_buf) / ratio)))
    )
    patterns = [
        [1.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.85, 0.0, 1.0],
    ]
    pat = patterns[int(rng.integers(0, len(patterns)))]
    step_len = max(12, len(base) // len(pat))
    chunks = []
    for i, gain in enumerate(pat):
        start = (i % 2) * (step_len // 2)
        end = min(len(base), start + step_len)
        if end <= start:
            start, end = 0, min(len(base), step_len)
        seg = apply_micro_fade(base[start:end].copy(), 24) * float(gain)
        chunks.append(seg)
    chunks.append(apply_micro_fade(base.copy(), 32))
    return np.concatenate(chunks, axis=0)


def make_tight_vinyl_cue(vinyl_sample, sr, rng, gain_scale=1.0):
    """Extracts a brief, punchy chirp/flare accent from a user vinyl sample."""
    cue_ms = float(rng.uniform(*VINYL_ACCENT_MS))
    target_len = max(32, int(sr * (cue_ms / 1000.0)))
    total = len(vinyl_sample)
    grab_len = min(total, target_len)
    start = int(rng.integers(0, max(1, total - grab_len + 1)))
    seg = vinyl_sample[start : start + grab_len].copy()
    if rng.random() < 0.4:
        seg = seg[::-1].copy()
    return apply_micro_fade(seg, 24) * (VINYL_ACCENT_GAIN * gain_scale)


def process_vocals(audio, sr, vinyl_bank, intensity=None, source_bpm=None, target_bpm=None, seed=None):
    eff_intensity = SCRATCH_INTENSITY if intensity is None else intensity
    eff_src_bpm = SOURCE_BPM if source_bpm is None else source_bpm
    eff_dst_bpm = TARGET_BPM if target_bpm is None else target_bpm

    rng = np.random.default_rng(seed)
    trig_prob, min_cd, max_cd, double_hit, vinyl_gain = resolve_intensity_params(eff_intensity)
    gain_scale = vinyl_gain / max(1e-6, VINYL_ACCENT_GAIN)

    mono = np.mean(np.abs(audio), axis=1) if audio.ndim == 2 else np.abs(audio)

    hop = int(sr * 0.015)
    env = np.array([
        np.sqrt(np.mean(mono[i : i + hop] ** 2))
        for i in range(0, len(mono) - hop, hop)
    ])
    noise_floor = np.percentile(env, 35)
    threshold = max(noise_floor * 2.8, 0.02)

    moves = list(MOVE_WEIGHTS.keys())
    weights = np.array([MOVE_WEIGHTS[m] for m in moves], dtype=np.float64)
    weights /= weights.sum()

    out_chunks = []
    cursor = 0
    cooldown_until = int(sr * rng.uniform(0.4, 1.1))
    chained_pending = False

    while cursor < len(audio):
        frame_idx = cursor // hop
        is_transient = (
            frame_idx > 1
            and frame_idx < len(env) - 1
            and env[frame_idx] > threshold
            and env[frame_idx] > env[frame_idx - 1] * 1.35
        )

        ready = (cursor >= cooldown_until) or chained_pending
        if ready and is_transient and rng.random() < (0.85 if chained_pending else trig_prob):
            move = str(rng.choice(moves, p=weights))

            if move == "vinyl_cue" and vinyl_bank:
                _, v_raw = vinyl_bank[int(rng.integers(0, len(vinyl_bank)))]
                cue = make_tight_vinyl_cue(v_raw, sr, rng, gain_scale=gain_scale)
                out_chunks.append(cue)
                chained_pending = False
                cooldown_until = cursor + pick_cooldown_samples(
                    eff_intensity, sr, eff_src_bpm, min_cd, max_cd, rng
                )
                continue

            if move == "vocal_scrub":
                target_samples = pick_slice_samples("scrub", sr, eff_src_bpm, rng)
                slice_len = min(target_samples, len(audio) - cursor)
                if slice_len > int(sr * 0.03):
                    fx = move_vocal_scrub(audio[cursor : cursor + slice_len], rng)
                    out_chunks.append(fx)
                    cursor += slice_len
                    if not chained_pending and rng.random() < double_hit:
                        chained_pending = True
                        chain_gap = (
                            beats_to_samples(0.25, sr, eff_src_bpm)
                            if (GRID_SNAP and eff_src_bpm and eff_src_bpm > 0)
                            else int(sr * rng.uniform(0.18, 0.38))
                        )
                        cooldown_until = cursor + chain_gap
                    else:
                        chained_pending = False
                        cooldown_until = cursor + pick_cooldown_samples(
                            eff_intensity, sr, eff_src_bpm, min_cd, max_cd, rng
                        )
                    continue

            target_samples = pick_slice_samples("chop", sr, eff_src_bpm, rng)
            slice_len = min(target_samples, len(audio) - cursor)
            if slice_len > int(sr * 0.05):
                fx = move_hook_chop(audio[cursor : cursor + slice_len], rng)
                out_chunks.append(fx)
                cursor += slice_len
                chained_pending = False
                cooldown_until = cursor + pick_cooldown_samples(
                    eff_intensity, sr, eff_src_bpm, min_cd, max_cd, rng
                )
                continue

        step = min(hop, len(audio) - cursor)
        out_chunks.append(audio[cursor : cursor + step])
        cursor += step

    combined = np.concatenate(out_chunks, axis=0)
    return apply_output_bpm(combined, eff_src_bpm, eff_dst_bpm)


def render_file(input_wav, output_wav, vinyl_dir=VINYL_DIR, intensity=None, source_bpm=None, target_bpm=None, seed=None):
    sr, audio, orig_dtype = load_wav_float(input_wav)
    ndim = audio.ndim
    ch = audio.shape[1] if audio.ndim == 2 else 1
    vinyl_bank = load_vinyl_bank(vinyl_dir, sr, ndim, ch)
    eff_i = SCRATCH_INTENSITY if intensity is None else intensity
    eff_src = SOURCE_BPM if source_bpm is None else source_bpm
    eff_dst = TARGET_BPM if target_bpm is None else target_bpm
    print(
        f"[{Path(input_wav).name}] INTENSITY={eff_i:.2f} | PITCH={PITCH_MODE} | "
        f"BPM={eff_src}->{eff_dst} | Vinyl={len(vinyl_bank)}"
    )
    processed = process_vocals(
        audio, sr, vinyl_bank,
        intensity=eff_i, source_bpm=eff_src, target_bpm=eff_dst, seed=seed
    )
    save_wav_float(output_wav, sr, processed, orig_dtype)
    print(f"Saved {output_wav} ({len(processed)/sr:.2f}s)")
    return output_wav


def render_batch(input_wav, out_dir=OUTPUT_DIR, vinyl_dir=VINYL_DIR, source_bpm=None, target_bpm=None):
    stem = Path(input_wav).stem
    out_folder = Path(out_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    rendered = []
    for label, (preset_intensity, preset_seed) in BATCH_PRESETS.items():
        dest = out_folder / f"{stem}_{label}.wav"
        render_file(
            input_wav=input_wav,
            output_wav=str(dest),
            vinyl_dir=vinyl_dir,
            intensity=preset_intensity,
            source_bpm=source_bpm,
            target_bpm=target_bpm,
            seed=preset_seed,
        )
        rendered.append(str(dest))
    return rendered


def parse_args():
    parser = argparse.ArgumentParser(description="Chopped & screwed vocal scratch lab")
    parser.add_argument("--input", default=INPUT_WAV, help="Input vocal WAV path")
    parser.add_argument("--output", default=OUTPUT_WAV, help="Output WAV path")
    parser.add_argument("--out-dir", default=OUTPUT_DIR, help="Output folder for batch renders")
    parser.add_argument("--vinyl-dir", default=VINYL_DIR, help="Vinyl samples directory")
    parser.add_argument("--intensity", type=float, default=None, help="Override SCRATCH_INTENSITY (0.0-1.0)")
    parser.add_argument("--source-bpm", type=float, default=None, help="Override SOURCE_BPM")
    parser.add_argument("--target-bpm", type=float, default=None, help="Override TARGET_BPM")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    parser.add_argument("--batch", action="store_true", help="Render sparse/balanced/heavy DAW variations into out-dir")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.batch:
        render_batch(
            input_wav=args.input,
            out_dir=args.out_dir,
            vinyl_dir=args.vinyl_dir,
            source_bpm=args.source_bpm,
            target_bpm=args.target_bpm,
        )
    else:
        eff_seed = SEED if args.seed is None else args.seed
        render_file(
            input_wav=args.input,
            output_wav=args.output,
            vinyl_dir=args.vinyl_dir,
            intensity=args.intensity,
            source_bpm=args.source_bpm,
            target_bpm=args.target_bpm,
            seed=eff_seed,
        )
