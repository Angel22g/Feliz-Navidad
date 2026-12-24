"""music.py — Synthesized celesta / music-box soundtrack and hearth crackle.

Pure NumPy synthesizer producing a seamless 30-second stereo WAV loop
inspired by classic holiday music-box lullabies (G major).
"""

from __future__ import annotations

import math
import os
import wave

import numpy as np

SR = 44100
LOOP = 30.0
T_BEAT = 0.56
SLOW_FROM = 36.0
SLOW_OVER = 0.045

T_START = 0.70
T_STAR = 7.40
T_FIRE = 9.00
T_POP = 18.20
T_CODA = 22.00
T_LAST = 27.60
NB = 88

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# (beats_duration, note_name_or_rest, section)
# Delicate rising G-major spark intro -> Noche de Paz (Silent Night) -> fading coda
INTRO = (
    "0.60:G4 0.55:B4 0.55:D5 0.55:G5 0.55:F#5 0.50:A5 0.50:D5 0.50:F#5 "
    "0.50:E5 0.45:G5 0.45:B4 0.45:E5 0.45:C5 0.45:E5 0.45:G5 0.45:A5 "
    "0.45:B5 0.45:A5 0.45:G5 0.45:F#5 0.45:G5 0.45:A5 0.45:B5 0.45:C6"
)

CHORUS = (
    "1.15:D5 0.45:E5 0.85:D5 1.75:B4 "
    "1.15:D5 0.45:E5 0.85:D5 1.75:B4 "
    "1.25:A5 0.70:A5 1.85:F#5 "
    "1.25:G5 0.70:G5 1.85:D5 "
    "1.05:E5 0.60:E5 0.90:G5 0.42:F#5 0.70:E5 "
    "1.05:D5 0.45:E5 0.78:D5 1.80:B4"
)

CODA = (
    "0.95:A5 0.75:F#5 0.95:G5 0.85:D5 0.90:B4 1.25:G4 1.55:G5"
)

# Gentle warm bass accompaniment paired to beat positions in the chorus
BASS_EVENTS = [
    (12.2, "G3", 0.30),
    (14.5, "G3", 0.25),
    (16.8, "G3", 0.30),
    (19.1, "G3", 0.25),
    (21.0, "D3", 0.32),
    (22.9, "D3", 0.24),
    (24.8, "G3", 0.32),
    (26.7, "G3", 0.24),
    (28.6, "C3", 0.30),
    (30.2, "C3", 0.22),
    (32.2, "G3", 0.30),
    (34.5, "D3", 0.24),
    (36.3, "G3", 0.26),
]


def hz(name: str) -> float:
    """Convert scientific pitch notation like 'F#5' to frequency in Hz."""
    base = STEPS[name[0]]
    acc = 1 if "#" in name else (-1 if "b" in name else 0)
    octave = int(name[-1])
    semis = base + acc + 12 * (octave - 4) - 9  # relative to A4
    return 440.0 * (2.0 ** (semis / 12.0))


def when(beat: float) -> float:
    """Beats -> seconds. Steady until the end, then gently ritardando."""
    over = max(beat - SLOW_FROM, 0.0)
    return T_START + T_BEAT * (beat + SLOW_OVER * over * over)


def melody() -> list[tuple[float, float, str, str]]:
    """Return list of (time_sec, duration_beats, note_name, section)."""
    out: list[tuple[float, float, str, str]] = []
    beat = 0.0
    for part, tune in (("intro", INTRO), ("chorus", CHORUS), ("coda", CODA)):
        for tok in tune.replace("\n", " ").split():
            dur_s, name = tok.split(":")
            dur = float(dur_s)
            out.append((when(beat), dur, name, part))
            beat += dur
    return out


MELODY = melody()


def tine(f: float, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """One plucked music-box tine: warm bell fundamental, overtones, and tiny click."""
    ring = float(np.clip(1.30 * (523.0 / max(f, 80.0)) ** 0.42, 0.75, 2.8)) * scale
    n = int(SR * min(ring * 3.8, 4.6))
    t = np.arange(n, dtype=np.float32) / SR
    w = 2.0 * math.pi * f * t

    y = 0.62 * np.sin(w) * np.exp(-t / (ring * 0.92))
    y += 0.22 * np.sin(w * 2.002 + 0.8) * np.exp(-t / (ring * 0.55))
    y += 0.11 * np.sin(w * 3.01 + 0.4) * np.exp(-t / (ring * 0.30))
    y += 0.05 * np.sin(w * 5.40 + 1.1) * np.exp(-t / (ring * 0.075))
    if 8.9 * f < 0.46 * SR:
        y += 0.03 * np.sin(w * 8.90 + 0.3) * np.exp(-t / 0.022)

    # Soft mechanical pin attack
    attack = 1.0 - np.exp(-t / 0.0028)
    y *= attack
    click_n = min(int(0.004 * SR), n)
    y[:click_n] += 0.025 * rng.normal(0.0, 1.0, click_n).astype(np.float32) * np.exp(
        -np.arange(click_n, dtype=np.float32) / (0.0009 * SR)
    )
    return y.astype(np.float32)


def shape(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Smooth band-pass filter in frequency domain."""
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    mask = np.clip((freqs - lo) / max(lo * 0.5, 1.0), 0.0, 1.0)
    mask *= np.clip((hi - freqs) / max(hi * 0.35, 1.0), 0.0, 1.0)
    return np.fft.irfft(X * mask, n=len(x)).astype(np.float32)


def build_score() -> list[tuple[float, str, float, float]]:
    """Build full score: (time_sec, note_name, velocity, ring_scale)."""
    notes: list[tuple[float, str, float, float]] = []
    # Main melody
    for t, dur, name, part in MELODY:
        if t < LOOP - 0.6:
            vel = 0.72 if part == "intro" else (0.90 if part == "chorus" else 0.70)
            rscale = 0.85 if part == "intro" else 1.15
            notes.append((t, name, vel, rscale))

    # Star burst sparkle cascade right when the spark hits the tree topper
    shimmer = ["B5", "D6", "G6", "B6", "D7", "G6", "B5"]
    for k, name in enumerate(shimmer):
        notes.append((T_STAR + 0.03 + 0.085 * k, name, 0.34 - 0.025 * k, 1.35))

    # Warm harmonic bass tines during the main lullaby
    for beat, name, vel in BASS_EVENTS:
        t = when(beat)
        if t < LOOP - 1.2:
            notes.append((t, name, vel, 1.45))

    return sorted(notes, key=lambda item: item[0])


def music_box(rng: np.random.Generator) -> np.ndarray:
    """Render stereo music-box performance."""
    n = int(LOOP * SR)
    out = np.zeros((2, n), dtype=np.float32)
    cache: dict[tuple[str, float], np.ndarray] = {}

    for t, name, vel, rscale in build_score():
        key = (name, rscale)
        if key not in cache:
            cache[key] = tine(hz(name), rng, rscale)
        y = cache[key] * float(vel * (0.92 + 0.14 * rng.random()))
        i = int((t + rng.normal(0.0, 0.003)) * SR)
        if i < 0 or i >= n:
            continue
        f = hz(name)
        pan = float(np.clip(0.50 + 0.24 * math.log2(f / 650.0) / 1.8, 0.18, 0.82))
        seg = slice(i, min(i + len(y), n))
        m = seg.stop - seg.start
        angle = pan * math.pi * 0.5
        out[0, seg] += y[:m] * math.cos(angle)
        out[1, seg] += y[:m] * math.sin(angle)

    return out


def crackle(rng: np.random.Generator) -> np.ndarray:
    """Warm fireplace rumble, soft ember ticks, and the cozy log pop at T_POP."""
    n = int(LOOP * SR)
    t = np.arange(n, dtype=np.float32) / SR

    # Fire envelope matches livingroom.py story()
    up = np.clip((t - T_FIRE) / 1.6, 0.0, 1.0)
    up = up * up * (3.0 - 2.0 * up)
    down = np.clip((T_LAST - t) / 4.2, 0.0, 1.0)
    down = down * down * (3.0 - 2.0 * down)
    env = up * down

    # Low soft hearth rumble
    brown = np.cumsum(rng.normal(0.0, 1.0, n).astype(np.float32))
    brown = shape(brown, 45.0, 260.0)
    brown /= max(float(np.max(np.abs(brown))), 1e-6)
    bed = 0.055 * brown * env

    # Delicate sparse wood crackles
    ticks = np.zeros(n, dtype=np.float32)
    num_ticks = 95
    pos = rng.integers(int(T_FIRE * SR), int((T_LAST - 1.5) * SR), size=num_ticks)
    for p in pos:
        ln = min(int(rng.uniform(0.004, 0.016) * SR), n - p)
        if ln <= 1:
            continue
        burst = rng.normal(0.0, 1.0, ln).astype(np.float32)
        burst *= np.exp(-np.arange(ln, dtype=np.float32) / (0.0022 * SR))
        ticks[p : p + ln] += burst * float(rng.uniform(0.06, 0.22))
    ticks = shape(ticks, 900.0, 5200.0) * env

    # Signature log pop at T_POP (when the cat flicks its ear!)
    pop_i = int(T_POP * SR)
    pop_ln = int(0.045 * SR)
    if pop_i + pop_ln < n:
        pt = np.arange(pop_ln, dtype=np.float32) / SR
        pop = (
            0.35 * np.sin(2.0 * math.pi * 185.0 * pt) * np.exp(-pt / 0.012)
            + 0.28 * rng.normal(0.0, 1.0, pop_ln).astype(np.float32) * np.exp(-pt / 0.005)
        )
        ticks[pop_i : pop_i + pop_ln] += pop * 0.85

    left = bed + ticks * 0.72
    right = bed * 0.96 + ticks * 0.62
    return np.stack([left, right], axis=0)


def reverb(stereo: np.ndarray) -> np.ndarray:
    """Gentle warm wooden living-room reverb using multi-tap echoes."""
    out = stereo.copy()
    taps = [
        (0.041, 0.22, True),
        (0.083, 0.16, False),
        (0.137, 0.12, True),
        (0.211, 0.08, False),
        (0.319, 0.05, True),
    ]
    n = stereo.shape[1]
    for delay_s, gain, swap in taps:
        d = int(delay_s * SR)
        if d >= n:
            continue
        if swap:
            out[0, d:] += gain * stereo[1, :-d]
            out[1, d:] += gain * stereo[0, :-d]
        else:
            out[0, d:] += gain * stereo[0, :-d]
            out[1, d:] += gain * stereo[1, :-d]
    return out


def render_wav(path: str | None = None) -> str:
    """Synthesize and save christmas.wav in the project folder."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "christmas.wav")
    rng = np.random.default_rng(20261225)
    audio = reverb(music_box(rng)) + crackle(rng)

    # Gentle fade in & out for seamless loop
    n = audio.shape[1]
    fi = int(0.18 * SR)
    fo = int(1.25 * SR)
    audio[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    audio[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    # Soft normalize
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio * (0.86 / peak)

    pcm = np.clip(audio.T * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return path


def timeline_payload() -> dict:
    """Export timing & melody metadata consumed by the live visualizer."""
    return {
        "loop": LOOP,
        "nb": NB,
        "tStart": T_START,
        "tStar": T_STAR,
        "tFire": T_FIRE,
        "tPop": T_POP,
        "tCoda": T_CODA,
        "tLast": T_LAST,
        "notes": [
            {"t": round(t, 4), "dur": round(dur, 4), "note": name, "section": part}
            for t, dur, name, part in MELODY
            if t < LOOP - 0.5
        ],
    }


if __name__ == "__main__":
    out_file = render_wav()
    print(f"Generated {out_file} ({LOOP:.1f}s, {len(MELODY)} melody notes)")
