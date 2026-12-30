#!/usr/bin/env python3
# coding: utf-8
"""Unified Probabilistic Audio Augmentation Engine for Central Vietnamese ASR.

Turns clean TTS API outputs (VieNeu / Vbee) into realistic field/handheld-recording-style
ASR training audio with balanced voice-to-noise loudness (speech does NOT overpower noise):

  1. Speech Time-Stretching ("Kéo ngắn / kéo dài đủ kiểu" — Praat TD-PSOLA, zero metallic artifacts):
     - 15% very_fast  : 0.74x - 0.84x (nói gấp / kéo ngắn rõ)
     - 20% fast       : 0.85x - 0.94x (nói hơi nhanh)
     - 20% normal     : 0.95x - 1.05x (nhịp bình thường)
     - 25% slow       : 1.08x - 1.22x (kéo dài chậm tự nhiên)
     - 20% very_slow  : 1.23x - 1.40x (kéo dài sâu / nói chậm)
     - 65% probability of non-uniform clause-level speed swings (Praat DurationTier 0.84x - 1.22x)

  2. Voice Warping / Distortion ("Méo giọng đủ kiểu" — Praat Formant/Pitch + Vocal/Device FX):
     - 20% none           : giữ nguyên màu giọng gốc
     - 20% heavy_central  : méo trầm nặng + nén phẳng thanh điệu Bắc Trung Bộ (F0 range 0.50-0.72)
     - 15% deep_baritone  : méo giọng trầm ồm/đục (formant 0.80-0.88, pitch x0.76-0.87)
     - 15% child_thin     : méo giọng cao/mỏng kiểu trẻ em (formant 1.12-1.24, pitch x1.18-1.34)
     - 15% hoarse_nasal   : méo khàn dây thanh + cộng hưởng mũi/hộp nhẹ
     - 15% iot_compressed : méo kiểu mic/loa IoT (bandpass 220-4200Hz + nén codec Opus + bão hòa mềm)
     * NO artificial mic static hiss / 50Hz electrical buzz!

  3. Natural Recording Presence & Room Space ("Kiểu ghi âm đời thực"):
     - Softens close-mic studio brightness/boominess so speech sits naturally inside the room
     - 70% probability of natural small/medium room early reflections (wet 12% - 26%, RT60 0.16 - 0.34s)

  4. Diverse Multi-Layer Real Environmental Ambience (`noise_bank/` — balanced recording SNR):
     -  5% clean (0 layers — quiet room)
     - 30% 1 ambient layer        (SNR 5.5 - 11.5 dB — speech moderately above noise, realistic recording)
     - 35% 2 overlapping layers   (combined SNR 4.5 - 10.0 dB)
     - 20% 3 overlapping layers   (combined SNR 3.5 -  9.0 dB)
     - 10% 4 overlapping layers   (combined SNR 3.0 -  8.0 dB)
     * Drawn uniformly across distinct real-world groups (cafe, crowd, traffic, nature, home, animals).
"""

from __future__ import annotations

import argparse
import io
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, iirpeak, sosfilt, tf2sos

try:
    import parselmouth
    from parselmouth.praat import call as praat_call

    HAS_PRAAT = True
except ImportError:
    HAS_PRAAT = False

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

# ==============================================================================
# PROBABILISTIC FREQUENCY TABLES (Tùy chỉnh tỷ lệ % tạo độ đa dạng dữ liệu)
# ==============================================================================
SPEED_FREQ: Dict[str, float] = {
    "very_fast": 0.15,  # 0.74x - 0.84x (kéo ngắn / nói gấp)
    "fast": 0.20,       # 0.85x - 0.94x (hơi nhanh)
    "normal": 0.20,     # 0.95x - 1.05x (bình thường)
    "slow": 0.25,       # 1.08x - 1.22x (kéo dài tự nhiên)
    "very_slow": 0.20,  # 1.23x - 1.40x (kéo dài sâu / nói chậm)
}
NON_UNIFORM_STRETCH_PROB: float = 0.65  # 65% có biến thiên nhanh-chậm không đều giữa các vế câu

WARP_FREQ: Dict[str, float] = {
    "none": 0.20,            # Giữ nguyên màu giọng gốc
    "heavy_central": 0.20,   # Méo trầm nặng + nén phẳng thanh điệu Bắc Trung Bộ
    "deep_baritone": 0.15,   # Méo giọng trầm ồm / đục
    "child_thin": 0.15,      # Méo cao / mỏng kiểu trẻ em
    "hoarse_nasal": 0.15,    # Méo khàn dây thanh + nghẹt mũi nhẹ
    "iot_compressed": 0.15,  # Méo thiết bị IoT / điện thoại (bandpass + nén Opus + overdrive mềm)
}

AMBIENT_LAYER_FREQ: Dict[int, float] = {
    0: 0.05,  #  5% phòng yên tĩnh (không tạp âm)
    1: 0.30,  # 30% 1 lớp tạp âm môi trường
    2: 0.35,  # 35% 2 lớp tạp âm khác nguồn chồng nhau
    3: 0.20,  # 20% 3 lớp tạp âm chồng nhau
    4: 0.10,  # 10% 4 lớp tạp âm chồng nhau
}

ROOM_REVERB_PROB: float = 0.70  # 70% có độ vang/không gian phòng tự nhiên kiểu ghi âm


def _weighted_choice(rng: np.random.Generator, weights_map: Dict[Any, float]) -> Any:
    keys = list(weights_map.keys())
    probs = np.array([weights_map[k] for k in keys], dtype=np.float64)
    probs /= probs.sum()
    return keys[int(rng.choice(len(keys), p=probs))]


def _norm_rms(y: np.ndarray) -> np.ndarray:
    return (y / max(float(np.sqrt(np.mean(y * y) + 1e-12)), 1e-6)).astype(np.float32)


def _fit_length(y: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    if len(y) < target_len:
        unit = np.concatenate([y, y[::-1]])
        reps = int(math.ceil(target_len / max(1, len(unit)))) + 1
        y = np.tile(unit, reps)
    start = int(rng.integers(0, max(1, len(y) - target_len + 1)))
    return y[start : start + target_len].astype(np.float32)


class AmbientBank:
    """Indexes real environmental ambient audio files grouped by source subfolder
    so multi-layer mixing combines DISTINCT real-world environments uniformly."""

    def __init__(self, noise_dirs: Optional[List[str | Path]] = None, sr: int = 16000) -> None:
        self.sr = sr
        self.groups: Dict[str, List[Path]] = defaultdict(list)
        self.all_files: List[Path] = []

        for d in noise_dirs or []:
            p = Path(d)
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                self.groups[p.parent.name].append(p)
                self.all_files.append(p)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and f.suffix.lower() in AUDIO_EXTS and "__MACOSX" not in f.parts:
                        rel = f.relative_to(p)
                        grp = rel.parts[0] if len(rel.parts) > 1 else p.name
                        self.groups[grp].append(f)
                        self.all_files.append(f)

    def _load_clip(self, path: Path) -> Optional[np.ndarray]:
        try:
            y, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            if len(y) < int(orig_sr * 0.25):
                return None
            if orig_sr != self.sr:
                y = librosa.resample(y, orig_sr=orig_sr, target_sr=self.sr).astype(np.float32)
            return y.astype(np.float32)
        except Exception:
            return None

    def _fallback_organic_ambient(self, n_samples: int, rng: np.random.Generator) -> Tuple[np.ndarray, str]:
        white = rng.standard_normal(n_samples).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / self.sr)
        pink = np.fft.irfft(spec / (np.maximum(freqs, 20.0) ** 0.6), n=n_samples).astype(np.float32)
        t = np.arange(n_samples, dtype=np.float32) / self.sr
        swell = 1.0 + 0.22 * np.sin(2.0 * np.pi * float(rng.uniform(0.25, 0.55)) * t + float(rng.uniform(0, 6.28)))
        return _norm_rms((pink * swell).astype(np.float32)), "fallback_organic_room"

    def build_multi_layer_ambient(
        self, n_samples: int, num_layers: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, List[str]]:
        """Mix `num_layers` distinct real environmental clips sampled uniformly across groups."""
        if num_layers <= 0:
            return np.zeros(n_samples, dtype=np.float32), []
        if not self.all_files:
            bed, name = self._fallback_organic_ambient(n_samples, rng)
            return bed, [name]

        group_names = list(self.groups.keys())
        rng.shuffle(group_names)
        chosen_paths: List[Path] = []
        used_paths = set()

        for grp in group_names:
            if len(chosen_paths) >= num_layers:
                break
            candidates = self.groups[grp]
            pick = candidates[int(rng.integers(0, len(candidates)))]
            chosen_paths.append(pick)
            used_paths.add(pick)

        # Pick remaining layers uniformly by group first (prevents large folders dominating)
        tries = 0
        while len(chosen_paths) < num_layers and tries < 30:
            tries += 1
            grp = group_names[int(rng.integers(0, len(group_names)))]
            candidates = self.groups[grp]
            pick = candidates[int(rng.integers(0, len(candidates)))]
            if pick not in used_paths or len(self.all_files) <= num_layers:
                chosen_paths.append(pick)
                used_paths.add(pick)

        combined = np.zeros(n_samples, dtype=np.float32)
        used_names: List[str] = []

        for idx, path in enumerate(chosen_paths):
            clip = self._load_clip(path)
            if clip is None:
                continue
            if idx == 0 or rng.random() < 0.55:
                seg = _norm_rms(_fit_length(clip, n_samples, rng))
                weight = float(rng.uniform(0.55, 0.85)) if idx == 0 else float(rng.uniform(0.28, 0.56))
                combined += seg * weight
            else:
                ev_len = min(len(clip), int(rng.uniform(0.35, 0.85) * n_samples))
                if ev_len > int(0.35 * self.sr):
                    ev_start = int(rng.integers(0, max(1, n_samples - ev_len)))
                    seg_ev = _norm_rms(clip[:ev_len]) * np.hanning(ev_len).astype(np.float32)
                    weight = float(rng.uniform(0.26, 0.52))
                    combined[ev_start : ev_start + ev_len] += seg_ev * weight
                else:
                    seg = _norm_rms(_fit_length(clip, n_samples, rng))
                    combined += seg * float(rng.uniform(0.26, 0.48))
            used_names.append(f"{path.parent.name}/{path.name}")

        if not used_names:
            bed, name = self._fallback_organic_ambient(n_samples, rng)
            return bed, [name]
        return _norm_rms(combined), used_names


def _praat_stretch_and_warp(
    y: np.ndarray,
    sr: int,
    duration_factor: float,
    formant_shift_ratio: float,
    pitch_median_scale: float,
    pitch_range_factor: float,
    non_uniform: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Clean time-domain TD-PSOLA stretching & formant/pitch warping via Praat."""
    if not HAS_PRAAT:
        out = y.astype(np.float32)
        if abs(duration_factor - 1.0) > 0.02 and len(out) > 512:
            out = librosa.effects.time_stretch(out, rate=1.0 / duration_factor).astype(np.float32)
        if abs(pitch_median_scale - 1.0) > 0.02 and len(out) > 512:
            semitones = 12.0 * math.log2(max(0.5, pitch_median_scale))
            out = librosa.effects.pitch_shift(out, sr=sr, n_steps=semitones).astype(np.float32)
        return out

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
    f0_vals = pitch_obj.selected_array["frequency"]
    voiced = f0_vals[f0_vals > 0]
    orig_median_f0 = float(np.median(voiced)) if len(voiced) > 3 else 180.0
    new_pitch_median = max(75.0, min(420.0, orig_median_f0 * pitch_median_scale))

    warped_snd = praat_call(
        snd,
        "Change gender",
        75.0,
        500.0,
        float(formant_shift_ratio),
        float(new_pitch_median),
        float(pitch_range_factor),
        float(duration_factor),
    )

    if non_uniform and warped_snd.get_total_duration() >= 1.0:
        total_dur = warped_snd.get_total_duration()
        manip = praat_call(warped_snd, "To Manipulation", 0.01, 75.0, 500.0)
        dur_tier = praat_call(manip, "Extract duration tier")
        n_pts = int(rng.integers(3, 7))
        for t_pt in np.linspace(0.08 * total_dur, 0.92 * total_dur, n_pts):
            praat_call(dur_tier, "Add point", float(t_pt), float(rng.uniform(0.84, 1.22)))
        praat_call([manip, dur_tier], "Replace duration tier")
        warped_snd = praat_call(manip, "Get resynthesis (overlap-add)")

    return warped_snd.values[0].astype(np.float32)


def _apply_recording_presence(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """De-studio speech slightly so it sounds captured at realistic phone/mic distance (30-100cm)
    rather than hyper-crisp close-mic studio vocals pasted over background noise."""
    nyq = 0.5 * sr
    hp_hz = float(rng.uniform(105.0, 175.0))
    lp_hz = float(rng.uniform(5000.0, 6800.0))
    sos_hp = butter(2, hp_hz / nyq, btype="high", output="sos")
    sos_lp = butter(2, min(lp_hz, nyq - 100.0) / nyq, btype="low", output="sos")
    filtered = sosfilt(sos_lp, sosfilt(sos_hp, y.astype(np.float32))).astype(np.float32)
    # Blend mostly distance-filtered speech with a touch of original body
    mix = float(rng.uniform(0.75, 0.95))
    return (mix * filtered + (1.0 - mix) * y.astype(np.float32)).astype(np.float32)


def _apply_vocal_roughness_and_nasal(
    y: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    hoarseness: float,
    nasal_resonance: bool = False,
) -> np.ndarray:
    """Apply subtle vocal hoarseness (glottal shimmer/breathiness) and optional nasal/boxy vocal-tract color."""
    out = y.astype(np.float32)
    if hoarseness > 0.01:
        t = np.arange(len(out), dtype=np.float32) / sr
        shimmer = 1.0 + hoarseness * 0.24 * np.sin(2.0 * np.pi * float(rng.uniform(22.0, 50.0)) * t)
        win = max(16, int(sr * 0.015))
        env = np.sqrt(np.convolve(out * out, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
        turb = rng.standard_normal(len(out)).astype(np.float32)
        sos_t = butter(2, [1200.0 / (0.5 * sr), 4600.0 / (0.5 * sr)], btype="bandpass", output="sos")
        turb = _norm_rms(sosfilt(sos_t, turb).astype(np.float32))
        out = (out * shimmer + turb * env * (hoarseness * 0.16)).astype(np.float32)

    if nasal_resonance:
        nyq = 0.5 * sr
        f0_nasal = float(rng.uniform(850.0, 1350.0))
        b_pk, a_pk = iirpeak(f0_nasal / nyq, Q=3.2)
        sos_pk = tf2sos(b_pk, a_pk)
        nasal_sig = sosfilt(sos_pk, out).astype(np.float32)
        sos_lp = butter(2, float(rng.uniform(3600.0, 4800.0)) / nyq, btype="low", output="sos")
        out = sosfilt(sos_lp, 0.72 * out + 0.32 * nasal_sig).astype(np.float32)
    return out


def _apply_iot_device_distortion(
    y: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    bandpass: Tuple[float, float],
    use_opus: bool = True,
    soft_overdrive: float = 0.0,
) -> Tuple[np.ndarray, bool]:
    """Realistic IoT/phone/Bluetooth distortion AFTER mixing ambient noise (zero fake static hiss)."""
    out = y.astype(np.float32)
    nyq = 0.5 * sr
    lo = max(60.0, bandpass[0])
    hi = min(bandpass[1], nyq - 50.0)
    sos_bp = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    out = sosfilt(sos_bp, out).astype(np.float32)

    if soft_overdrive > 0.01:
        peak = max(float(np.max(np.abs(out))), 1e-6)
        drive = 1.0 + soft_overdrive * 2.2
        out = (np.tanh((out / peak) * drive) / math.tanh(drive)) * peak
        out = out.astype(np.float32)

    opus_applied = False
    if use_opus and sr in (8000, 12000, 16000, 24000, 48000):
        try:
            buf = io.BytesIO()
            sf.write(buf, out, sr, format="OGG", subtype="OPUS")
            buf.seek(0)
            decoded, dec_sr = sf.read(buf, dtype="float32", always_2d=False)
            if dec_sr != sr:
                decoded = librosa.resample(decoded, orig_sr=dec_sr, target_sr=sr).astype(np.float32)
            if len(decoded) >= len(out):
                out = decoded[: len(out)].astype(np.float32)
            else:
                out = np.pad(decoded, (0, len(out) - len(decoded))).astype(np.float32)
            opus_applied = True
        except Exception:
            opus_applied = False

    return out, opus_applied


def _apply_light_room_reflections(
    y: np.ndarray, sr: int, rng: np.random.Generator, wet_mix: float, rt60: float
) -> np.ndarray:
    """Natural room early reflections so voice sits realistically inside an indoor/outdoor recording."""
    if wet_mix <= 0.01:
        return y
    rir_len = max(256, int(sr * min(rt60, 0.45)))
    t = np.arange(rir_len, dtype=np.float32) / sr
    rir = rng.standard_normal(rir_len).astype(np.float32) * np.exp(-6.9078 * t / max(rt60, 0.10)) * 0.24
    rir[0] = 1.0
    for ms in (4.5, 9.0, 14.5, 21.0, 29.0):
        idx = int(sr * ms / 1000.0)
        if idx < rir_len:
            rir[idx] += float(rng.uniform(0.12, 0.28)) * (1.0 if rng.random() > 0.5 else -1.0)
    sos = butter(2, 3800.0 / (0.5 * sr), btype="low", output="sos")
    rir = sosfilt(sos, rir).astype(np.float32)
    rir /= max(float(np.sqrt(np.sum(rir * rir))), 1e-6)
    wet = fftconvolve(y, rir, mode="full")[: len(y)].astype(np.float32)
    d_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    w_rms = float(np.sqrt(np.mean(wet * wet) + 1e-12))
    if w_rms > 1e-6:
        wet *= d_rms / w_rms
    return ((1.0 - wet_mix) * y + wet_mix * wet).astype(np.float32)


def augment_waveform(
    y: np.ndarray,
    sr: int,
    ambient_bank: AmbientBank,
    rng: np.random.Generator,
    force_warp: Optional[str] = None,
    force_speed: Optional[str] = None,
    force_ambient_layers: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Randomly augment 1 waveform into a realistic field-recording-style final audio."""
    out, _ = librosa.effects.trim(np.asarray(y, dtype=np.float32), top_db=35)
    if len(out) < int(sr * 0.25):
        out = np.asarray(y, dtype=np.float32)
    out = out - float(np.mean(out))

    # --- 1. Sample Speed / Stretching mode (kéo ngắn dài đủ kiểu) ---
    speed_mode = force_speed or _weighted_choice(rng, SPEED_FREQ)
    if speed_mode == "very_fast":
        dur_factor = float(rng.uniform(0.74, 0.84))
    elif speed_mode == "fast":
        dur_factor = float(rng.uniform(0.85, 0.94))
    elif speed_mode == "slow":
        dur_factor = float(rng.uniform(1.08, 1.22))
    elif speed_mode == "very_slow":
        dur_factor = float(rng.uniform(1.23, 1.40))
    else:  # normal
        dur_factor = float(rng.uniform(0.95, 1.05))
    non_uniform = bool(rng.random() < NON_UNIFORM_STRETCH_PROB)

    # --- 2. Sample Voice Warping / Distortion mode ("Méo giọng đủ kiểu") ---
    warp_mode = force_warp or _weighted_choice(rng, WARP_FREQ)
    hoarseness = 0.0
    nasal_resonance = False
    iot_bandpass: Optional[Tuple[float, float]] = None
    soft_overdrive = 0.0

    if warp_mode == "heavy_central":
        formant_ratio = float(rng.uniform(0.87, 0.94))
        pitch_scale = float(rng.uniform(0.86, 0.95))
        pitch_range = float(rng.uniform(0.50, 0.72))  # Nén phẳng F0 kiểu Bắc Trung Bộ
        hoarseness = float(rng.uniform(0.06, 0.16))
    elif warp_mode == "deep_baritone":
        formant_ratio = float(rng.uniform(0.80, 0.88))
        pitch_scale = float(rng.uniform(0.76, 0.87))
        pitch_range = float(rng.uniform(0.78, 1.00))
        hoarseness = float(rng.uniform(0.04, 0.12))
    elif warp_mode == "child_thin":
        formant_ratio = float(rng.uniform(1.12, 1.24))
        pitch_scale = float(rng.uniform(1.18, 1.34))
        pitch_range = float(rng.uniform(0.85, 1.12))
    elif warp_mode == "hoarse_nasal":
        formant_ratio = float(rng.uniform(0.88, 1.10))
        pitch_scale = float(rng.uniform(0.88, 1.10))
        pitch_range = float(rng.uniform(0.70, 1.05))
        hoarseness = float(rng.uniform(0.16, 0.32))
        nasal_resonance = True
    elif warp_mode == "iot_compressed":
        formant_ratio = float(rng.uniform(0.92, 1.08))
        pitch_scale = float(rng.uniform(0.92, 1.08))
        pitch_range = float(rng.uniform(0.72, 1.04))
        iot_bandpass = (float(rng.uniform(220.0, 320.0)), float(rng.uniform(3400.0, 4200.0)))
        soft_overdrive = float(rng.uniform(0.15, 0.45)) if rng.random() < 0.70 else 0.0
    else:  # none
        formant_ratio = float(rng.uniform(0.98, 1.02))
        pitch_scale = float(rng.uniform(0.98, 1.02))
        pitch_range = float(rng.uniform(0.94, 1.04))

    out = _praat_stretch_and_warp(
        out,
        sr=sr,
        duration_factor=dur_factor,
        formant_shift_ratio=formant_ratio,
        pitch_median_scale=pitch_scale,
        pitch_range_factor=pitch_range,
        non_uniform=non_uniform,
        rng=rng,
    )

    if hoarseness > 0.0 or nasal_resonance:
        out = _apply_vocal_roughness_and_nasal(
            out, sr, rng, hoarseness=hoarseness, nasal_resonance=nasal_resonance
        )

    # --- 3. Natural handheld/room recording presence & reflections ---
    out = _apply_recording_presence(out, sr, rng)

    use_reverb = bool(rng.random() < ROOM_REVERB_PROB)
    reverb_wet = float(rng.uniform(0.12, 0.26)) if use_reverb else 0.0
    reverb_rt60 = float(rng.uniform(0.16, 0.34)) if use_reverb else 0.0
    if use_reverb:
        out = _apply_light_room_reflections(out, sr, rng, wet_mix=reverb_wet, rt60=reverb_rt60)

    # --- 4. Multi-Layer Real Environmental Ambience with realistic recording SNR ---
    # Giảm độ chênh lệch giọng so với tạp âm (nghe kiểu ghi âm thật, giọng không quá to đè noise)
    num_layers = (
        int(force_ambient_layers)
        if force_ambient_layers is not None
        else int(_weighted_choice(rng, AMBIENT_LAYER_FREQ))
    )
    pad_l = int(float(rng.uniform(0.20, 0.45)) * sr)
    pad_r = int(float(rng.uniform(0.20, 0.50)) * sr)
    # Compute active speech RMS (ignoring quiet pauses) for accurate perceived SNR
    abs_out = np.abs(out)
    active_mask = abs_out > (0.12 * float(np.max(abs_out) + 1e-8))
    speech_rms = (
        float(np.sqrt(np.mean(out[active_mask] ** 2) + 1e-12))
        if np.any(active_mask)
        else float(np.sqrt(np.mean(out * out) + 1e-12))
    )
    padded = np.concatenate([np.zeros(pad_l, dtype=np.float32), out, np.zeros(pad_r, dtype=np.float32)])

    ambient_sources: List[str] = []
    snr_db: Optional[float] = None
    if num_layers > 0:
        if num_layers == 1:
            snr_db = float(rng.uniform(5.5, 11.5))
        elif num_layers == 2:
            snr_db = float(rng.uniform(4.5, 10.0))
        elif num_layers == 3:
            snr_db = float(rng.uniform(3.5, 9.0))
        else:
            snr_db = float(rng.uniform(3.0, 8.0))
        amb_bed, ambient_sources = ambient_bank.build_multi_layer_ambient(len(padded), num_layers, rng)
        padded = (padded + amb_bed * (speech_rms / (10.0 ** (snr_db / 20.0)))).astype(np.float32)

    # --- 5. Apply IoT/phone codec & bandpass AFTER mixing so voice + ambience glue naturally ---
    opus_applied = False
    if iot_bandpass is not None:
        padded, opus_applied = _apply_iot_device_distortion(
            padded,
            sr=sr,
            rng=rng,
            bandpass=iot_bandpass,
            use_opus=True,
            soft_overdrive=soft_overdrive,
        )

    # Final natural handheld-recording RMS level (slightly gentler than loud studio TTS)
    target_rms = float(rng.uniform(0.042, 0.072))
    cur_rms = float(np.sqrt(np.mean(padded * padded) + 1e-12))
    if cur_rms > 1e-6:
        padded = padded * (target_rms / cur_rms)
    peak = float(np.max(np.abs(padded))) if len(padded) else 0.0
    if peak > 0.92:
        padded = padded * (0.92 / peak)

    meta = {
        "engine": "praat_td_psola" if HAS_PRAAT else "librosa_fallback",
        "speed_mode": speed_mode,
        "duration_factor": round(dur_factor, 3),
        "non_uniform_stretch": non_uniform,
        "warp_mode": warp_mode,
        "formant_shift_ratio": round(formant_ratio, 3),
        "pitch_median_scale": round(pitch_scale, 3),
        "pitch_range_factor": round(pitch_range, 3),
        "hoarseness": round(hoarseness, 3),
        "nasal_resonance": nasal_resonance,
        "bandpass_hz": [int(iot_bandpass[0]), int(iot_bandpass[1])] if iot_bandpass else None,
        "soft_overdrive": round(soft_overdrive, 3),
        "opus_codec": opus_applied,
        "reverb_wet": round(reverb_wet, 3),
        "ambient_layers": num_layers,
        "snr_db": round(snr_db, 2) if snr_db is not None else None,
        "ambient_sources": ambient_sources,
        "duration_sec": round(len(padded) / sr, 3),
    }
    return padded.astype(np.float32), meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_wav", default="", help="1 file .wav đầu vào để test")
    parser.add_argument("--input_dir", default="", help="Hoặc 1 thư mục chứa các file .wav cần augment")
    parser.add_argument("--noise_dirs", nargs="*", default=["noise_bank"], help="Thư mục tạp âm đời thực")
    parser.add_argument("--out_dir", default="output/augmented", help="Thư mục lưu file đầu ra")
    parser.add_argument("--num_variants", type=int, default=1, help="Số biến thể mỗi file (mặc định 1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    noise_dirs = [Path(d) if Path(d).is_absolute() else (here / d).resolve() for d in args.noise_dirs]
    bank = AmbientBank(noise_dirs, sr=16000)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (here / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    inputs: List[Path] = []
    if args.input_wav:
        inputs.append(Path(args.input_wav).resolve())
    elif args.input_dir:
        d = Path(args.input_dir).resolve()
        inputs.extend(sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS))
    else:
        parser.print_help()
        return

    print(f"Engine={'Praat TD-PSOLA' if HAS_PRAAT else 'librosa'} | Noise groups={dict((k, len(v)) for k, v in bank.groups.items())}")
    for inp in inputs:
        y, sr = sf.read(str(inp), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != 16000:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)
            sr = 16000
        stem = inp.stem[:28]
        for v in range(1, args.num_variants + 1):
            aug_y, meta = augment_waveform(y, sr, bank, rng)
            tag = f"{meta['speed_mode']}_{meta['warp_mode']}_{meta['ambient_layers']}amb"
            dst = out_dir / (f"{stem}_final.wav" if args.num_variants == 1 else f"{stem}__v{v}_{tag}.wav")
            sf.write(str(dst), aug_y, sr, subtype="PCM_16")
            print(
                f"  [{v}] {dst.name} ({meta['duration_sec']}s) | "
                f"speed={meta['speed_mode']}(x{meta['duration_factor']}) "
                f"warp={meta['warp_mode']} layers={meta['ambient_layers']} "
                f"snr={meta['snr_db']}dB src={meta['ambient_sources']}"
            )


if __name__ == "__main__":
    main()
