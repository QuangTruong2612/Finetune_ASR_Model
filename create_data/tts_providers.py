#!/usr/bin/env python3
# coding: utf-8
"""Unified TTS Provider clients for Central Vietnamese ASR synthetic data generation.

Supports 3 modes:
1. `vieneu_api`   : VieNeu Cloud API (https://api.vieneu.io/api/v1/audio/speech)
                    Supports both preset voices and Instant Cloned Voices (`clone_...`)
                    created from heavy real-world Central dialect speakers.
2. `vieneu_local` : Open-source local `vieneu` Python SDK (`pip install vieneu`)
                    Zero-shot voice cloning directly from local 5-12s WAV/FLAC reference
                    clips (e.g., Quảng Trị / Huế / Nghệ An / Hà Tĩnh from ViMD) at zero API cost.
3. `vbee`         : Vbee AIVoice REST API (https://vbee.vn/api/v1/tts) with automatic
                    asynchronous polling (`GET /api/v1/tts/{request_id}`) and audio download.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import requests
import soundfile as sf


def load_env_file(env_path: Optional[str | Path] = None) -> None:
    """Load key=value pairs from .env without requiring python-dotenv."""
    candidates: List[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    else:
        here = Path(__file__).resolve().parent
        candidates.extend([here / ".env", Path.cwd() / ".env"])

    for path in candidates:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and not os.environ.get(k):
                os.environ[k] = v
        break


def decode_audio_bytes_to_mono_wav(
    audio_bytes: bytes, target_sr: int = 16000
) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3/FLAC/OGG bytes into float32 mono waveform at target_sr."""
    bio = io.BytesIO(audio_bytes)
    try:
        y, sr = sf.read(bio, dtype="float32", always_2d=False)
    except Exception:
        bio.seek(0)
        y, sr = librosa.load(bio, sr=None, mono=True)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return y, target_sr


@dataclass
class TTSResult:
    audio: np.ndarray
    sample_rate: int
    provider: str
    voice_id: str
    meta: Dict[str, Any]


class BaseTTSProvider:
    name: str = "base"

    def list_voices(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
        target_sr: int = 16000,
    ) -> TTSResult:
        raise NotImplementedError


class VieNeuCloudProvider(BaseTTSProvider):
    """VieNeu Cloud API client (OpenAI-compatible /api/v1/audio/speech)."""

    name = "vieneu_api"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 90,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key or os.getenv("VIENEU_API_KEY", "")).strip()
        self.base_url = (base_url or os.getenv("VIENEU_BASE_URL", "https://api.vieneu.io/api/v1")).rstrip("/")
        self.model = (model or os.getenv("VIENEU_DEFAULT_MODEL", "tts-1")).strip()
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = requests.Session()

    def _headers(self) -> Dict[str, str]:
        if not self.api_key or self.api_key.endswith("_here"):
            raise RuntimeError(
                "Thiếu VIENEU_API_KEY. Hãy copy create_data/.env.example thành create_data/.env và điền API key."
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def list_voices(self, engine: str = "v4", only_central: bool = False) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/voices"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        resp = self.session.get(url, params={"engine": engine}, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            voices = data
        elif isinstance(data, dict):
            voices = data.get("voices") or data.get("data") or data.get("result") or [data]
        else:
            voices = []
        if only_central:
            kws = (
                "miền trung", "huế", "quảng trị", "quảng bình",
                "quảng nam", "quảng ngãi", "nghệ an", "hà tĩnh", "đà nẵng",
                "bình định", "phú yên", "thanh hóa",
            )
            voices = [
                v for v in voices
                if str(v.get("region") or "").lower() == "central"
                or v.get("kind") != "catalog"
                or any(k in json.dumps(v, ensure_ascii=False).lower() for k in kws)
            ]
        return voices

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
        target_sr: int = 16000,
    ) -> TTSResult:
        url = f"{self.base_url}/audio/speech"
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }
        if abs(speed - 1.0) > 1e-3:
            payload["speed"] = round(float(speed), 3)

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.post(
                    url, headers=self._headers(), json=payload, timeout=self.timeout_sec
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(
                        f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp
                    )
                resp.raise_for_status()
                y, sr = decode_audio_bytes_to_mono_wav(resp.content, target_sr=target_sr)
                return TTSResult(
                    audio=y,
                    sample_rate=sr,
                    provider=self.name,
                    voice_id=voice,
                    meta={"model": self.model, "api_speed": speed},
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 8.0))
        raise RuntimeError(f"VieNeu API lỗi sau {self.max_retries} lần thử: {last_err}")


class VieNeuLocalCloneProvider(BaseTTSProvider):
    """Local open-source VieNeu SDK (`pip install vieneu`) with zero-shot voice cloning.

    Best option for heavy Central dialect synthesis: clone real 5-12s clips from ViMD
    (Quảng Trị, Quảng Bình, Hà Tĩnh, Nghệ An, Huế, Quảng Nam...) without API fees.
    """

    name = "vieneu_local"

    def __init__(self, denoise_ref: bool = True) -> None:
        try:
            from vieneu import Vieneu  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Chưa cài gói `vieneu`. Cài bằng: `pip install vieneu` (chạy local voice cloning miễn phí)."
            ) from exc
        self.engine = Vieneu()
        self.denoise_ref = denoise_ref
        self._enrolled: set[str] = set()

    def list_voices(self) -> List[Dict[str, Any]]:
        if hasattr(self.engine, "list_voices"):
            return list(self.engine.list_voices())
        return [{"note": "Dùng trực tiếp đường dẫn file ref_audio (.wav/.flac) để zero-shot clone."}]

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
        target_sr: int = 16000,
    ) -> TTSResult:
        if ref_audio and Path(ref_audio).is_file():
            if voice not in self._enrolled and hasattr(self.engine, "add_voice"):
                self.engine.add_voice(voice, ref_audio)
                self._enrolled.add(voice)
                raw = self.engine.infer(text=text, voice=voice)
            else:
                raw = self.engine.infer(
                    text=text, ref_audio=ref_audio, denoise=self.denoise_ref
                )
        else:
            raw = self.engine.infer(text=text, voice=voice)

        if isinstance(raw, tuple) and len(raw) == 2:
            y, sr = raw
            y = np.asarray(y, dtype=np.float32)
        else:
            y = np.asarray(raw, dtype=np.float32)
            sr = getattr(self.engine, "sample_rate", 24000)

        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != target_sr:
            y = librosa.resample(y, orig_sr=int(sr), target_sr=target_sr).astype(np.float32)
        return TTSResult(
            audio=y,
            sample_rate=target_sr,
            provider=self.name,
            voice_id=voice,
            meta={"ref_audio": ref_audio or "", "denoise_ref": self.denoise_ref},
        )


class VbeeProvider(BaseTTSProvider):
    """Vbee AIVoice REST API client (POST /api/v1/tts + polling GET /api/v1/tts/{request_id})."""

    name = "vbee"
    TTS_URL = "https://vbee.vn/api/v1/tts"
    VOICES_URL = "https://vbee.vn/api/public/v1/voices"

    def __init__(
        self,
        access_token: Optional[str] = None,
        app_id: Optional[str] = None,
        callback_url: Optional[str] = None,
        poll_interval_sec: float = 2.0,
        poll_timeout_sec: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.access_token = (access_token or os.getenv("VBEE_ACCESS_TOKEN", "")).strip()
        self.app_id = (app_id or os.getenv("VBEE_APP_ID", "")).strip()
        self.callback_url = (
            callback_url or os.getenv("VBEE_CALLBACK_URL", "https://example.com/vbee-callback")
        ).strip()
        self.poll_interval_sec = poll_interval_sec
        self.poll_timeout_sec = poll_timeout_sec
        self.max_retries = max_retries
        self.session = requests.Session()

    def _headers(self) -> Dict[str, str]:
        if not self.access_token or self.access_token.endswith("_here"):
            raise RuntimeError(
                "Thiếu VBEE_ACCESS_TOKEN hoặc VBEE_APP_ID. Hãy cấu hình trong create_data/.env."
            )
        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }
        if self.app_id:
            headers["app-id"] = self.app_id
        return headers

    def list_voices(self, only_central: bool = False) -> List[Dict[str, Any]]:
        resp = self.session.get(self.VOICES_URL, headers=self._headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()
        voices = data.get("result", {}).get("voices") if isinstance(data, dict) else data
        if not isinstance(voices, list):
            voices = data.get("result", []) if isinstance(data, dict) else []
        if only_central:
            central_keywords = ("hue", "central", "trung", "danang", "da_nang", "nghe", "quang")
            voices = [
                v
                for v in voices
                if any(k in json.dumps(v, ensure_ascii=False).lower() for k in central_keywords)
            ]
        return voices

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
        target_sr: int = 16000,
    ) -> TTSResult:
        # Vbee accepts speed_rate typically in [0.5, 2.0]
        speed_clamped = max(0.5, min(2.0, float(speed)))
        payload = {
            "app_id": self.app_id,
            "response_type": "indirect",
            "callback_url": self.callback_url,
            "input_text": text,
            "voice_code": voice,
            "audio_type": "wav",
            "bitrate": 128,
            "speed_rate": round(speed_clamped, 2),
        }

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.post(
                    self.TTS_URL, headers=self._headers(), json=payload, timeout=30
                )
                resp.raise_for_status()
                body = resp.json()
                if body.get("status") != 1:
                    raise RuntimeError(f"Vbee trả lỗi: {body}")
                result = body.get("result", {})
                request_id = result.get("request_id")
                audio_link = result.get("audio_link")

                # Poll until SUCCESS if audio_link not immediately available
                deadline = time.time() + self.poll_timeout_sec
                while not audio_link:
                    if not request_id:
                        raise RuntimeError(f"Vbee không trả request_id: {body}")
                    if time.time() > deadline:
                        raise TimeoutError(f"Vbee polling timeout cho request_id={request_id}")
                    time.sleep(self.poll_interval_sec)
                    poll = self.session.get(
                        f"{self.TTS_URL}/{request_id}", headers=self._headers(), timeout=30
                    )
                    poll.raise_for_status()
                    pbody = poll.json()
                    pres = pbody.get("result", {})
                    st = str(pres.get("status", "")).upper()
                    if st == "SUCCESS" and pres.get("audio_link"):
                        audio_link = pres["audio_link"]
                        break
                    if st in ("FAILURE", "FAILED", "ERROR"):
                        raise RuntimeError(f"Vbee synthesis failed: {pbody}")

                dl = self.session.get(audio_link, timeout=60)
                dl.raise_for_status()
                y, sr = decode_audio_bytes_to_mono_wav(dl.content, target_sr=target_sr)
                return TTSResult(
                    audio=y,
                    sample_rate=sr,
                    provider=self.name,
                    voice_id=voice,
                    meta={"request_id": request_id, "api_speed": speed_clamped},
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * attempt, 8.0))
        raise RuntimeError(f"Vbee API lỗi sau {self.max_retries} lần thử: {last_err}")


def create_provider(provider_name: str, env_path: Optional[str] = None) -> BaseTTSProvider:
    load_env_file(env_path)
    p = provider_name.strip().lower()
    if p in ("vieneu", "vieneu_api"):
        return VieNeuCloudProvider()
    if p in ("vieneu_local", "local_clone"):
        return VieNeuLocalCloneProvider()
    if p == "vbee":
        return VbeeProvider()
    raise ValueError(f"Provider không hợp lệ: {provider_name}. Chọn: vieneu_api | vieneu_local | vbee")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra danh sách giọng và test gọi TTS API (VieNeu / Vbee).")
    parser.add_argument("--provider", choices=("vieneu_api", "vieneu_local", "vbee"), required=True)
    parser.add_argument("--env_file", default="")
    parser.add_argument("--list_voices", action="store_true", help="Liệt kê các giọng hỗ trợ")
    parser.add_argument("--only_central", action="store_true", help="Lọc giọng Miền Trung (với Vbee)")
    parser.add_argument("--test_text", default="", help="Câu test nhanh để xuất file .wav")
    parser.add_argument("--voice", default="", help="Mã giọng (voice ID / voice_code)")
    parser.add_argument("--ref_audio", default="", help="File audio mẫu 5-12s (cho vieneu_local)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--out_wav", default="test_tts.wav")
    args = parser.parse_args()

    provider = create_provider(args.provider, args.env_file or None)

    if args.list_voices:
        if isinstance(provider, (VbeeProvider, VieNeuCloudProvider)):
            voices = provider.list_voices(only_central=args.only_central)
        else:
            voices = provider.list_voices()
        print(json.dumps(voices, indent=2, ensure_ascii=False))
        return

    if args.test_text:
        default_voice = (
            os.getenv("VIENEU_DEFAULT_VOICE", "ban-mai")
            if args.provider != "vbee"
            else os.getenv("VBEE_DEFAULT_VOICE", "")
        )
        voice = args.voice or default_voice
        if not voice:
            raise ValueError("Cần truyền --voice hoặc thiết lập default voice trong .env")
        res = provider.synthesize(
            text=args.test_text,
            voice=voice,
            speed=args.speed,
            ref_audio=args.ref_audio or None,
            target_sr=16000,
        )
        sf.write(args.out_wav, res.audio, res.sample_rate)
        print(f"Đã xuất {args.out_wav} ({len(res.audio)/res.sample_rate:.2f}s, sr={res.sample_rate})")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
