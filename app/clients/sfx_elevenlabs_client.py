"""
app/clients/sfx_elevenlabs_client.py

Sound effects from text with ElevenLabs (text-to-sound-effects). The same contract as StableAudioSfxClient
(app/clients/sfx_stable_audio_client.py): `generate(jobs)` writes one WAV per job, so the sfx stage can use either.
Nothing runs on this machine's GPU; every effect is one paid API call.

ElevenLabs makes 0.5 to 30 s of sound per call and has no seed, so a job's seed is ignored. The key is read from
HEYHI_ELEVENLABS_API_KEY, here and nowhere else.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from app.clients.sfx_stable_audio_client import SfxError
from app.utils.ffmpeg_utils import run_ffmpeg

SFX_MIN_SECONDS, SFX_MAX_SECONDS = 0.5, 30.0     # what the API accepts for duration_seconds
SFX_PROMPT_INFLUENCE = 0.5                       # how literally the prompt is followed (the API's default is 0.3)


class ElevenLabsSfxClient:
    """Generates sound effects as WAV files (44.1 kHz stereo)."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("HEYHI_ELEVENLABS_API_KEY")
        if not self.api_key:
            raise SfxError("HEYHI_ELEVENLABS_API_KEY not set")
        self._client = None

    def generate(self, jobs: list[tuple[str, Path, int, float]]) -> None:
        """Write one effect per job: (prompt, target wav path, seed (not used), seconds long)."""
        for _, _, _, seconds in jobs:
            if not SFX_MIN_SECONDS <= seconds <= SFX_MAX_SECONDS:
                raise SfxError(f"an effect is {SFX_MIN_SECONDS:g} to {SFX_MAX_SECONDS:g} s long, not {seconds:g}")
        if not jobs:
            return
        if self._client is None:
            from elevenlabs.client import ElevenLabs
            self._client = ElevenLabs(api_key=self.api_key)
        with tempfile.TemporaryDirectory() as tmp:
            for n, (prompt, target, _, seconds) in enumerate(jobs):
                try:
                    stream = self._client.text_to_sound_effects.convert(
                        text=prompt, duration_seconds=seconds, prompt_influence=SFX_PROMPT_INFLUENCE,
                        output_format="mp3_44100_128")
                    audio = b"".join(stream)
                except Exception as exc:
                    raise SfxError(f"ElevenLabs could not make \"{prompt}\": {exc}") from exc
                if not audio:
                    raise SfxError(f"ElevenLabs returned no audio for \"{prompt}\"")
                raw = Path(tmp) / f"effect{n}.mp3"
                raw.write_bytes(audio)
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                run_ffmpeg(["-i", raw, "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", target],
                           expect=target, label="sfx elevenlabs")
