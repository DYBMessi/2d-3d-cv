from pathlib import Path
import wave

import numpy as np


MODEL_ID = "Systran/faster-whisper-small"
MODEL_REVISION = "536b0662742c02347bc0e980a01041f333bce120"
SAMPLE_RATE = 16000


def read_recording(path: str | Path) -> np.ndarray:
    # Gradio records mono PCM WAV. Read it directly when resampling is unnecessary.
    try:
        with wave.open(str(path), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, SAMPLE_RATE):
                pcm = stream.readframes(stream.getnframes())
                return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    except (wave.Error, EOFError):
        pass

    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


class ChineseTranscriber:
    def __init__(self) -> None:
        self.model = None

    def load(self):
        if self.model is None:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(
                MODEL_ID, revision=MODEL_REVISION, device="cpu", compute_type="int8", cpu_threads=8,
            )
        return self.model

    def warmup(self) -> None:
        from faster_whisper.vad import get_vad_model

        get_vad_model()
        segments, _ = self.load().transcribe(
            np.zeros(SAMPLE_RATE, dtype=np.float32), language="zh", beam_size=1, max_new_tokens=1,
        )
        list(segments)

    def transcribe(self, path: str | Path) -> tuple[str, float]:
        audio = read_recording(path)
        seconds = len(audio) / SAMPLE_RATE
        if seconds < 0.2 or np.max(np.abs(audio)) < 0.001:
            return "", seconds
        segments, _ = self.load().transcribe(
            audio, language="zh", beam_size=1, condition_on_previous_text=False,
            initial_prompt="找左边的物体。选右上方的杯子。找前面、后方、最近的那个物体。",
            hotwords="左边 右边 上方 下方 前面 后面 后方 最近 茶杯 玻璃 盘子",
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 250},
        )
        return "".join(segment.text.strip() for segment in segments).strip(), seconds
