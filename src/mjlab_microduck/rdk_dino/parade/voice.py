"""All speech runs locally. Accept only mono PCM16 WAV from the console."""

import io
import threading
import wave
from functools import lru_cache

import numpy as np
import sherpa_onnx as so

WORDS = {
    "stop": ("停", "别动"),
    "line": ("竖列", "纵队", "排排走", "竖排", "一列", "跟我走"),
    "abreast": ("横排", "横队", "一排", "仪仗"),
    "vee": ("大雁", "V字", "威字"),
    "square": ("方阵", "方队"),
    "circle": ("围圈", "围成", "撒娇"),
    "roll_call": ("点名", "报数"),
    "wave": ("波浪", "人浪"),
    "snake": ("蛇形", "扭扭"),
    "spin_cheer": ("转圈", "欢呼"),
    "sit": ("坐下",),
    "flap": ("拍翅", "扇翅"),
    "chain": ("机载",),
    "overhead": ("顶视", "置顶"),
    "stand": ("起立", "站起来"),
    "cruise": ("巡航", "出发"),
    "hold": ("原地等候",),
}


def command(text):
    text = "".join(text.split())
    if text in {
        "疫情",
        "急挺",
        "急庭",
        "别冻",
    }:  # Ambiguous short utterances can only stop.
        return "stop"
    for key, words in WORDS.items():
        if key == text or any(w in text for w in words):
            return key
    return "chat"


class Speech:
    def __init__(self, root):
        m = root / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
        t = root / "vits-zh-aishell3"
        self.asr = so.OfflineRecognizer.from_sense_voice(
            language="zh",
            model=str(m / "model.int8.onnx"),
            tokens=str(m / "tokens.txt"),
            num_threads=2,
        )
        vits = so.OfflineTtsVitsModelConfig(
            model=str(t / "vits-aishell3.onnx"),
            tokens=str(t / "tokens.txt"),
            lexicon=str(t / "lexicon.txt"),
            noise_scale=0.0,
            noise_scale_w=0.0,
        )
        self.tts = so.OfflineTts(
            so.OfflineTtsConfig(
                model=so.OfflineTtsModelConfig(vits=vits, num_threads=2)
            )
        )
        self.lock = threading.Lock()
        self.wav = lru_cache(maxsize=48)(self._generate)

    def hear(self, blob):
        with wave.open(io.BytesIO(blob)) as wav:
            rate = wav.getframerate()
            if (
                wav.getnchannels() != 1
                or wav.getsampwidth() != 2
                or not 8000 <= rate <= 48000
                or not 0 < wav.getnframes() <= rate * 8
            ):
                raise ValueError("需要 8 秒内单声道 PCM16 WAV")
            samples = (
                np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f")
                / 32768
            )
        stream = self.asr.create_stream()
        stream.accept_waveform(rate, np.pad(samples, rate // 5))
        self.asr.decode_stream(stream)
        return stream.result.text.strip()

    def _generate(self, text, i=0):
        with self.lock:
            audio = self.tts.generate(
                text, sid=(2, 1, 0, 3)[i], speed=(0.96, 1.08, 1.0, 1.12)[i]
            )
        pcm = np.asarray(audio.samples)
        if not len(pcm):
            raise ValueError("没有可合成的内容")
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setparams(
                (
                    1,
                    2,
                    int(audio.sample_rate * (1.03, 1.12, 1.06, 1.16)[i]),
                    0,
                    "NONE",
                    "",
                )
            )
            w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
        return out.getvalue()
