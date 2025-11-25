import numpy as np
import sounddevice as sd
from typing import Iterator

from .config import AudioConfig


def audio_chunks_stream(cfg: AudioConfig) -> Iterator[np.ndarray]:
    """
    Генератор, который возвращает одномерные numpy-массивы с аудио
    длиной cfg.chunk_duration_sec секунд (mono, 16 kHz).

    Каждый yield — это один "пакет" аудио для модели.
    """
    frames_per_chunk = int(cfg.sample_rate * cfg.chunk_duration_sec)
    if frames_per_chunk <= 0:
        raise ValueError("Длительность чанка должна быть положительной")

    print(
        f"[audio] Стрим с микрофона: sr={cfg.sample_rate} Гц, "
        f"длительность чанка={cfg.chunk_duration_sec} с"
    )

    # Блокирующий InputStream: read() будет ждать, пока не наберётся нужный размер
    with sd.InputStream(
        samplerate=cfg.sample_rate,
        channels=1,          # mono
        dtype="float32",
        device=cfg.device,
    ) as stream:
        while True:
            # read() возвращает массив и флаг переполнения буфера :contentReference[oaicite:2]{index=2}
            data, overflowed = stream.read(frames_per_chunk)
            if overflowed:
                print("[audio] ВНИМАНИЕ: переполнение входного буфера")
            # data shape: (frames_per_chunk, 1) → делаем 1D
            yield data[:, 0].copy()