from dataclasses import dataclass


@dataclass
class AudioConfig:
    """Настройки аудиопотока."""
    sample_rate: int = 16_000          # Hz, как у модели
    chunk_duration_sec: float = 5.0    # длина одного чанка в секундах
    device: int | None = None          # индекс устройства sounddevice


@dataclass
class ModelConfig:
    """Настройки модели распознавания."""
    model_id: str = "./models/whisper-podlodka-turbo"
    language: str | None = "russian"
    task: str = "transcribe"
    device_map: str = "auto"
    torch_dtype: str = "auto"
