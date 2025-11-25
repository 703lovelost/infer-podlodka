from typing import Any, Dict
import os

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from .config import ModelConfig

os.environ.setdefault("HF_HUB_OFFLINE", "1")

class WhisperASR:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

        model_dir = cfg.model_id
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"Локальная директория с моделью не найдена: {model_dir}\n"
                f"Ожидается полный локальный репозиторий модели "
                f"(config.json, *.bin, tokenizer.json и т.п.)."
            )

        print(f"[asr] Загрузка модели: {model_dir}")

        if torch.cuda.is_available():
            device = 0
            torch_dtype = torch.float16
            print("[asr] Обнаружен GPU, используем float16 на CUDA")
        else:
            device = "cpu"
            torch_dtype = torch.float32
            print("[asr] GPU не найден, используем CPU + float32")

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_dir,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
        processor = AutoProcessor.from_pretrained(
            model_dir,
            local_files_only=True,
        )

        self.asr = pipeline(
            task="automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=device,
        )

        print("[asr] Модель успешно загружена (offline)")

    def transcribe_chunk(self, audio: np.ndarray) -> Dict[str, Any]:
        """
        Распознать один аудио-чанк (1D numpy-массив float32, 16 kHz).
        Возвращает dict вида {'text': '...'}.
        """
        generate_kwargs = {"task": self.cfg.task}
        if self.cfg.language is not None:
            generate_kwargs["language"] = self.cfg.language

        result = self.asr(
            audio,
            generate_kwargs=generate_kwargs,
            return_timestamps=False,
        )
        return result