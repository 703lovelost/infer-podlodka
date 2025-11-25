from dataclasses import dataclass

from .config import AudioConfig, ModelConfig
from .audio_stream import audio_chunks_stream
from .asr_model import WhisperASR


@dataclass
class RealtimeASRService:
    audio_cfg: AudioConfig
    model_cfg: ModelConfig

    def run(self) -> None:
        """
        Основной цикл сервиса:
        1) запускаем микрофонный стрим;
        2) для каждого чанка вызываем модель;
        3) выводим распознанный текст в консоль.
        """
        asr = WhisperASR(self.model_cfg)

        print("[service] Сервис запущен. Нажмите Ctrl+C для выхода.")

        try:
            for idx, chunk in enumerate(audio_chunks_stream(self.audio_cfg), start=1):
                print(f"\n[service] Обработка блока #{idx}")

                result = asr.transcribe_chunk(chunk)
                text = (result.get("text") or "").strip()

                if text:
                    print(f"[text] {text}")
                else:
                    print("[text] (пустой результат / тишина)")
        except KeyboardInterrupt:
            print("\n[service] Остановка по запросу пользователя.")