from .config import AudioConfig, ModelConfig
from .service import RealtimeASRService


def main() -> None:
    audio_cfg = AudioConfig(
        sample_rate=16_000,
        chunk_duration_sec=10.0,
        device=None,
    )

    model_cfg = ModelConfig(
        model_id="./models/whisper-podlodka-turbo",
        language="russian",
        task="transcribe",
        device_map="auto",
        torch_dtype="auto",
    )

    service = RealtimeASRService(audio_cfg, model_cfg)
    service.run()


if __name__ == "__main__":
    main()