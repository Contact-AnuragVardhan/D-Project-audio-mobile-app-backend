# app/services/stt_service.py
import os
import tempfile
from typing import Optional, Any, Dict, List

from faster_whisper import WhisperModel
import imageio_ffmpeg

from app.utils.logging import logger


class STTService:
    def __init__(self) -> None:
        logger.info("Initializing STTService...")

        # Bundle ffmpeg (Option 2)
        self.ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        os.environ["FFMPEG_BINARY"] = self.ffmpeg_path
        os.environ["IMAGEIO_FFMPEG_EXE"] = self.ffmpeg_path

        # CPU defaults (override via env vars)
        self.model_size = os.getenv("WHISPER_MODEL", "small")
        self.device = os.getenv("WHISPER_DEVICE", "cpu")
        self.compute_type = os.getenv("WHISPER_COMPUTE", "int8")

        logger.info(
            "Loading WhisperModel | model=%s device=%s compute_type=%s ffmpeg=%s",
            self.model_size,
            self.device,
            self.compute_type,
            self.ffmpeg_path,
        )

        # Load model once
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

        logger.info("STTService initialized successfully.")

    def health(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "model": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "ffmpeg": self.ffmpeg_path,
        }

    async def transcribe_file(
        self,
        upload_filename: str,
        upload_bytes: bytes,
        language: Optional[str] = None,
        task: str = "transcribe",
    ) -> Dict[str, Any]:
        suffix = os.path.splitext(upload_filename or "")[1] or ".m4a"

        logger.info(
            "Starting transcription | filename=%s suffix=%s bytes=%d language=%s task=%s",
            upload_filename,
            suffix,
            len(upload_bytes),
            language,
            task,
        )

        tmp_path = None
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = tmp.name
            tmp.write(upload_bytes)

        logger.info("Wrote temp file | path=%s", tmp_path)

        try:
            segments, info = self.model.transcribe(
                tmp_path,
                language=language,
                task=task,
                #vad_filter=True,
                vad_filter=True,
                beam_size=5,
            )

            seg_list: List[Dict[str, Any]] = []
            text_parts: List[str] = []
            seg_count = 0

            for s in segments:
                seg_count += 1
                seg_list.append({"start": s.start, "end": s.end, "text": s.text})
                text_parts.append(s.text)

            full_text = " ".join(text_parts).strip()

            logger.info(
                "Transcription done | duration=%.3fs detected_language=%s prob=%.3f segments=%d text_len=%d",
                float(getattr(info, "duration", 0.0) or 0.0),
                getattr(info, "language", None),
                float(getattr(info, "language_probability", 0.0) or 0.0),
                seg_count,
                len(full_text),
            )

            return {
                "text": full_text,
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments": seg_list,
            }

        except Exception:
            logger.exception("Model transcription error | tmp_path=%s", tmp_path)
            raise
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                    logger.info("Deleted temp file | path=%s", tmp_path)
                except Exception:
                    logger.exception("Failed to delete temp file | path=%s", tmp_path)
