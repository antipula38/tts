import csv
import math
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch
from torch import Tensor

from src.metrics.base_metric import BaseMetric


class NISQATTSMetric(BaseMetric):
    def __init__(self, name: str = "nisqa_tts", *, repo_dir: str | Path | None = None):
        super().__init__(name=name)
        project_root = Path(__file__).resolve().parents[2]
        self.repo_dir = Path(repo_dir or project_root / "NISQA").expanduser().resolve()

    @torch.inference_mode()
    def __call__(self, waveforms: Iterable[Tensor], sample_rate: int) -> float:
        """Average the scores of the generated mono audios."""
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        predictor_path = self.repo_dir / "run_predict.py"
        weights_path = self.repo_dir / "weights" / "nisqa_tts.tar"
        for path in (predictor_path, weights_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing NISQA-TTS file: {path}")

        with TemporaryDirectory(prefix="nisqa-") as temp_dir:
            work_dir = Path(temp_dir)
            wav_dir = work_dir / "wavs"
            wav_dir.mkdir()
            count = 0
            for count, waveform in enumerate(waveforms, start=1):
                waveform = waveform.squeeze()
                if waveform.ndim != 1 or waveform.numel() == 0:
                    raise ValueError(f"Audio {count} must be a non-empty mono waveform")
                samples = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
                sf.write(wav_dir / f"{count:06d}.wav", samples, sample_rate, subtype="FLOAT")
            if count == 0:
                raise ValueError("Validation contains no audios")

            subprocess.run(
                [
                    sys.executable,
                    str(predictor_path),
                    "--mode", "predict_dir",
                    "--pretrained_model", str(weights_path),
                    "--data_dir", str(wav_dir),
                    "--bs", "8",
                    "--output_dir", str(work_dir),
                ],
                cwd=self.repo_dir,
                check=True,
            )
            output_path = work_dir / "NISQA_results.csv"
            with output_path.open(newline="", encoding="utf-8") as file:
                scores = [float(row["mos_pred"]) for row in csv.DictReader(file)]

            if len(scores) != count or not all(math.isfinite(score) for score in scores):
                raise ValueError(f"Expected {count} finite NISQA scores, got {len(scores)}")
            
            return math.fsum(scores) / count