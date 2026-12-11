"""LJSpeech WAVs paired with frame-aligned, teacher-forced Tacotron2 mels."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.datasets.ljspeech_dataset import LJSpeechDataset, load_waveform


TACOTRON2_SOURCE = "speechbrain/tts-tacotron2-ljspeech"
TACOTRON2_REVISION = "d01e530d6d8e1b388c04b882305867addbed4389"
SAMPLE_RATE = 22050
HOP_SIZE = 256
N_MELS = 80
MEL_SILENCE = math.log(1e-5)


def cache_metadata(root):
    metadata = Path(root) / "metadata.csv"
    return {
        "version": 1,
        "teacher": TACOTRON2_SOURCE,
        "revision": TACOTRON2_REVISION,
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
        "sample_rate": SAMPLE_RATE,
        "hop_size": HOP_SIZE,
        "n_mels": N_MELS,
    }


class Tacotron2LJSpeechDataset(LJSpeechDataset):
    def __init__(self, mel_dir, hop_size, n_mels, **kwargs):
        super().__init__(**kwargs)
        self.mel_dir = Path(mel_dir)
        if (self.sample_rate, hop_size, n_mels) != (SAMPLE_RATE, HOP_SIZE, N_MELS):
            raise ValueError("Tacotron2 requires 22050 Hz, hop 256, and 80 mel channels.")

        manifest = self.mel_dir / "cache.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Prepare the Tacotron2 mel cache first: {manifest}")

    def __getitem__(self, index):
        audio_id = self.audio_ids[index]
        audio = load_waveform(self.wav_dir / f"{audio_id}.wav", self.sample_rate)
        path = self.mel_dir / f"{audio_id}.npy"
        prediction = np.load(path, allow_pickle=False)
        frames = max(1, audio.size(-1) // HOP_SIZE)
        if prediction.shape != (N_MELS, frames) or prediction.dtype != np.float32:
            raise ValueError(f"Expected float32 mel of shape {(N_MELS, frames)} in {path}.")
        mel = torch.from_numpy(prediction)
        aligned_samples = frames * HOP_SIZE
        audio = audio[:, :aligned_samples]
        if audio.size(-1) < aligned_samples:
            audio = F.pad(audio, (0, aligned_samples - audio.size(-1)))

        if self.segment_size is None:
            return {"audio": audio, "mel": mel, "audio_ids": audio_id, "text": self.transcripts[audio_id]}

        segment_frames = self.segment_size // HOP_SIZE
        if frames >= segment_frames:
            start_frame = random.randint(0, frames - segment_frames)
            start_sample = start_frame * HOP_SIZE
            audio = audio[:, start_sample : start_sample + self.segment_size]
            mel = mel[:, start_frame : start_frame + segment_frames]
        else:
            audio = F.pad(audio, (0, self.segment_size - audio.size(-1)))
            mel = F.pad(mel, (0, segment_frames - frames), value=MEL_SILENCE)
        return {"audio": audio, "mel": mel}
