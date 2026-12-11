import logging
import random
from pathlib import Path

import soundfile as sf
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def read_audio_ids(path):
    return [line.split("|", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_splits(root, seed, validation_size):
    audio_ids = read_audio_ids(Path(root) / "metadata.csv")
    if not 0 < validation_size < len(audio_ids):
        raise ValueError("Dataset must contain more records than validation_size.")

    held_out = set(random.Random(seed).sample(audio_ids, validation_size))
    train_ids = [name for name in audio_ids if name not in held_out]
    val_ids = [name for name in audio_ids if name in held_out]
    random.Random(seed).shuffle(train_ids)
    return {"train": train_ids, "val": val_ids}


def load_waveform(path, sample_rate):
    samples, actual_rate = sf.read(path, dtype="float32", always_2d=True)
    if actual_rate != sample_rate or samples.shape[1] != 1 or not samples.size:
        raise ValueError(f"Expected mono audio at {sample_rate} Hz in {path}.")
    audio = torch.from_numpy(samples.T)
    return audio

class LJSpeechDataset(Dataset):
    def __init__(self, root, audio_ids, sample_rate, segment_size=None):
        self.wav_dir = Path(root) / "wavs"
        if not self.wav_dir.is_dir():
            raise FileNotFoundError(f"LJSpeech WAV directory not found: {self.wav_dir}")
        self.audio_ids = audio_ids
        self.sample_rate = sample_rate
        self.segment_size = segment_size
        self.transcripts = {}

        if self.segment_size is None:
            metadata_path = Path(root) / "metadata.csv"

            for line in metadata_path.read_text(encoding="utf-8").splitlines():
                fields = line.split("|", 2)

                if len(fields) < 2:
                    continue
                audio_id = fields[0].strip()
                original = fields[1].strip()
                normalized = fields[2].strip() if len(fields) == 3 else ""

                transcript = normalized or original
                if audio_id and transcript:
                    self.transcripts[audio_id] = transcript

    def __len__(self):
        return len(self.audio_ids)

    def __getitem__(self, index):
        path = self.wav_dir / f"{self.audio_ids[index]}.wav"
        audio = load_waveform(path, self.sample_rate)
        if self.segment_size is not None:
            diff_size = audio.size(-1) - self.segment_size
            if diff_size >= 0:
                start = random.randint(0, diff_size)
                audio = audio[:, start : start + self.segment_size]
            else:
                audio = F.pad(audio, (0, -diff_size))
        
        item = {"audio": audio}
        if self.segment_size is None: # only for validation
            audio_ids = self.audio_ids[index]
            item["audio_ids"] = audio_ids
            item["text"] = self.transcripts[audio_ids]
        return item