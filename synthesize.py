"""Generate WAVs from English transcriptions using Tacotron2 and a HiFi-GAN checkpoint."""

import re
import textwrap
from pathlib import Path

import hydra
import numpy as np
import soundfile as sf
import torch
from hydra.utils import instantiate, to_absolute_path
from huggingface_hub import snapshot_download
from omegaconf import DictConfig, OmegaConf

from src.utils.english_text import normalize_english


SAMPLE_RATE = 22050
N_MELS = 80
MAX_CHUNK_CHARS = 125
CHUNK_PAUSE_SECONDS = 0.1


def get_utterances(config):
    if config.query is not None:
        if config.dataset.root is not None:
            raise ValueError("Choose either query or dataset.root.")
        if not isinstance(config.query, str) or not config.query.strip():
            raise ValueError("Query must be a nonempty text string.")

        utterance_id = config.query_id
        if not isinstance(utterance_id, str) or not utterance_id.strip() or Path(utterance_id).name != utterance_id:
            raise ValueError("Invalid query_id.")

        return [{"utterance_id": utterance_id, "text": config.query}]

    if config.dataset.root is None:
        raise ValueError("Set dataset.root to a directory or provide a query.")

    return instantiate(
        config.dataset,
        root=to_absolute_path(str(Path(config.dataset.root).expanduser())),
    )


def load_vocoder(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = OmegaConf.create(checkpoint["config"])

    if int(config.audio.sample_rate) != SAMPLE_RATE or int(config.model.generator.n_mels) != N_MELS or int(config.audio.hop_size) != 256:
        raise ValueError("Tacotron2 expects 22050 Hz, 80 mel channels and a 256-sample hop.")

    generator = instantiate(config.model.generator)
    generator.load_state_dict({
        name.removeprefix("generator."): value
        for name, value in checkpoint["state_dict"].items()
        if name.startswith("generator.")
    })
    return generator.to(device).eval()


def load_acoustic(config):
    from speechbrain.inference.TTS import Tacotron2

    snapshot = snapshot_download(
        repo_id=config.source,
        revision=config.revision,
        allow_patterns=["hyperparams.yaml", "model.ckpt"],
    )
    return Tacotron2.from_hparams(
        source=snapshot,
        savedir=to_absolute_path(str(Path(config.model_dir).expanduser())),
        run_opts={"device": config.device},
    )


def split_text(text):
    normalized = " ".join(normalize_english(text).split())
    return [
        chunk
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        for chunk in textwrap.wrap(
            sentence,
            width=MAX_CHUNK_CHARS,
            break_long_words=False,
            break_on_hyphens=False,
        )
    ]


@torch.inference_mode()
def synthesize_utterance(acoustic, vocoder, text, device):
    """Convert text chunk to mel"""
    parts = []
    pause = np.zeros(round(CHUNK_PAUSE_SECONDS * SAMPLE_RATE), dtype=np.float32)

    for chunk in split_text(text):
        mel, lengths, _ = acoustic.encode_text(chunk)
        frames = int(lengths[0].item())

        if mel.ndim != 3 or mel.shape[:2] != (1, N_MELS) or not 0 < frames <= mel.shape[-1]:
            raise RuntimeError(f"Tacotron2 returned an invalid mel for {chunk!r}.")

        mel = mel[..., :frames].to(device=device, dtype=torch.float32)
        waveform = vocoder(mel)[0, 0].cpu().numpy()

        if not waveform.size or not np.isfinite(waveform).all():
            raise RuntimeError(f"HiFi-GAN returned an invalid waveform for {chunk!r}.")

        if parts:
            parts.append(pause)
        parts.append(waveform)

    if not parts:
        raise ValueError("The transcription became empty after text normalization.")

    return np.concatenate(parts)


@hydra.main(version_base="1.3", config_path="src/configs", config_name="synthesize")
def main(config: DictConfig):
    utterances = get_utterances(config)
    checkpoint_path = to_absolute_path(str(Path(config.checkpoint).expanduser()))
    output_dir = Path(to_absolute_path(str(Path(config.output_dir).expanduser())))
    device = torch.device(config.device)

    torch.manual_seed(config.seed)
    vocoder = load_vocoder(checkpoint_path, device)
    acoustic = load_acoustic(config.acoustic)

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in utterances:
        utterance_id = item["utterance_id"]
        waveform = synthesize_utterance(acoustic, vocoder, item["text"], device)
        destination = output_dir / f"{utterance_id}.wav"
        sf.write(destination, waveform, SAMPLE_RATE, subtype="PCM_16")
        print(destination, flush=True)


if __name__ == "__main__":
    main()