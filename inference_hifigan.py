import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.nn import functional as F

from src.datasets.ljspeech_dataset import load_waveform


@torch.no_grad()
def synthesize(checkpoint_path, input_path, output_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = OmegaConf.create(checkpoint["config"])
    generator = instantiate(config.model.generator)
    prefix = "generator."
    generator_state = {key.removeprefix(prefix): value for key, value in checkpoint["state_dict"].items() if key.startswith(prefix)}
    generator.load_state_dict(generator_state)
    generator.to(device).eval()
    # generator.remove_weight_norm()

    input_path = Path(input_path)
    sample_rate = config.audio.sample_rate
    target_length = None
    if input_path.suffix.lower() == ".npy":
        features = np.load(input_path, allow_pickle=False)
        if features.ndim != 2 or features.shape[0] != config.audio.n_mels or features.shape[1] == 0:
            raise ValueError("Expected a nonempty NumPy mel spectrogram with shape [80, frames].")
        mel = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
    elif input_path.suffix.lower() == ".wav":
        audio = load_waveform(input_path, sample_rate).unsqueeze(0).to(device)
        target_length = audio.size(-1)
        audio = F.pad(audio, (0, (-target_length) % config.audio.hop_size))
        mel = instantiate(config.mel).to(device)(audio)
    else:
        raise ValueError("Input must be a .npy log-mel spectrogram or a mono .wav file.")

    audio = generator(mel)[0, 0].cpu()
    sf.write(output_path, audio[:target_length].numpy(), sample_rate, subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    synthesize(args.checkpoint, args.input, args.output, torch.device(args.device))