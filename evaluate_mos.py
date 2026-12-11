import argparse
import csv
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.datasets.ljspeech_dataset import get_splits
from src.metrics.mos import NISQATTSMetric
from src.transforms.log_mel import LogMelSpectrogram


def load_mel_transform(config, key, device):
    settings = OmegaConf.select(config, key)
    if settings is None:
        raise ValueError(f"Checkpoint config is missing the {key!r} section.")

    if "_target_" in settings:
        transform = instantiate(settings)
    else:
        transform = LogMelSpectrogram(**OmegaConf.to_container(settings, resolve=True))

    return transform.to(device).eval()


@torch.inference_mode()
def score_validation(generator, mel_input, dataloader, predictor, sample_rate, device):
    def generated_waveforms():
        for batch in dataloader:
            audio = batch["audio"].to(device)
            generated = generator(mel_input(audio))
            yield from generated

    return predictor(generated_waveforms(), sample_rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mel-key", default="mel")
    parser.add_argument("--output", type=Path, default=Path("nisqa_tts_scores.csv"))
    args = parser.parse_args()

    device = torch.device(args.device)
    predictor = NISQATTSMetric()
    evaluated_epochs = set()

    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "nisqa_tts"])

        for path in args.checkpoints:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            epoch = int(checkpoint["epoch"])

            config = OmegaConf.create(checkpoint["config"])
            splits = get_splits(config.datasets.root, config.trainer.seed, config.datasets.validation_size)
            val_ids = tuple(splits["val"])

            dataset = instantiate(config.datasets.val, audio_ids=list(val_ids))
            dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

            generator_weights = {
                name.removeprefix("generator."): value
                for name, value in checkpoint["state_dict"].items()
                if name.startswith("generator.")
            }
            del checkpoint
            generator = instantiate(config.model.generator)
            generator.load_state_dict(generator_weights)
            generator.to(device).eval()

            mel_input = load_mel_transform(config, args.mel_key, device)
            sample_rate = int(config.audio.sample_rate)

            score = score_validation(generator, mel_input, dataloader, predictor, sample_rate, device)

            writer.writerow([epoch, f"{score:.6f}"])
            file.flush()
            evaluated_epochs.add(epoch)
            print(f"Epoch {epoch}. Mean NISQA-TTS = {score:.4f}", flush=True)

    print(f"Scores saved to {args.output}")


if __name__ == "__main__":
    main()
