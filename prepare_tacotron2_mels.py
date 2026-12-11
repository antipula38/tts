"""Cache SpeechBrain Tacotron2 postnet predictions under teacher forcing."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F
from torchaudio.transforms import MelSpectrogram

from src.datasets.ljspeech_dataset import LJSpeechDataset, read_audio_ids
from src.datasets.tacotron2_ljspeech import (
    HOP_SIZE,
    N_MELS,
    SAMPLE_RATE,
    TACOTRON2_REVISION,
    TACOTRON2_SOURCE,
    cache_metadata,
)
from src.utils.english_text import normalize_english


@torch.inference_mode()
def predict_utterance(teacher, mel_transform, text, waveform, device):
    symbols, length = teacher.text_to_seq(normalize_english(text))
    if length == 0:
        raise ValueError("The Tacotron2 tokenizer produced no symbols.")
    text_ids = torch.tensor([symbols], device=device)
    text_lengths = torch.tensor([length], device=device)

    frames = max(1, waveform.size(-1) // HOP_SIZE)
    if waveform.size(-1) < 513:
        waveform = F.pad(waveform, (0, 513 - waveform.size(-1)))
    target = mel_transform(waveform.to(device)).clamp_min(1e-5).log()
    target_lengths = torch.tensor([target.size(-1)], device=device)
    _, prediction, _, _ = teacher.mods.model(
        (text_ids, text_lengths, target, length, target_lengths)
    )
    if prediction.shape != target.shape or not torch.isfinite(prediction).all().item():
        raise ValueError(f"Tacotron2 returned an invalid mel of shape {tuple(prediction.shape)}.")
    return prediction[0, :, :frames].to(device="cpu", dtype=torch.float32).numpy()


def save_prediction(path, prediction):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, prediction, allow_pickle=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/tacotron2_ljspeech_mels"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/tacotron2_model"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Prepare only the first N utterances for a smoke test.")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")

    audio_ids = read_audio_ids(args.dataset_root / "metadata.csv")[: args.limit]
    if not audio_ids:
        parser.error("No LJSpeech utterances found.")
    dataset = LJSpeechDataset(args.dataset_root, audio_ids, SAMPLE_RATE)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = cache_metadata(args.dataset_root)
    manifest = args.cache_dir / "cache.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != metadata:
            parser.error(f"Cache configuration differs. Choose a new --cache-dir: {args.cache_dir}")
    else:
        manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    pending = [
        index for index, audio_id in enumerate(audio_ids)
        if not (args.cache_dir / f"{audio_id}.npy").is_file()
    ]
    if not pending:
        print(f"Cache contains all {len(audio_ids)} requested utterances: {args.cache_dir}")
        return

    from huggingface_hub import snapshot_download
    from speechbrain.inference.TTS import Tacotron2

    device = torch.device(args.device)
    snapshot = snapshot_download(
        repo_id=TACOTRON2_SOURCE, revision=TACOTRON2_REVISION,
        allow_patterns=["hyperparams.yaml", "model.ckpt"],
    )
    teacher = Tacotron2.from_hparams(
        source=snapshot,
        savedir=str(args.model_dir),
        run_opts={"device": str(device)},
    )
    teacher.mods.model.eval().requires_grad_(False)
    mel_transform = MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_fft=1024, win_length=1024, hop_length=HOP_SIZE,
        n_mels=N_MELS, f_min=0.0, f_max=8000.0, power=1,
        normalized=False, norm="slaney", mel_scale="slaney",
        center=True, pad_mode="reflect",
    ).to(device)

    print(f"Preparing {len(pending)} of {len(audio_ids)} requested utterances on {device}.", flush=True)
    for count, index in enumerate(pending, start=1):
        audio_id = audio_ids[index]
        item = dataset[index]
        try:
            prediction = predict_utterance(teacher, mel_transform, item["text"], item["audio"], device)
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"Could not prepare Tacotron2 mel for {audio_id}.") from error
        save_prediction(args.cache_dir / f"{audio_id}.npy", prediction)
        if count % 100 == 0 or count == len(pending):
            print(f"{count}/{len(pending)} written: {audio_id}, mel shape {prediction.shape}", flush=True)


if __name__ == "__main__":
    main()
