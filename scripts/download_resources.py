"""Install demo checkpoints, logs and acoustic models, or fetch an evaluation ZIP."""

import argparse
import json
import shutil
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/antipula38/tts/releases/download/v1.0.0/tts_resources.zip"
NISQA_URL = "https://github.com/gabrielmittag/NISQA.git"
NISQA_REVISION = "fe84f0f252abec382b24367d5b22498a7ce34dbb"


def resolve_download_url(url):
    host = urlsplit(url).hostname or ""
    if host == "yadi.sk" or host.startswith("disk.yandex."):
        query = urlencode({"public_key": url})
        endpoint = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
        with urlopen(f"{endpoint}?{query}", timeout=30) as response:
            return json.load(response)["href"]
    return url


def download_zip(url, archive):
    direct_url = resolve_download_url(url)
    with urlopen(direct_url, timeout=120) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)


def extract_zip(archive, destination):
    destination.mkdir()
    with ZipFile(archive) as source:
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive entry: {member.filename}")
        source.extractall(destination)


def validate_release(directory):
    checkpoints = directory / "checkpoints"
    for name in ("best_nisqa.pth", "before_finetune.pth"):
        path = checkpoints / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing checkpoint in release: {path}")
    if not any(path.is_file() for path in (directory / "logs").rglob("*")):
        raise FileNotFoundError(f"Missing experiment logs in {directory / 'logs'}")


def install_release(url):
    destination = ROOT / "resources"
    if destination.exists():
        validate_release(destination)
        print(f"Using existing release: {destination}", flush=True)
        return
    with TemporaryDirectory(prefix="tts-release-", dir=ROOT) as directory:
        work = Path(directory)
        archive, extracted = work / "resources.zip", work / "bundle"
        print(f"Downloading checkpoints and logs: {url}", flush=True)
        download_zip(url, archive)
        extract_zip(archive, extracted)
        validate_release(extracted)
        extracted.rename(destination)


def install_nisqa():
    destination = ROOT / "NISQA"
    if not destination.exists():
        with TemporaryDirectory(prefix="tts-nisqa-", dir=ROOT) as directory:
            checkout = Path(directory) / "NISQA"
            subprocess.run(
                ["git", "clone", "--quiet", NISQA_URL, str(checkout)], check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--quiet", "--detach", NISQA_REVISION],
                check=True,
            )
            checkout.rename(destination)
    if not (destination / "run_predict.py").is_file() or not (
        destination / "weights" / "nisqa_tts.tar"
    ).is_file():
        raise FileNotFoundError(f"Incomplete NISQA installation: {destination}")


def install_tacotron2():
    import yaml
    from huggingface_hub import snapshot_download

    config = yaml.safe_load(
        (ROOT / "src/configs/synthesize.yaml").read_text(encoding="utf-8")
    )["acoustic"]
    snapshot_download(
        repo_id=config["source"],
        revision=config["revision"],
        allow_patterns=["hyperparams.yaml", "model.ckpt"],
    )


def dataset_root(directory):
    matches = [
        path.parent for path in directory.rglob("transcriptions")
        if path.is_dir()
        and "__MACOSX" not in path.relative_to(directory).parts
        and any(item.is_file() for item in path.glob("*.txt"))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one transcriptions/ directory containing .txt files in {directory}; "
            f"found {len(matches)}."
        )
    return matches[0]


def install_dataset(url, output):
    output = output.expanduser().resolve()
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="tts-dataset-", dir=output.parent) as directory:
            work = Path(directory)
            archive, extracted = work / "dataset.zip", work / "dataset"
            download_zip(url, archive)
            extract_zip(archive, extracted)
            dataset_root(extracted)
            extracted.rename(output)
    print(dataset_root(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="Download checkpoints, logs, Tacotron2 and NISQA.")
    models.add_argument("--release-url", default=RELEASE_URL)
    dataset = commands.add_parser("dataset", help="Fetch a public Yandex Disk or direct ZIP link.")
    dataset.add_argument("url")
    dataset.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dataset":
        install_dataset(args.url, args.output)
    else:
        install_release(args.release_url)
        install_nisqa()
        install_tacotron2()


if __name__ == "__main__":
    main()
