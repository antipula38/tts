"""Download inference assets and prepare evaluation transcriptions."""

import argparse
import json
import shutil
import stat
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile


ROOT = Path(__file__).resolve().parents[1]
NISQA_URL = "https://github.com/gabrielmittag/NISQA.git"
NISQA_REVISION = "fe84f0f252abec382b24367d5b22498a7ce34dbb"


def is_yandex_url(url):
    host = urlsplit(url).hostname or ""
    return host in {"yadi.sk", "disk.yandex.ru", "disk.yandex.com", "disk.yandex.kz",
                    "disk.yandex.by", "disk.yandex.uz", "disk.yandex.com.tr"}


def yandex_resource(url, action="", **options):
    query = urlencode({"public_key": url, **options})
    endpoint = "https://cloud-api.yandex.net/v1/disk/public/resources"
    with urlopen(f"{endpoint}{action}?{query}", timeout=30) as response:
        return json.load(response)


def resolve_download_url(url):
    if is_yandex_url(url):
        return yandex_resource(url, "/download")["href"]
    return url


def download_file(url, destination):
    if urlsplit(url).hostname in {"drive.google.com", "docs.google.com"}:
        import gdown

        downloaded = gdown.download(url, str(destination), fuzzy=True)
        if not downloaded or not destination.is_file() or not destination.stat().st_size:
            raise RuntimeError("Could not download the file. Check public Google Drive access.")
        return

    direct_url = resolve_download_url(url)
    with urlopen(direct_url, timeout=120) as response, destination.open("wb") as stream:
        shutil.copyfileobj(response, stream)


def extract_zip(archive, destination):
    destination.mkdir()
    with ZipFile(archive) as source:
        for member in source.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive entry: {member.filename}")
        source.extractall(destination)


def is_torch_checkpoint(path):
    if not is_zipfile(path):
        return False
    with ZipFile(path) as archive:
        return any(Path(member).name == "data.pkl" for member in archive.namelist())


def install_weights(url):
    resources = ROOT / "resources"
    checkpoint = resources / "checkpoints" / "best_nisqa.pth"
    receipt = resources / "weights_source.txt"
    if (
        checkpoint.is_file()
        and receipt.is_file()
        and receipt.read_text(encoding="utf-8").strip() == url
        and is_torch_checkpoint(checkpoint)
    ):
        print(f"Using cached checkpoint: {checkpoint}", flush=True)
        return
    resources.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tts-weights-", dir=resources) as directory:
        work = Path(directory)
        downloaded = work / "download"
        download_file(url, downloaded)
        if is_torch_checkpoint(downloaded):
            source = downloaded
        elif is_zipfile(downloaded):
            bundle = work / "bundle"
            extract_zip(downloaded, bundle)
            matches = sorted(bundle.rglob("best_nisqa.pth"))
            if len(matches) != 1 or not is_torch_checkpoint(matches[0]):
                raise ValueError("The ZIP must contain a single valid best_nisqa.pth checkpoint.")
            source = matches[0]
            logs = source.parent.parent / "logs"
            if logs.is_dir():
                shutil.copytree(logs, resources / "logs", dirs_exist_ok=True)
            baseline = source.with_name("before_finetune.pth")
            if baseline.is_file():
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                baseline.replace(checkpoint.with_name("before_finetune.pth"))
        else:
            raise ValueError("Expected a PyTorch .pth checkpoint or a ZIP containing best_nisqa.pth.")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        source.replace(checkpoint)
        receipt.write_text(url + "\n", encoding="utf-8")
    print(f"Saved checkpoint: {checkpoint}", flush=True)


def install_logs(url):
    destination = ROOT / "resources" / "logs"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="tts-logs-", dir=destination.parent) as directory:
        work = Path(directory)
        archive = work / "logs.zip"
        download_file(url, archive)
        extracted = work / "logs"
        extract_zip(archive, extracted)
        nested = extracted / "logs"
        shutil.copytree(nested if nested.is_dir() else extracted, destination, dirs_exist_ok=True)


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


def download_yandex_transcriptions(url, destination):
    transcriptions = destination / "transcriptions"
    transcriptions.mkdir(parents=True)
    offset = 0
    while True:
        response = yandex_resource(url, path="/transcriptions", limit=100, offset=offset)
        page = response["_embedded"]
        for item in page["items"]:
            name = item["name"]
            if item["type"] != "file" or not name.endswith(".txt"):
                continue
            if Path(name).name != name or "\\" in name:
                raise ValueError(f"Invalid transcription filename: {name}")
            direct = yandex_resource(url, "/download", path=f"/transcriptions/{name}")["href"]
            download_file(direct, transcriptions / name)
        offset += len(page["items"])
        if offset >= page["total"]:
            return
        if not page["items"]:
            raise RuntimeError("Yandex Disk did not return all transcription files.")


def install_dataset(url, output):
    output = output.expanduser().resolve()
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="tts-dataset-", dir=output.parent) as directory:
            work = Path(directory)
            archive, extracted = work / "dataset.zip", work / "dataset"
            if is_yandex_url(url) and yandex_resource(url, limit=1)["type"] == "dir":
                download_yandex_transcriptions(url, extracted)
            else:
                download_file(url, archive)
                extract_zip(archive, extracted)
            dataset_root(extracted)
            extracted.rename(output)
    print(dataset_root(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="Download checkpoints, logs, Tacotron2 and NISQA.")
    models.add_argument("--weights-url", required=True, help="Public file link to a .pth or ZIP.")
    models.add_argument("--logs-url", help="Optional public ZIP containing training logs.")
    dataset = commands.add_parser("dataset", help="Fetch a public Yandex Disk folder or ZIP, or a direct ZIP link.")
    dataset.add_argument("url")
    dataset.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dataset":
        install_dataset(args.url, args.output)
    else:
        install_weights(args.weights_url)
        if args.logs_url:
            install_logs(args.logs_url)
        install_nisqa()
        install_tacotron2()


if __name__ == "__main__":
    main()
