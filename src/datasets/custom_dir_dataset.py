from pathlib import Path
from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, root: str | Path):
        directory = Path(root).expanduser() / "transcriptions"
        if not directory.is_dir():
            raise FileNotFoundError(f"Transcription directory does not exist: {directory}")

        self.files = sorted(path for path in directory.glob("*.txt") if path.is_file())
        if not self.files:
            raise ValueError(f"No .txt transcriptions found in {directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            raise ValueError(f"Empty transcription: {path}")

        return {"utterance_id": path.stem, "text": text}