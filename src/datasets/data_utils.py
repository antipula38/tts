from itertools import repeat

from hydra.utils import instantiate

from src.datasets.ljspeech_dataset import get_splits
from src.utils.init_utils import set_worker_seed


def inf_loop(dataloader):
    """
    Wrapper function for endless dataloader.
    Used for iteration-based training scheme.

    Args:
        dataloader (DataLoader): classic finite dataloader.
    """
    for loader in repeat(dataloader):
        yield from loader



def get_dataloaders(config, device):
    splits = get_splits(config.datasets.root, config.trainer.seed, config.datasets.validation_size)

    dataloaders = {}
    for part, audio_ids in splits.items():
        is_train = part == "train"
        dataset = instantiate(config.datasets[part], audio_ids=audio_ids)

        batch_size = config.dataloader.batch_size if is_train else 1
        num_workers = config.dataloader.num_workers
        if not is_train:
            num_workers = min(1, num_workers)

        dataloaders[part] = instantiate(
            config.dataloader,
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=is_train,
            shuffle=False,
            pin_memory=device.type == "cuda",
            worker_init_fn=set_worker_seed,
        )

    return dataloaders