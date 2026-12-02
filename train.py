from math import prod

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging


@hydra.main(version_base=None, config_path="src/configs", config_name="hifigan_v2")
def main(config):
    set_random_seed(config.trainer.seed)
    project_config = OmegaConf.to_container(config, resolve=True)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger=logger, project_config=project_config, _recursive_=False, _convert_="all")

    device_name = config.trainer.device
    if device_name == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    device = torch.device(device_name)

    hop_size = config.audio.hop_size
    upsample_factor = prod(kernel // 2 for kernel in config.model.generator.upsample_kernels)
    if hop_size != upsample_factor or config.datasets.train.segment_size % hop_size:
        raise ValueError("The hop must equal the upsample factor and divide the training segment size.")

    dataloaders = get_dataloaders(config, device)
    
    model = instantiate(config.model).to(device)
    logger.info(model)

    optimizer_g = instantiate(config.optimizer, params=model.generator.parameters())
    optimizer_d = instantiate(config.optimizer, params=model.discriminators.parameters())
    scheduler_g = instantiate(config.lr_scheduler, optimizer=optimizer_g)
    scheduler_d = instantiate(config.lr_scheduler, optimizer=optimizer_d)
    
    try:
        mel_input = instantiate(config.mel).to(device)
        mel_loss = instantiate(config.mel, _target_="src.transforms.log_mel.LogMelSpectrogram", fmax=config.audio.fmax_loss).to(device)
        trainer = Trainer(
            model=model,
            criterion=instantiate(config.loss_function),
            metrics={"train": [], "inference": []},
            optimizer=optimizer_g,
            lr_scheduler=scheduler_g,
            optimizer_d=optimizer_d,
            scheduler_d=scheduler_d,
            mel_input=mel_input,
            mel_loss=mel_loss,
            text_encoder=None,
            config=config,
            device=device,
            dataloaders=dataloaders,
            logger=logger,
            writer=writer,
            skip_oom=False,
        )
        trainer.train()
    finally:
        writer.close()


if __name__ == "__main__":
    main()