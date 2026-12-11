import random

import torch
from omegaconf import OmegaConf
from torch.nn import functional as F

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
from src.metrics.mos import NISQATTSMetric


class Trainer(BaseTrainer):
    def __init__(self, optimizer_d, scheduler_d, mel_input, mel_loss, **kwargs):
        self.optimizer_d = optimizer_d
        self.scheduler_d = scheduler_d
        self.mel_input = mel_input
        self.mel_loss = mel_loss
        self._nisqa_best_score = float("-inf")
        self._nisqa_no_improvement = 0
        super().__init__(**kwargs)
        self.evaluation_metrics = MetricTracker("loss_mel", writer=self.writer)

    def train(self):
        self._train_process()

    def _train_epoch(self, epoch):
        logs = super()._train_epoch(epoch)
        self.lr_scheduler.step()
        self.scheduler_d.step()
        return logs

    def process_batch(self, batch, metrics):
        batch = self.move_batch_to_device(batch)
        real = batch["audio"]
        mel = batch["mel"] if "mel" in batch else self.mel_input(real)
        generated = self.model(mel)
        mel_error = F.l1_loss(self.mel_loss(generated), self.mel_loss(real))
        batch["generated"] = generated.detach()

        mos_waveforms = getattr(self, "_mos_waveforms", None)
        if mos_waveforms is not None:
            mos_waveforms.extend(batch["generated"].cpu().unbind(dim=0))

        if not self.is_train:
            metrics.update("loss_mel", mel_error.item())
            limit = self.cfg_trainer.validation_examples_to_log
            remaining = max(0, limit - len(self._validation_examples))

            for index in range(min(remaining, real.size(0))):
                example = {
                    "audio_ids": batch["audio_ids"][index],
                    "text": batch["text"][index],
                    "reference": real[index].detach().cpu(),
                    "generated": generated[index].detach().cpu(),
                }
                self._validation_examples.append(example)

            return batch

        self.optimizer_d.zero_grad(set_to_none=True)
        real_outputs = self.model.discriminate(real)
        fake_outputs = self.model.discriminate(generated.detach())
        discriminator_loss = self.criterion.discriminator(real_outputs, fake_outputs)
        del real_outputs, fake_outputs
        discriminator_loss.backward()
        self.optimizer_d.step()
        self.optimizer_d.zero_grad(set_to_none=True)

        self.optimizer.zero_grad(set_to_none=True)
        self.model.discriminators.requires_grad_(False)

        try:
            with torch.no_grad():
                real_outputs = self.model.discriminate(real)
            fake_outputs = self.model.discriminate(generated)
            losses = self.criterion.generator(real_outputs, fake_outputs, mel_error)
            losses["loss"].backward()
            self.optimizer.step()
        finally:
            self.model.discriminators.requires_grad_(True)

        losses["loss_d"] = discriminator_loss
        for name, value in losses.items():
            batch[name] = value.detach()
            metrics.update(name, batch[name].item())
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode != "val":
            return

        sample_rate = self.config.audio.sample_rate
        for example in self._validation_examples:
            name = f'{example["audio_ids"]}_step_{self.writer.step}'
            self.writer.add_audio(f"{name}_generated.wav", example["generated"], sample_rate)
            self.writer.add_audio(f"{name}_reference.wav", example["reference"], sample_rate)
            self.writer.add_text(f"{name}_text", example["text"])

    def _save_checkpoint(self, epoch, save_best=False, only_best=False):
        state = {
            "epoch": epoch,
            "monitor_best": self.mnt_best,
            "config": OmegaConf.to_container(self.config, resolve=True),
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "optimizer_d": self.optimizer_d.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scheduler_d": self.scheduler_d.state_dict(),
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            "nisqa_best_score": self._nisqa_best_score,
            "nisqa_no_improvement": self._nisqa_no_improvement,
        }
        names = ["last.pth"]
        if save_best:
            names.append("model_best.pth")

        measurement = getattr(self, "_nisqa_for_checkpoint", None)
        if measurement is not None and measurement[0] == epoch:
            score = measurement[1]
            state["nisqa_tts_val"] = score

            best_path = self.checkpoint_dir / "best_nisqa.pth"
            best_score = float("-inf")
            if best_path.is_file():
                previous_best = torch.load(
                    best_path,
                    map_location="cpu",
                    weights_only=True,
                    mmap=True,
                )
                best_score = previous_best["nisqa_tts_val"]

            if score > best_score:
                names.append("best_nisqa.pth")

        for name in names:
            destination = self.checkpoint_dir / name
            temporary = destination.with_suffix(".tmp")
            try:
                torch.save(state, temporary)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)

        self.logger.info(f"Saved checkpoint at epoch {epoch}.")


    def _resume_checkpoint(self, resume_path):
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        self._nisqa_best_score = checkpoint.get("nisqa_best_score", float("-inf"))
        self._nisqa_no_improvement = checkpoint.get("nisqa_no_improvement", 0)
        curr_config = OmegaConf.to_container(self.config, resolve=True)
        for name in ("model", "audio", "mel", "loss_function", "optimizer", "lr_scheduler"):
            if checkpoint["config"][name] != curr_config[name]:
                raise ValueError(f"The checkpoint uses a different {name} configuration.")
        self.mnt_best = checkpoint["monitor_best"]
        self.start_epoch = checkpoint["epoch"] + 1

        self.model.load_state_dict(checkpoint["state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.optimizer_d.load_state_dict(checkpoint["optimizer_d"])
        self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        self.scheduler_d.load_state_dict(checkpoint["scheduler_d"])
        
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if self.device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.device)
        self.logger.info(f"Checkpoint loaded. Resume training from epoch {self.start_epoch}")
    
    def _evaluation_epoch(self, epoch, part, dataloader):
        self._validation_examples = []

        collect_mos = part == "val" and epoch % 5 == 0
        mos_waveforms = [] if collect_mos else None
        self._mos_waveforms = mos_waveforms

        try:
            logs = super()._evaluation_epoch(epoch, part, dataloader)
        finally:
            self._mos_waveforms = None

        if collect_mos:
            score = NISQATTSMetric()(mos_waveforms,int(self.config.audio.sample_rate))
            self._nisqa_for_checkpoint = (epoch, float(score))

            self.writer.exp.log_metric(
                "nisqa_tts_val",
                score,
                step=epoch,
                epoch=epoch,
                include_context=False,
            )

        return logs

    def _monitor_performance(self, logs, not_improved_count):
        best, stop, not_improved_count = super()._monitor_performance(
            logs, not_improved_count
        )

        patience = self.cfg_trainer.get("nisqa_patience", 0)
        measurement = getattr(self, "_nisqa_for_checkpoint", None)

        if patience <= 0 or measurement is None or measurement[0] != logs["epoch"]:
            return best, stop, not_improved_count

        _, score = measurement
        if score > self._nisqa_best_score:
            self._nisqa_best_score = score
            self._nisqa_no_improvement = 0
        else:
            self._nisqa_no_improvement += 1

        if self._nisqa_no_improvement >= patience:
            self.logger.info(
                "Early stopping: NISQA-TTS did not improve for %d checks.", patience
            )
            stop = True

        return best, stop, not_improved_count