from torch import nn
from torch.nn import functional as F


class HiFiGANLoss(nn.Module):
    def __init__(self, feature_weight, mel_weight):
        super().__init__()
        self.feature_weight = feature_weight
        self.mel_weight = mel_weight

    @staticmethod
    def _adv_discriminator(real_logits, fake_logits):
        return (real_logits - 1).square().mean() + fake_logits.square().mean()

    @staticmethod
    def _adv_generator(fake_logits):
        return (fake_logits - 1).square().mean()

    def discriminator(self, real_outputs, fake_outputs):
        return sum(self._adv_discriminator(real[0], fake[0]) for real, fake in zip(real_outputs, fake_outputs, strict=True))

    def generator(self, real_outputs, fake_outputs, mel_error):
        adv_generator = sum(self._adv_generator(logits) for logits, _ in fake_outputs)
        feature_matching = 0
        for (_, real_maps), (_, fake_maps) in zip(real_outputs, fake_outputs, strict=True):
            feature_matching += sum(F.l1_loss(fake, real.detach()) for real, fake in zip(real_maps, fake_maps, strict=True))

        total = adv_generator + self.feature_weight * feature_matching + self.mel_weight * mel_error
        return {"loss": total, "loss_adv": adv_generator, "loss_fm": feature_matching, "loss_mel": mel_error}