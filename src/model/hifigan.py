import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm, weight_norm


def normalized_generator_conv(layer, weight_init, use_weight_norm):
    nn.init.normal_(layer.weight, **weight_init)
    return weight_norm(layer) if use_weight_norm else layer


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation_pairs, negative_slope, weight_init, use_weight_norm):
        super().__init__()
        self.steps = nn.ModuleList()
        for first_dilation, second_dilation in dilation_pairs:
            first_padding = first_dilation * (kernel_size - 1) // 2
            second_padding = second_dilation * (kernel_size - 1) // 2
            first = nn.Conv1d(channels, channels, kernel_size, padding=first_padding, dilation=first_dilation)
            second = nn.Conv1d(channels, channels, kernel_size, padding=second_padding, dilation=second_dilation)

            step = nn.Sequential()
            step.append(nn.LeakyReLU(negative_slope))
            step.append(normalized_generator_conv(first, weight_init, use_weight_norm))
            step.append(nn.LeakyReLU(negative_slope))
            step.append(normalized_generator_conv(second, weight_init, use_weight_norm))
            self.steps.append(step)

    def forward(self, features):
        for step in self.steps:
            features = features + step(features)
        return features


class Upsample_MRF(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding, residual_kernels, dilation_pairs, negative_slope, weight_init, use_weight_norm):
        super().__init__()
        self.negative_slope = negative_slope
        stride = kernel_size // 2
        convolution = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.upsample = normalized_generator_conv(convolution, weight_init, use_weight_norm)
        self.mrf_branches = nn.ModuleList(ResidualBlock(out_channels, kernel, dilation_pairs, negative_slope, weight_init, use_weight_norm) for kernel in residual_kernels)

    def forward(self, features):
        features = self.upsample(F.leaky_relu(features, self.negative_slope))
        return sum(branch(features) for branch in self.mrf_branches)


class Generator(nn.Module):
    def __init__(self, n_mels, initial_channels, upsample_kernels, residual_kernels, dilation_pairs, negative_slope, post_negative_slope, use_weight_norm, weight_init, input_padding, upsample_paddings, post_padding):
        super().__init__()
        self.post_negative_slope = post_negative_slope
        input_conv = nn.Conv1d(n_mels, initial_channels, kernel_size=7, padding=input_padding)
        self.input_conv = weight_norm(input_conv) if use_weight_norm else input_conv
        self.stages = nn.Sequential()
        channels = initial_channels

        for kernel, padding in zip(upsample_kernels, upsample_paddings, strict=True):
            stage = Upsample_MRF(channels, channels // 2, kernel, padding, residual_kernels, dilation_pairs, negative_slope, weight_init, use_weight_norm)
            self.stages.append(stage)
            channels //= 2

        output_conv = nn.Conv1d(channels, 1, kernel_size=7, padding=post_padding)
        self.output_conv = normalized_generator_conv(output_conv, weight_init, use_weight_norm)

    def forward(self, mel):
        features = self.stages(self.input_conv(mel))
        return torch.tanh(self.output_conv(F.leaky_relu(features, self.post_negative_slope)))

class ConvDiscriminator(nn.Module):
    def __init__(self, convolutions, output_conv, negative_slope):
        super().__init__()
        self.convolutions = nn.ModuleList(convolutions)
        self.output_conv = output_conv
        self.negative_slope = negative_slope

    def forward(self, features):
        feature_maps = []
        for convolution in self.convolutions:
            features = F.leaky_relu(convolution(features), self.negative_slope)
            feature_maps.append(features)
        logits = self.output_conv(features)
        feature_maps.append(logits)
        return logits.flatten(1), feature_maps


class PeriodDiscriminator(ConvDiscriminator):
    def __init__(self, period,  negative_slope, conv_padding, last_stride, post_stride, post_padding):
        channels = (1, 64, 128, 256, 512, 1024)
        strides = (3, 3, 3, 3, last_stride)
        layers = []
        for in_channels, out_channels, stride in zip(channels[:-1], channels[1:], strides, strict=True):
            convolution = nn.Conv2d(in_channels, out_channels, (5, 1), stride=(stride, 1), padding=tuple(conv_padding))
            layers.append(weight_norm(convolution))
        output_conv = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), stride=(post_stride, 1), padding=tuple(post_padding)))
        super().__init__(layers, output_conv, negative_slope)
        self.period = period

    def forward(self, audio):
        padding = (-audio.size(-1)) % self.period
        if padding:
            audio = F.pad(audio, (0, padding), mode="reflect")
        batch_size, channels, _ = audio.shape
        periods = audio.reshape(batch_size, channels, -1, self.period)
        return super().forward(periods)


class MPD(nn.Module):
    def __init__(self, periods, negative_slope, conv_padding, last_stride, post_stride, post_padding):
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(period, negative_slope, conv_padding, last_stride, post_stride, post_padding) for period in periods)

    def forward(self, audio):
        return [discriminator(audio) for discriminator in self.discriminators]


class ScaleDiscriminator(ConvDiscriminator):
    def __init__(self, normalization, settings, output_conv, negative_slope):
        layers = []

        for in_channels, out_channels, kernel, stride, groups, padding in settings:
            convolution = nn.Conv1d(in_channels, out_channels, kernel, stride=stride, padding=padding, groups=groups)
            layers.append(normalization(convolution))

        output_layer = normalization(nn.Conv1d(settings[-1][1], **output_conv))
        super().__init__(layers, output_layer, negative_slope)


class MSD(nn.Module):
    def __init__(self, settings, output_conv, downsample, negative_slope, pre_emphasis=0.0):
        super().__init__()
        self.pre_emphasis = pre_emphasis
        self.discriminators = nn.ModuleList(
            ScaleDiscriminator(norm, settings, output_conv, negative_slope)
            for norm in (spectral_norm, weight_norm, weight_norm)
        )
        self.downsample = nn.AvgPool1d(**downsample)

    def forward(self, audio):
        results = []
        for index, discriminator in enumerate(self.discriminators):
            if index:
                audio = self.downsample(audio)
            scale_audio = audio
            if index == 0 and self.pre_emphasis > 0:
                first_part = (1.0 - self.pre_emphasis) * audio[:, :, :1]
                second_part = audio[:, :, 1:] - self.pre_emphasis * audio[:, :, :-1]
                scale_audio = torch.cat((first_part, second_part), dim=-1)

            results.append(discriminator(scale_audio))
        return results


class HiFiGAN(nn.Module):
    def __init__(self, generator, mpd, msd):
        super().__init__()
        self.generator = generator
        self.discriminators = nn.ModuleList([mpd, msd])

    def forward(self, mel):
        return self.generator(mel)

    def discriminate(self, audio):
        return [output for discriminator in self.discriminators for output in discriminator(audio)]