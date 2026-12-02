import torch
from librosa.filters import mel
from torch import nn
from torch.nn import functional as F


class LogMelSpectrogram(nn.Module):
    def __init__(self, sample_rate, n_fft, win_size, hop_size, n_mels, fmin, fmax):
        super().__init__()
        self.n_fft = n_fft
        self.win_size = win_size
        self.hop_size = hop_size
        self.padding = (n_fft - hop_size) // 2
        mel_basis = mel(sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, norm="slaney")
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis))
        self.register_buffer("window", torch.hann_window(win_size))

    def forward(self, audio):
        min_samples = max(self.hop_size, self.padding + 1)
        if audio.size(-1) < min_samples:
            audio = F.pad(audio, (0, min_samples - audio.size(-1)))
        audio = F.pad(audio, (self.padding, self.padding), mode="reflect").squeeze(1)
        spectrum = torch.stft(audio, self.n_fft, self.hop_size, self.win_size, self.window, center=False, return_complex=True)
        magnitude = (spectrum.real.square() + spectrum.imag.square() + 1e-9).sqrt()
        return (self.mel_basis @ magnitude).clamp_min(1e-5).log()