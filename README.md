# HiFi-GAN speech synthesis

The project trains a HiFi-GAN vocoder on LJSpeech and fine-tunes it on mel spectrograms predicted by SpeechBrain Tacotron2.

## Install

Clone the repository.

```bash
git clone https://github.com/antipula38/tts.git
cd tts
```

Install `uv` if it is not already available.

```bash
python3 -m pip install uv
uv --version
```

Create and activate a virtual environment, then install the project dependencies.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
bash scripts/setup_env.sh
python --version
```

## Download models and logs

Download the fine-tuned HiFi-GAN checkpoint, NISQA-TTS, Tacotron2 and weights.

```bash
WEIGHTS_URL='https://drive.google.com/file/d/1lN7J88-ig7kbMB80FLj5sylVMCxCFzzE/view'
.venv/bin/python scripts/download_resources.py models --weights-url "$WEIGHTS_URL"
```


## Demo

Open demo.ipynb in a fresh Google Colab runtime for an example of how to run the inference and evaluation scripts.

## Run inference from the terminal

Use UTF-8 transcriptions with the following layout.

```text
eval_data/
└── transcriptions/
    ├── UtteranceID1.txt
    └── UtteranceID2.txt
```

For a local dataset, run:

```bash
.venv/bin/python synthesize.py \
  dataset.root=eval_data \
  checkpoint=resources/checkpoints/best_nisqa.pth \
  output_dir=results/assignment_synthesis
```



To synthesize a typed prompt:

```bash
.venv/bin/python synthesize.py \
  'query="I have a pen I have an apple Uh Apple-pen."' \
  query_id=apple_pen \
  checkpoint=resources/checkpoints/best_nisqa.pth \
  output_dir=results/assignment_query
```


## Train on LJSpeech

Extract LJSpeech 1.1 into `data/LJSpeech-1.1` so it contains `metadata.csv` and `wavs/`.
### Main training

```bash
MPLBACKEND=Agg .venv/bin/python train.py \
  --config-name experiments/v1_msd_medium_preemphasis \
  datasets.root=data/LJSpeech-1.1 \
  trainer.n_epochs=10 \
  trainer.nisqa_patience=3 \
  trainer.save_period=1 \
  dataloader.batch_size=16 \
  dataloader.num_workers=2 \
  writer.mode=online \
  writer.run_name=test_run
```

Set `COMET_API_KEY` in your environment for online logging.

### Fine-tune on Tacotron2 mels

Prepare mel spectrograms for the dataset before starting fine-tuning.

```bash
.venv/bin/python prepare_tacotron2_mels.py \
  --dataset-root data/LJSpeech-1.1 \
  --cache-dir data/tacotron2_ljspeech_mels \
  --device cpu
```

```bash
MPLBACKEND=Agg .venv/bin/python train.py \
  --config-name experiments/v1_msd_medium_tacotron2_finetune \
  datasets.root=data/LJSpeech-1.1 \
  datasets.tacotron2_mel_dir=data/tacotron2_ljspeech_mels \
  trainer.from_pretrained=saved/v1_msd_medium_groups8_preemphasis0_85_final/best_nisqa.pth \
  trainer.resume_from=null \
  mel._target_=src.transforms.tacotron2_mel.Tacotron2LogMelSpectrogram \
  audio.fmax_input=8000 \
  audio.fmax_loss=8000 \
  dataloader.batch_size=16 \
  dataloader.num_workers=2 \
  writer.mode=online
```

## Evaluate NISQA-TTS MOS

### Score generated WAVs


```bash
WAV_DIR="$PWD/results/assignment_synthesis"
MOS_DIR="$PWD/results/assignment_mos"
mkdir -p "$MOS_DIR"
(
  cd NISQA
  MPLBACKEND=Agg ../.venv/bin/python run_predict.py \
    --mode predict_dir \
    --pretrained_model weights/nisqa_tts.tar \
    --data_dir "$WAV_DIR" \
    --bs 8 \
    --output_dir "$MOS_DIR"
)
```

The predictor saves per-file scores in `results/assignment_mos/NISQA_results.csv`.

