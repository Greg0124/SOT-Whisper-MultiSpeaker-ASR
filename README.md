# SOT-Whisper Multi-Speaker ASR

Official training code for the paper:

> Shao-Jung Chan and Kuang-Yow Lian, "Scaling multi-speaker speech recognition with high-quality synthetic data," Computer Speech & Language, 100, 101984, 2026.  
> Paper: https://www.sciencedirect.com/science/article/pii/S0885230826000471

This work studies how to scale single-channel multi-speaker ASR by fine-tuning Whisper with Serialized Output Training (SOT) and large-scale high-quality synthetic overlapped speech. The resulting SOT-Whisper system supports both single-speaker and two-speaker recognition, using `<|cc|>` as the serialized speaker separator token.

## Highlights

- Fine-tunes Hugging Face Whisper models for multi-speaker ASR with SOT.
- Supports on-the-fly two-speaker mixture construction from LibriSpeech utterance pairs.
- Provides the annotation files used for the Medium and Large model training setups.
- Reports state-of-the-art performance on LibriSpeechMix in the associated paper.

If this repository helps your research, please cite the paper:

```bibtex
@article{chan2026scaling,
  title = {Scaling multi-speaker speech recognition with high-quality synthetic data},
  author = {Chan, Shao-Jung and Lian, Kuang-Yow},
  journal = {Computer Speech \& Language},
  volume = {100},
  pages = {101984},
  year = {2026},
  doi = {10.1016/j.csl.2026.101984}
}
```

## Repository Layout

```text
.
├── train.py
├── whisper.py
├── mix_process.py
├── speed_process.py
├── librispeech_prepare.py
├── hparams/
│   ├── medium.yaml
│   └── large.yaml
├── annotations/
│   ├── D0_vcp.csv
│   ├── D0+sort2_vcp.csv
│   └── test_data/
│       ├── dev-clean-2mix.csv
│       ├── test-clean-2mix.csv
│       └── test-clean.csv
└── requirements.txt
```

## Data

Training audio is not included. Prepare the datasets locally:

- `LibriSpeech/` for the original LibriSpeech audio.
- `LibriSpeechMix-main/` for LibriSpeechMix evaluation audio.

The included annotation files use relative paths such as:

```text
LibriSpeech/train-clean-360/...
LibriSpeechMix-main/data/test-clean-2mix/...
```

Place those dataset folders in the repository root, or edit the CSV paths to match your local layout.

The two training annotations are large and should be stored with Git LFS:

- `annotations/D0_vcp.csv`: annotation for the Whisper Medium setup.
- `annotations/D0+sort2_vcp.csv`: annotation for the Whisper Large setup.

Before pushing to GitHub, install and enable Git LFS:

```bash
git lfs install
git lfs track "annotations/*.csv"
```

## Installation

Python 3.9 is recommended because this was the development environment used for the experiments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA driver if the default wheel is not appropriate for your machine.

## Training

Run from the repository root.

Whisper Medium:

```bash
python train.py hparams/medium.yaml --device=cuda:0
```

Whisper Large:

```bash
python train.py hparams/large.yaml --device=cuda:0
```

For multi-GPU training, use SpeechBrain's standard distributed launch options for recipes.

## Notes

- Checkpoints, logs, downloaded Whisper model cache, and WER output are written under `results/` and are ignored by Git.
- The code mixes two LibriSpeech utterances on the fly when a CSV row contains two audio paths joined by `_`.
- Single-speaker rows are read directly from the `wav` column.
- The training code adds `<|cc|>` to the Whisper tokenizer at runtime and expands the decoder embedding matrix accordingly.
