# VerseVibe

Music generation from classical Chinese poetry and valence–arousal scores.

## Contents

- [modules/](modules/): PKMT conditioning, PEAQ-Fusion prediction and losses, and EDSA sampling and losses.
- [poetry/](poetry/): poem segmentation and BERT-CCPoem encoding.
- [audio/](audio/): conditional diffusion and WAV export.
- [training/](training/): training scripts and data loaders for PEAQ-Fusion and EDSA.
- [inference.py](inference.py): single-poem inference.
- [samples/](samples/README.md): ten classical Chinese poems and their audio clips.

This release includes selected scripts and listening samples. The full model
implementations, training data and checkpoints are not included.
