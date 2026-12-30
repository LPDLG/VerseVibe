# Training and inference

From the repository root, use Python with NumPy and PyTorch to inspect the scripts:

```bash
python -m training.train_peaq --help
python -m training.train_edsa --help
python inference.py --help
```

The training scripts are adapted from archived project code. They read existing
training and validation files. Use `--confirm-split` only after verifying that
the sets are disjoint. Neither script creates a new split.

- **PEAQ-Fusion:** provide the train and validation target CSVs, five-segment
  embeddings, label CSV and training statistics. See [attributes.py](attributes.py).
- **EDSA:** provide train and validation manifests, aligned latent and prompt
  caches, teacher attributes, training statistics and the frozen backbone.
  See [cache.py](cache.py).
- **Inference:** provide a Chinese poem and valence and arousal scores from 1 to 9.
  The default sampler is `dpmpp-3m-sde` with 30 steps, CFG scale 6.0 and
  control strength 1.0. These settings are separate from the listening format
  of the [samples](../samples/README.md).

Running the full pipeline requires additional project modules in `src/`
(`calibrated_global_qformer`, `edsa_control_adapter` and `extract_poka_theme_emotion`),
the Poka and Stable Audio runtimes in `third_party/`, local configurations,
knowledge resources, BERT-CCPoem, model checkpoints and the relevant inputs.
Audio synthesis uses CUDA, torchaudio and einops. The poem encoder uses
Transformers. Load checkpoints only from trusted sources.
