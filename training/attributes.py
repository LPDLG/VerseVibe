"""Join precomputed poem features with training or validation targets."""

import csv
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class CalibratedGlobalDataset(Dataset):
    def __init__(self, csv_path, embedding_csv, poka_csv, high_conf_only=False):
        embedding_map = {
            row["poem_name"].strip(): row["poem_embedding_path"]
            for row in read_csv(embedding_csv)
        }
        poka_map = {}
        for row in read_csv(poka_csv):
            if high_conf_only and int(row.get("review_required", "0")) != 0:
                continue
            poka_map[row["poem_name"].strip()] = (
                int(row["final_theme_id"]),
                int(row["final_emotion1_id"]),
                int(row["final_emotion2_id"]),
            )
        self.samples = []
        self.skipped = 0
        for row in read_csv(csv_path):
            poem_name = row["poem_name"].strip()
            embedding_path = embedding_map.get(poem_name)
            if poem_name not in poka_map or not embedding_path or not os.path.exists(embedding_path):
                self.skipped += 1
                continue
            poem_embedding = np.load(embedding_path, allow_pickle=False).astype(np.float32)
            if poem_embedding.shape != (5, 512) or not np.isfinite(poem_embedding).all():
                raise ValueError(f"invalid poem embedding for {poem_name}: {poem_embedding.shape}")
            target = np.asarray(
                [
                    float(row["global_brightness_target"]),
                    float(row["global_perceptual_activity"]),
                ],
                dtype=np.float32,
            )
            if not np.isfinite(target).all():
                raise ValueError(f"non-finite target for {poem_name}")
            theme_id, emotion1_id, emotion2_id = poka_map[poem_name]
            self.samples.append(
                {
                    "poem_name": poem_name,
                    "poem_embedding": torch.from_numpy(poem_embedding),
                    "target": torch.from_numpy(target),
                    "v_norm": torch.tensor(float(row["V_norm"]), dtype=torch.float32),
                    "a_norm": torch.tensor(float(row["A_control_norm"]), dtype=torch.float32),
                    "theme_id": torch.tensor(theme_id, dtype=torch.long),
                    "emotion1_id": torch.tensor(emotion1_id, dtype=torch.long),
                    "emotion2_id": torch.tensor(emotion2_id, dtype=torch.long),
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def model_inputs(batch, device):
    return {
        key: batch[key].to(device, non_blocking=True)
        for key in ("poem_embedding", "v_norm", "a_norm", "theme_id", "emotion1_id", "emotion2_id")
    }
