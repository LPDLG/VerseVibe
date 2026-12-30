"""Read cached conditions and audio latents for EDSA training."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_manifest(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class GTRACachedDataset(Dataset):
    """Read aligned GTRA conditions and Stable Audio latents by cache_index."""

    def __init__(self, manifest_path, max_samples=None, attribute_cache=None):
        self.manifest_path = str(Path(manifest_path).resolve())
        self.rows = read_manifest(self.manifest_path)
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
        if not self.rows:
            raise ValueError(f"Empty manifest: {self.manifest_path}")

        first = self.rows[0]
        self.attribute_source = "external_cache" if attribute_cache else "qformer_prediction"
        self.attribute_path = attribute_cache or first["qformer_prediction_cache"]
        self.latent_path = first["stable_latent_cache"]
        self.prompt_path = first["prompt_embedding_cache"]
        self.mask_path = first["prompt_mask_cache"]
        self._arrays = None
        self._validate_rows()

    def _validate_rows(self):
        expected_paths = {
            "stable_latent_cache": self.latent_path,
            "prompt_embedding_cache": self.prompt_path,
            "prompt_mask_cache": self.mask_path,
        }
        if self.attribute_source == "qformer_prediction":
            expected_paths["qformer_prediction_cache"] = self.attribute_path
        for row in self.rows:
            for key, expected in expected_paths.items():
                if row[key] != expected:
                    raise ValueError(f"Mixed cache paths in {self.manifest_path}: {key}")

    def _open_arrays(self):
        if self._arrays is None:
            self._arrays = {
                "attributes": np.load(self.attribute_path, mmap_mode="r"),
                "latents": np.load(self.latent_path, mmap_mode="r"),
                "prompts": np.load(self.prompt_path, mmap_mode="r"),
                "masks": np.load(self.mask_path, mmap_mode="r"),
            }
            total = len(self._arrays["attributes"])
            if any(len(array) != total for array in self._arrays.values()):
                raise ValueError("GTRA cache arrays do not share the same first dimension")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        self._open_arrays()
        row = self.rows[item]
        index = int(row["cache_index"])
        arrays = self._arrays
        return {
            "cache_index": index,
            "attributes": torch.from_numpy(np.array(arrays["attributes"][index], copy=True)).float(),
            "latent": torch.from_numpy(np.array(arrays["latents"][index], copy=True)),
            "prompt_embedding": torch.from_numpy(np.array(arrays["prompts"][index], copy=True)),
            "prompt_mask": torch.from_numpy(np.array(arrays["masks"][index], copy=True)).bool(),
            "poem_name": row["poem_name"],
        }


def describe_dataset(dataset):
    sample = dataset[0]
    return {
        "rows": len(dataset),
        "attribute_source": dataset.attribute_source,
        "attribute_cache": dataset.attribute_path,
        "attribute_shape": list(sample["attributes"].shape),
        "latent_shape": list(sample["latent"].shape),
        "prompt_shape": list(sample["prompt_embedding"].shape),
        "mask_shape": list(sample["prompt_mask"].shape),
    }
