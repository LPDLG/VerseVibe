"""Encode the five segments with a local BERT-CCPoem checkpoint."""

import gc

import numpy as np
import torch
import torch.nn.functional as F

from .segments import make_five_segments, split_poem_lines


def mean_pooling(hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
    return (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class PoemEncoder:
    def __init__(self, model_dir):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        self.model.eval()

    def encode(self, texts):
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
            emb = mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
            emb = F.normalize(emb, p=2, dim=1)
        return emb.cpu().numpy().astype(np.float32)


def encode_poem(text, bert_model):
    segments = make_five_segments(split_poem_lines(text))
    encoder = PoemEncoder(str(bert_model))
    embedding = encoder.encode(segments)
    if embedding.shape != (5, 512):
        raise RuntimeError(f"expected BERT-CCPoem embedding [5,512], got {embedding.shape}")
    del encoder
    gc.collect()
    return segments, embedding
