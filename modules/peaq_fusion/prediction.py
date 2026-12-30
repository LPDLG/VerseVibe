"""Predict acoustic conditions from text, labels and valence/arousal."""

import gc

import numpy as np
import torch


def predict_attributes(args, poka, poem_embedding):
    from calibrated_global_qformer import ATTRIBUTE_NAMES, CalibratedGlobalQFormer

    checkpoint = torch.load(args.qformer, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = CalibratedGlobalQFormer(
        low_prototypes=torch.tensor(config["low_prototypes"], dtype=torch.float32),
        high_prototypes=torch.tensor(config["high_prototypes"], dtype=torch.float32),
        hidden_dim=int(config["hidden_dim"]),
        num_heads=int(config["num_heads"]),
        num_layers=int(config["num_layers"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    v_norm = (args.V - 1.0) / 8.0
    a_norm = (args.A - 1.0) / 8.0
    with torch.inference_mode():
        output = model(
            torch.from_numpy(poem_embedding).unsqueeze(0),
            torch.tensor([v_norm], dtype=torch.float32),
            torch.tensor([a_norm], dtype=torch.float32),
            torch.tensor([poka["theme_id"]], dtype=torch.long),
            torch.tensor([poka["emotion_ids"][0]], dtype=torch.long),
            torch.tensor([poka["emotion_ids"][1]], dtype=torch.long),
            return_aux=True,
        )
    prediction = output["prediction"][0].cpu().numpy().astype(np.float32)
    prior = output["prior"][0].cpu().numpy().astype(np.float32)
    if prediction.shape != (2,) or not np.isfinite(prediction).all():
        raise RuntimeError(f"invalid Q-Former prediction: {prediction}")
    if np.any(prediction < 0.0) or np.any(prediction > 1.0):
        raise RuntimeError(f"Q-Former prediction outside [0,1]: {prediction}")
    result = {
        name: float(value) for name, value in zip(ATTRIBUTE_NAMES, prediction)
    }
    result["prototype_prior"] = {
        name: float(value) for name, value in zip(ATTRIBUTE_NAMES, prior)
    }
    result["qformer_epoch"] = int(checkpoint["epoch"])
    del model, checkpoint, output
    gc.collect()
    return result
