"""PEAQ-Fusion reconstruction and counterfactual objectives."""

import torch
import torch.nn.functional as F


def counterfactual_outputs(model, inputs, low, high):
    v = inputs["v_norm"]
    a = inputs["a_norm"]
    repeated = {
        key: value.repeat((4,) + (1,) * (value.ndim - 1))
        for key, value in inputs.items()
        if key not in ("v_norm", "a_norm")
    }
    repeated["v_norm"] = torch.cat(
        [torch.full_like(v, low), torch.full_like(v, high), v, v]
    )
    repeated["a_norm"] = torch.cat(
        [a, a, torch.full_like(a, low), torch.full_like(a, high)]
    )
    return model(**repeated).chunk(4, dim=0)


def compute_loss(model, prediction, auxiliary, target, inputs, target_std, args, train):
    scaled_error = (prediction - target) / target_std.unsqueeze(0)
    reconstruction = torch.mean(scaled_error**2)
    v_low, v_high, a_low, a_high = counterfactual_outputs(
        model, inputs, args.counterfactual_low, args.counterfactual_high
    )
    v_response = v_high[:, 0] - v_low[:, 0]
    a_response = a_high[:, 1] - a_low[:, 1]
    monotonic = torch.mean(F.relu(args.brightness_margin - v_response) ** 2)
    monotonic = monotonic + torch.mean(F.relu(args.activity_margin - a_response) ** 2)
    invariance = F.mse_loss(v_high[:, 1], v_low[:, 1])
    invariance = invariance + F.mse_loss(a_high[:, 0], a_low[:, 0])

    if train:
        permutation = torch.randperm(prediction.shape[0], device=prediction.device)
    else:
        permutation = torch.roll(
            torch.arange(prediction.shape[0], device=prediction.device), shifts=1
        )
    shuffled = dict(inputs)
    for key in ("poem_embedding", "theme_id", "emotion1_id", "emotion2_id"):
        shuffled[key] = inputs[key][permutation]
    shuffled_prediction = model(**shuffled)
    real_brightness_error = (prediction[:, 0] - target[:, 0]) ** 2
    shuffled_brightness_error = (shuffled_prediction[:, 0] - target[:, 0]) ** 2
    semantic_rank = torch.mean(
        F.relu(args.semantic_margin + real_brightness_error - shuffled_brightness_error)
    )
    residual_penalty = torch.mean(auxiliary["residual_logits"] ** 2)
    total = (
        reconstruction
        + args.monotonic_weight * monotonic
        + args.invariance_weight * invariance
        + args.semantic_rank_weight * semantic_rank
        + args.residual_weight * residual_penalty
    )
    metrics = {
        "loss": total,
        "normalized_reconstruction_mse": reconstruction,
        "brightness_mse": F.mse_loss(prediction[:, 0], target[:, 0]),
        "activity_mse": F.mse_loss(prediction[:, 1], target[:, 1]),
        "prototype_brightness_mse": F.mse_loss(auxiliary["prior"][:, 0], target[:, 0]),
        "prototype_activity_mse": F.mse_loss(auxiliary["prior"][:, 1], target[:, 1]),
        "monotonic_loss": monotonic,
        "invariance_loss": invariance,
        "semantic_rank_loss": semantic_rank,
        "residual_penalty": residual_penalty,
        "v_response": v_response.mean(),
        "a_response": a_response.mean(),
        "v_positive_rate": (v_response > 0).float().mean(),
        "a_positive_rate": (a_response > 0).float().mean(),
        "semantic_brightness_gap": (shuffled_brightness_error - real_brightness_error).mean(),
    }
    return total, metrics
