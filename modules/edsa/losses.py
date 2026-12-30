"""Build attribute negatives and measure denoising errors."""

import torch
import torch.nn.functional as F


def make_attribute_negative(attributes, attribute_index):
    if attributes.shape[0] < 2:
        return None
    values = attributes[:, attribute_index].detach().float()
    distances = torch.abs(values[:, None] - values[None, :])
    distances.fill_diagonal_(float("-inf"))
    source = distances.argmax(dim=1)
    negative = attributes.clone()
    negative[:, attribute_index] = attributes[source, attribute_index]
    return negative


def per_sample_mse(prediction, target):
    return (prediction.float() - target.float()).pow(2).mean(dim=(1, 2))


def contrastive_metrics(correct_errors, wrong_errors, margin, active_mask=None):
    if active_mask is not None:
        active_mask = active_mask.bool()
        if not bool(active_mask.any()):
            zero = correct_errors.new_zeros(())
            return zero, zero, zero
        correct_errors = correct_errors[active_mask]
        wrong_errors = wrong_errors[active_mask]
    gap = wrong_errors - correct_errors.detach()
    hinge = F.relu(float(margin) - gap).mean()
    direction_accuracy = (gap > 0).float().mean()
    margin_accuracy = (gap >= float(margin)).float().mean()
    return hinge, direction_accuracy, margin_accuracy
