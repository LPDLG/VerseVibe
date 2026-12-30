"""Read PKMT theme and emotion predictions from the local Poka runtime."""

import gc
import os
from pathlib import Path

import torch


def load_poka_conditions(args, poka_root):
    from extract_poka_theme_emotion import (
        EMOTION_TO_ID,
        THEME_TO_ID,
        clean_emotions,
        clean_theme,
        load_model,
        parse_top_items,
    )

    previous_cwd = Path.cwd()
    try:
        os.chdir(poka_root)
        config, vocab, graph, ccpm, model, predict = load_model(
            args.poka_config,
            args.poka_checkpoint,
            args.poka_graph,
            args.poka_ccpm,
        )
        with torch.inference_mode():
            result = predict(
                args.text,
                config,
                vocab,
                model,
                graph,
                ccpm,
                threshold=0.0,
                top_k=None,
                knowledge_weight=args.knowledge_weight,
            )
    finally:
        os.chdir(previous_cwd)
    theme_top = parse_top_items(result["theme_top5"])
    emotion_top = parse_top_items(result["emotion_top5"])
    theme, theme_reason = clean_theme(args.title, args.text, theme_top)
    emotions, emotion_reason = clean_emotions(args.title, args.text, emotion_top, count=2)
    if len(emotions) != 2:
        raise RuntimeError(f"Poka cleaning must return two emotions, got {emotions}")
    output = {
        "theme": theme,
        "theme_id": int(THEME_TO_ID[theme]),
        "emotions": emotions,
        "emotion_ids": [int(EMOTION_TO_ID[label]) for label in emotions],
        "theme_clean_reason": theme_reason,
        "emotion_clean_reason": emotion_reason,
        "raw_theme_top5": [
            {"label": label, "score": score} for label, score in theme_top
        ],
        "raw_emotion_top5": [
            {"label": label, "score": score} for label, score in emotion_top
        ],
    }
    del model, config, vocab, graph, ccpm, result
    gc.collect()
    return output
