#!/usr/bin/env python
"""Generate music from a poem and V-A scores."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from audio.generation import generate_audio
from modules.peaq_fusion.prediction import predict_attributes
from modules.pkmt.conditions import load_poka_conditions
from modules.pkmt.prompt import build_music_prompt
from poetry.encoding import encode_poem


PROJECT_ROOT = Path(__file__).absolute().parent
SCRIPTS_DIR = PROJECT_ROOT / "src"
POKA_ROOT = PROJECT_ROOT / "third_party/Poka"
STABLE_AUDIO_ROOT = PROJECT_ROOT / "third_party/stable-audio"

DEFAULT_BERT = PROJECT_ROOT / "models/bert_ccpoem"
DEFAULT_QFORMER = PROJECT_ROOT / "checkpoints/qformer/best_model.pt"
DEFAULT_EDSA = PROJECT_ROOT / "checkpoints/edsa_v1/best_model.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
DEFAULT_MAPPING = PROJECT_ROOT / "configs/music_prompt_mapping_final.json"
DEFAULT_POKA_CONFIG = PROJECT_ROOT / "configs/poka_poetry_cpu.json"
DEFAULT_POKA_GRAPH = POKA_ROOT / "add/kg_v2/runtime_graph.json"
DEFAULT_POKA_CCPM = POKA_ROOT / "add/kg_v2/generated/ccpm_translation_index.json"


def ensure_local_imports():
    for path in (SCRIPTS_DIR, POKA_ROOT, STABLE_AUDIO_ROOT):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def va_score(value, name):
    value = float(value)
    if not 1.0 <= value <= 9.0:
        raise argparse.ArgumentTypeError(f"{name} must be in [1, 9], got {value}")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="VerseVibe: poem + V-A -> Poka prompt + Q-Former attributes -> EDSA audio"
    )
    parser.add_argument("--title", default="用户输入")
    parser.add_argument("--text", required=True)
    parser.add_argument("--V", required=True, type=lambda x: va_score(x, "V"))
    parser.add_argument("--A", required=True, type=lambda x: va_score(x, "A"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--attributes-only", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg-scale", type=float, default=6.0)
    parser.add_argument("--sampler", default="dpmpp-3m-sde")
    parser.add_argument("--control-strength", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")

    parser.add_argument("--bert-model", default=str(DEFAULT_BERT))
    parser.add_argument("--qformer", default=str(DEFAULT_QFORMER))
    parser.add_argument("--edsa", default=str(DEFAULT_EDSA))
    parser.add_argument("--prompt-mapping", default=str(DEFAULT_MAPPING))
    parser.add_argument("--poka-config", default=str(DEFAULT_POKA_CONFIG))
    parser.add_argument("--poka-graph", default=str(DEFAULT_POKA_GRAPH))
    parser.add_argument("--poka-ccpm", default=str(DEFAULT_POKA_CCPM))
    parser.add_argument(
        "--poka-checkpoint",
        default=str(PROJECT_ROOT / "checkpoints/poka/best_macro_Poka"),
    )
    parser.add_argument("--knowledge-weight", type=float, default=0.7)
    parser.add_argument(
        "--stable-config", default=str(PROJECT_ROOT / "configs/model_config.json")
    )
    parser.add_argument(
        "--stable-checkpoint",
        default=str(PROJECT_ROOT / "models/stable_audio_open_1_0/model.safetensors"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.seconds <= 0 or args.steps <= 0:
        raise ValueError("--seconds and --steps must be positive")
    if args.control_strength < 0:
        raise ValueError("--control-strength must be non-negative")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ensure_local_imports()

    for key in ("poka_config", "poka_checkpoint", "poka_graph", "poka_ccpm",
                "stable_config", "stable_checkpoint", "edsa"):
        setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if not POKA_ROOT.is_dir():
        raise SystemExit(f"Missing Poka runtime: {POKA_ROOT}. See README.md for dependencies.")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("[1/4] Poka theme and emotions")
    poka = load_poka_conditions(args, POKA_ROOT)
    prompt = build_music_prompt(poka["theme"], poka["emotions"], args.prompt_mapping)
    print(f"theme: {poka['theme']}")
    print(f"emotions: {', '.join(poka['emotions'])}")
    print(f"prompt: {prompt}")

    print("[2/4] BERT-CCPoem five-segment semantics")
    segments, poem_embedding = encode_poem(args.text, args.bert_model)
    print("segments:", " | ".join(segments))

    print("[3/4] calibrated global Q-Former attributes")
    attributes = predict_attributes(args, poka, poem_embedding)
    print(
        "attributes: "
        f"brightness={attributes['global_brightness']:.6f}, "
        f"activity={attributes['global_perceptual_activity']:.6f}"
    )

    stem = f"versevibe_seed{args.seed}"
    metadata_path = output_dir / f"{stem}_metadata.json"
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": "VerseVibe final pipeline with calibrated global Q-Former and EDSA V1",
        "user_input": {
            "title": args.title,
            "text": args.text,
            "V": args.V,
            "A": args.A,
            "V_normalized": (args.V - 1.0) / 8.0,
            "A_normalized": (args.A - 1.0) / 8.0,
        },
        "poka": poka,
        "music_prompt": prompt,
        "poem_segments": segments,
        "qformer_attributes": attributes,
        "generation": None,
        "paths": {
            "bert_model": str(Path(args.bert_model).absolute()),
            "qformer_checkpoint": str(Path(args.qformer).absolute()),
            "edsa_v1_checkpoint": str(Path(args.edsa).absolute()),
            "stable_audio_checkpoint": str(Path(args.stable_checkpoint).absolute()),
            "prompt_mapping": str(Path(args.prompt_mapping).absolute()),
            "poka_checkpoint": str(Path(args.poka_checkpoint).absolute()),
            "poka_graph": str(Path(args.poka_graph).absolute()),
            "poka_ccpm": str(Path(args.poka_ccpm).absolute()),
        },
        "test_set_used": False,
    }

    if args.attributes_only:
        print("[4/4] attributes-only mode; audio generation skipped")
    else:
        print("[4/4] Stable Audio Open 1.0 + EDSA V1 generation")
        audio_path = output_dir / f"{stem}.wav"
        previous_cwd = Path.cwd()
        try:
            os.chdir(STABLE_AUDIO_ROOT)
            generation = generate_audio(args, prompt, attributes, audio_path)
        finally:
            os.chdir(previous_cwd)
        generation.update({
            "audio_path": str(audio_path.absolute()),
            "seed": args.seed,
            "seconds": args.seconds,
            "steps": args.steps,
            "cfg_scale": args.cfg_scale,
            "sampler": args.sampler,
            "control_strength": args.control_strength,
        })
        metadata["generation"] = generation
        print(f"audio: {audio_path.absolute()}")

    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"metadata: {metadata_path.absolute()}")


if __name__ == "__main__":
    main()
