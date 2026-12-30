"""Convert the selected theme and emotion labels into a music prompt."""

import json


def build_music_prompt(theme, emotions, mapping_path):
    from add.kg_v2.build_music_prompt_final import build_prompt

    with open(mapping_path, encoding="utf-8") as handle:
        mapping = json.load(handle)
    return build_prompt([theme], emotions, mapping)
