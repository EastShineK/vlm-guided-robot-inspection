"""Confirm the category of matched 3D surfaces from their robot image crops."""

import argparse
from pathlib import Path

from PIL import Image

from server.feature_extraction.rgbd import read_json, write_json
from server.task_planning.query_parser import QwenParser
from server.task_planning.task_schema import parse_json


def classify(model, crops, categories):
    system = ("Classify the same physical foreground object across these RGB views of an industrial warehouse. "
              "The bright foreground is the changed object; the surrounding pixels are muted. "
              "Choose one label from the provided classes, or unknown if ambiguous. A cylindrical storage drum "
              "or cask is a barrel. A hand truck has a wheeled frame and handles for moving loads. A plastic "
              "storage bin is typically an open or rectangular tote. Return exactly one JSON object with "
              "a label string and a short evidence string.")
    content = [{"type": "text", "text": "Classes: " + ", ".join([*categories, "unknown"])},
               *[{"type": "image"} for _ in crops]]
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
    prompt = model.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = model.processor(text=[prompt], images=crops, return_tensors="pt").to(model.device)
    with model.torch.inference_mode():
        result = model.model.generate(**inputs, generation_config=model.generation, use_model_defaults=False,
                                      do_sample=False, max_new_tokens=100)
    raw = model.processor.decode(result[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
    try:
        parsed = parse_json(raw)
        name = parsed["label"].strip().lower()
        reason = parsed["evidence"]
        if name in categories and isinstance(reason, str) and reason.strip():
            return {"label": name, "evidence": reason, "raw": raw}
    except (ValueError, KeyError, AttributeError, TypeError):
        pass
    return {"label": None, "raw": raw}


def process(evidence, config, categories):
    paths = sorted(evidence.glob("*/evidence.json"))
    model = None
    for path in paths:
        result = read_json(path)
        accepted = []
        for operation in result["operations"]:
            if operation["kind"] != "add":
                accepted.append(operation)
                continue
            if model is None:
                model = QwenParser(read_json(config))
            crops = []
            for filename in operation["crops"]:
                with Image.open(path.parent / filename) as source:
                    image = source.convert("RGB")
                image.thumbnail((480, 480), Image.Resampling.LANCZOS)
                crops.append(image)
            confirmed = classify(model, crops, categories)
            operation["detector_label"] = operation["label"]
            operation["label_confirmation"] = confirmed
            if confirmed["label"]:
                operation["label"] = confirmed["label"]
                accepted.append(operation)
            else:
                result["tentative"].append({**operation, "reason": "semantic_ambiguity"})
        result["operations"] = accepted
        write_json(path, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "parser-config", "detector-config"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    process(args.evidence, args.parser_config, read_json(args.detector_config)["prompts"])
