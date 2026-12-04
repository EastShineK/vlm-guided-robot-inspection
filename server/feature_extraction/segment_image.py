"""Text-conditioned boxes and native-resolution SAM 2.1 masks."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


ALIASES = {
    "forklift": ("fork lift", "fork truck"),
    "barrel": ("drum",),
    "cardboard box": ("box", "carton"),
    "plastic storage bin": ("storage bin", "plastic bin", "bin"),
    "fire extinguisher": ("extinguisher",),
    "hand truck": ("dolly",),
    "storage rack": ("rack", "shelf", "shelving"),
    "wooden pallet": ("pallet",),
}


def canonical_label(text, prompts):
    text = " ".join(re.findall(r"[a-z]+", text.lower()))
    if text in prompts:
        return text
    matches = [
        label for label in prompts
        if any(re.search(rf"\b{re.escape(alias)}s?\b", text)
               for alias in (label, *ALIASES.get(label, ())))
    ]
    return matches[0] if len(matches) == 1 else None


class Segmenter:
    def __init__(self, config, device="cuda"):
        import torch
        from torchvision.ops import nms
        from transformers import (
            GroundingDinoConfig, GroundingDinoForObjectDetection,
            GroundingDinoProcessor, Sam2Model, Sam2Processor,
        )

        self.config = config
        self.torch = torch
        self.nms = nms
        self.device = torch.device(device)
        dino = config["models"]["dino"]
        sam = config["models"]["sam"]
        dino_options = dict(revision=dino["revision"], local_files_only=True)
        sam_options = dict(revision=sam["revision"], local_files_only=True)
        dino_config = GroundingDinoConfig.from_pretrained(dino["id"], **dino_options)
        dino_config.disable_custom_kernels = True
        self.dino_processor = GroundingDinoProcessor.from_pretrained(dino["id"], **dino_options)
        self.dino = GroundingDinoForObjectDetection.from_pretrained(
            dino["id"], config=dino_config, use_safetensors=True, **dino_options,
        ).to(self.device).eval()
        self.sam_processor = Sam2Processor.from_pretrained(sam["id"], **sam_options)
        self.sam = Sam2Model.from_pretrained(
            sam["id"], use_safetensors=True, **sam_options,
        ).to(self.device).eval()

    def __call__(self, image):
        config = self.config
        torch = self.torch
        prompt = ". ".join(config["prompts"]) + "."
        inputs = self.dino_processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            result = self.dino_processor.post_process_grounded_object_detection(
                self.dino(**inputs), inputs.input_ids,
                threshold=config["box_threshold"], text_threshold=config["text_threshold"],
                target_sizes=[(image.height, image.width)],
            )[0]
        boxes = result["boxes"].float().cpu()
        boxes[:, 0::2].clamp_(0, image.width)
        boxes[:, 1::2].clamp_(0, image.height)
        scores = result["scores"].float().cpu()
        phrases = result["text_labels"]
        labels = [canonical_label(phrase, config["prompts"]) for phrase in phrases]
        keep = []
        for label in config["prompts"]:
            indices = [
                i for i, value in enumerate(labels)
                if value == label and (boxes[i, 2:] - boxes[i, :2]).min() >= 4
            ]
            if indices:
                keep.extend(indices[i] for i in self.nms(boxes[indices], scores[indices], 0.55).tolist())
        keep.sort(key=lambda i: (-float(scores[i]), i))
        keep = keep[:config["max_detections"]]
        if not keep:
            return []

        inputs = self.sam_processor(
            images=image, input_boxes=[boxes[keep].tolist()], return_tensors="pt",
        )
        original_sizes = inputs["original_sizes"].clone()
        with torch.inference_mode():
            output = self.sam(**inputs.to(self.device), multimask_output=True)
            quality, best = output.iou_scores[0].max(dim=-1)
            position = torch.arange(len(keep), device=self.device)
            selected = output.pred_masks[0, position, best][None, :, None].float().cpu()
        masks = self.sam_processor.post_process_masks(selected, original_sizes, binarize=True)[0]
        return [
            ({
                "label": labels[i], "text_label": phrases[i], "box_xyxy": boxes[i].tolist(),
                "box_score": float(scores[i]), "mask_score": float(quality[k]),
            }, masks[k, 0].numpy().astype(np.bool_, copy=False))
            for k, i in enumerate(keep)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/semantic_memory/open_vocab_small_v1.json"))
    parser.add_argument("--prompt", help="Period-separated labels")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.prompt:
        config["prompts"] = [term.strip().lower() for term in args.prompt.split(".") if term.strip()]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, (record, mask) in enumerate(Segmenter(config, args.device)(Image.open(args.image).convert("RGB"))):
        record["mask_path"] = f"{index:03}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / record["mask_path"])
        records.append(record)
    (args.output / "detections.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
