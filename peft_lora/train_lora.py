#!/usr/bin/env python3
"""
LoRA fine-tuning skeleton for multi-modal models.
Fill in the dataset loader and model import to match your base model (e.g., LLaVA).
"""
from pathlib import Path
import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoProcessor,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def load_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


class DummyMultiModalDataset(Dataset):
    """Replace with your own dataset loader."""

    def __init__(self, json_path: Path, image_root: Path, tokenizer, processor, max_len: int):
        self.samples: List[Dict[str, Any]] = [json.loads(l) for l in json_path.read_text().splitlines()]
        self.image_root = image_root
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = item["text"]
        image_path = self.image_root / item["image"]
        image = self.processor.images_processor(image_path.as_posix()) if hasattr(self.processor, "images_processor") else None
        inputs = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        inputs["pixel_values"] = image if image is not None else None
        inputs["labels"] = inputs["input_ids"].clone()
        return inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True, help="config json path")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_name = cfg["model_name_or_path"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    processor = AutoProcessor.from_pretrained(model_name) if hasattr(AutoProcessor, "from_pretrained") else None
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    model = get_peft_model(model, lora_cfg)

    train_ds = DummyMultiModalDataset(Path(cfg["train_json"]), Path(cfg["image_root"]), tokenizer, processor, cfg.get("max_seq_length", 1024))
    eval_ds = DummyMultiModalDataset(Path(cfg["val_json"]), Path(cfg["image_root"]), tokenizer, processor, cfg.get("max_seq_length", 1024))

    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 1),
        num_train_epochs=cfg.get("num_train_epochs", 3),
        learning_rate=cfg.get("learning_rate", 2e-4),
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_ratio=cfg.get("warmup_ratio", 0.05),
        logging_steps=cfg.get("logging_steps", 10),
        evaluation_strategy="steps",
        eval_steps=cfg.get("eval_steps", 200),
        save_steps=cfg.get("save_steps", 500),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(cfg["output_dir"])


if __name__ == "__main__":
    main()
