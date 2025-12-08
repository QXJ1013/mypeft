# PEFT LoRA Skeleton (Multi-modal Ready)

This folder is a starting point to fine-tune a multi-modal model with LoRA.

## Files
- `train_lora.py`: Minimal training scaffold using `transformers` + `peft`.
- `config.example.json`: Editable hyperparameters and data paths.

## Basic steps
1. Create/adjust `config.json` from `config.example.json` (model checkpoint, data paths, LoRA ranks).
2. Prepare your multi-modal dataset (e.g., image-text pairs) to fit the collator in `train_lora.py`.
3. Run:
   ```bash
   cd peft_lora
   accelerate launch train_lora.py --config config.json
   ```

## Notes
- This is a skeleton; you need to plug in your model class (e.g., LlavaForConditionalGeneration) and dataset loader.
- Uses PEFT LoRA to reduce GPU memory; adjust `r`, `alpha`, `target_modules` to your model.
