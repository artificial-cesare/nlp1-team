"""Parameter-efficient fine-tuning (LoRA or IA3) for the Name-that-LLM task.

Trains one adapter per fold of a pickle from shared_setup.py, on the step-1 prompt (task.chat with
the chosen instruction) and with the loss on the answer tokens only. Examples are padded per batch
and never truncated. Per fold it writes {output_dir}/{model}-fold-{fold}/:
  adapter/                   what generate.py loads (--model_name {model}-ft-<tag> --adapter_path ...)
  trainer_log_history.json   training loss per logging step, validation loss per epoch
  meta_data.json             settings and resource use (parameters, time, peak GPU memory, adapter size)

From the repo root:
  python part3/utils/fine_tuning.py --method lora --fold 0 --output_dir part3/adapters/lora-r8
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import torch
from generate import MODEL_IDS
from peft import IA3Config, LoraConfig, get_peft_model
from task import CHAT_DATE, INSTRUCTIONS, LABELS, chat
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

def _ids(encoded) -> list[int]:
    """Token ids from apply_chat_template (transformers 5 returns a BatchEncoding)."""
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def encode(tokenizer, text: str, label: int, instruction: str) -> dict:
    """Prompt + answer token ids; labels are -100 on the prompt, so only the answer is learned."""
    messages = chat(text, instruction)
    kw = {"tokenize": True, "date_string": CHAT_DATE}
    prompt = _ids(tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kw))
    answer = {"role": "assistant", "content": LABELS[label]}
    full = _ids(tokenizer.apply_chat_template(messages + [answer], **kw))
    assert full[: len(prompt)] == prompt, "the answer must continue the generation prompt"
    return {"input_ids": full, "labels": [-100] * len(prompt) + full[len(prompt) :]}


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad a batch to its longest example; padding is masked and has label -100."""
    n = max(len(x["input_ids"]) for x in batch)

    def pad(seq, value):
        return seq + [value] * (n - len(seq))

    return {
        "input_ids": torch.tensor([pad(x["input_ids"], pad_id) for x in batch]),
        "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in batch]),
        "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
    }


def peft_config(args):
    if args.method == "lora":
        modules = args.target_modules
        return LoraConfig(
            task_type="CAUSAL_LM",
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=modules[0] if modules == ["all-linear"] else modules,
        )
    return IA3Config(task_type="CAUSAL_LM")  # peft's defaults for Qwen2: q, v and down_proj


def train_fold(args, fold, data: dict, out_dir: Path) -> dict:
    """Train one adapter on data["training"], log validation loss per epoch, save it; return meta."""
    model_id = MODEL_IDS[args.model_name]
    cuda = torch.cuda.is_available()
    bf16 = args.bf16 and cuda
    set_seed(args.seed)  # adapter initialisation; TrainingArguments.seed covers the batch order

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if bf16 else None)
    model = get_peft_model(model, peft_config(args))  # adapter weights kept in fp32
    trainable, total = model.get_nb_trainable_parameters()

    instruction = INSTRUCTIONS[args.instruction_variant]
    train = [encode(tokenizer, t, y, instruction) for t, y in data["training"]]
    val = [encode(tokenizer, t, y, instruction) for t, y in data["validation"]]

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=10,
        bf16=bf16,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    seconds = time.time() - start

    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "adapter")
    (out_dir / "trainer_log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    meta = {
        "model_name": args.model_name,
        "fold": fold,
        "args": vars(args),
        "peft_config": model.peft_config["default"].to_dict(),
        "n_train": len(train),
        "n_val": len(val),
        "train_tokens_per_epoch": sum(len(x["input_ids"]) for x in train),
        "trainable_params": trainable,
        "total_params": total,
        "train_seconds": seconds,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
        "adapter_mb": sum(f.stat().st_size for f in (out_dir / "adapter").glob("adapter_model.*"))
        / 1e6,
        "device": torch.cuda.get_device_name(0) if cuda else str(trainer.args.device),
    }
    (out_dir / "meta_data.json").write_text(
        json.dumps(meta, indent=2, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input_path", default="part3/data/cross_validation_sets.pkl")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--fold", type=int, default=None, help="default: every fold in the pickle")
    p.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODEL_IDS))
    p.add_argument("--instruction_variant", default="minimal", choices=list(INSTRUCTIONS))
    p.add_argument("--method", default="lora", choices=["lora", "ia3"])
    p.add_argument("--r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"],
        help="LoRA layers, or all-linear",
    )
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=float, default=0.0, help="steps, or a fraction (< 1) of all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    with open(args.input_path, "rb") as f:
        folds = pickle.load(f)[0]  # layout: [{fold: {"training": [(text, label)], ...}}]
    for fold in [args.fold] if args.fold is not None else list(folds):
        out_dir = Path(args.output_dir) / f"{args.model_name}-fold-{fold}"
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = train_fold(args, fold, folds[fold], out_dir)
        print(
            f"fold {fold}: {meta['trainable_params']:,} trainable of {meta['total_params']:,}, "
            f"{meta['train_seconds']:.0f} s, peak {meta['peak_gpu_mem_gb']} GB, "
            f"adapter {meta['adapter_mb']:.1f} MB"
        )
