# Import relevant packages
import argparse
import json
import os
import pickle
import random
from collections.abc import Mapping

import torch
from peft import PeftModel
from task import INSTRUCTIONS, LABELS, parse_label
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


class Generation:
    def __init__(
        self,
        model_name: str,
        device: str,
        max_new_tokens: int = 300,
        use_bf16: bool = True,
        adapter_path: str = None,
    ):

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.adapter_path = adapter_path
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16 and self.device == "cuda", adapter_path=adapter_path
        )
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str):
        kwargs = {}
        if use_bf16 and torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.bfloat16

        if model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif model_name == "llama-1b-instruct":  # second family, closest in size to Qwen-0.5B
            mid = "meta-llama/Llama-3.2-1B-Instruct"
        elif model_name == "qwen-0.5b-instruct":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        elif model_name == "qwen-0.5b-instruct-ft-lora":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        else:
            raise ValueError(f"Model {model_name} not found")

        if "ft-lora" in model_name:
            adapter_path = self.adapter_path
            base_model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)
            model = PeftModel.from_pretrained(base_model, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:
            tokenizer = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, **kwargs)

        # Left-padding is required for correct batched generation with decoder-only LMs
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: str, instruction: str) -> list:
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": f"Input: {question}\nAnswer:"},
        ]
        # Llama 3.2's template writes today's date into the system message, so the prompt would
        # change from day to day; a fixed date (the template's own fallback) keeps runs
        # reproducible. Qwen's template has no date and ignores it.
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, date_string="26 Jul 2024"
        )
        if isinstance(t, torch.Tensor):
            t = t.tolist()
        if isinstance(t, Mapping):  # transformers 5 returns a BatchEncoding, not a dict
            t = t["input_ids"]
        # apply_chat_template may return a nested batch of size 1
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        return t

    def _inputs(self, question: str, instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

    def _batch_inputs(self, questions: list, instruction: str):
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str, instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch([question], instruction)
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                **self._gen_kw(),
            )
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(
        self,
        question: str,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        torch.manual_seed(seed)
        set_seed(seed)

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(outputs, input_ids.shape[-1])
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped

    def score_labels(self, question: str, instruction: str) -> list:
        """Framing C: score each of the 18 names as the answer, without generating.

        Score = mean log-probability of the name's tokens plus the end-of-turn token, given the
        same prompt as generation. The end token makes "glm-5.3" pay for stopping where
        "glm-5.3-flash" would continue; the mean keeps long names from being penalised.
        """
        prompt = self._prompt_ids(question, instruction)
        end = [self.tokenizer.eos_token_id]
        answers = [
            self.tokenizer(name, add_special_tokens=False)["input_ids"] + end for name in LABELS
        ]

        # One row per label: prompt + answer, right-padded so the real tokens keep their positions
        rows = [prompt + answer for answer in answers]
        width = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), width), self.tokenizer.pad_token_id)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, : len(row)] = torch.tensor(row)
            attention_mask[i, : len(row)] = 1

        # The logits at position t predict token t+1, so the answer (which starts at position
        # len(prompt)) is predicted by positions len(prompt)-1 onwards. Only keep those logits:
        # the full logits for 18 rows x prompt x vocabulary would not fit in memory for few-shot.
        keep = width - len(prompt) + 1
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
                logits_to_keep=keep,
            ).logits
        logprobs = torch.log_softmax(
            logits.float(), dim=-1
        )  # kept position j = prompt position len(prompt)-1+j

        scores = []
        for i, answer in enumerate(answers):
            token_logprobs = logprobs[i, torch.arange(len(answer)), torch.tensor(answer)]
            scores.append(token_logprobs.mean().item())
        return scores


if __name__ == "__main__":
    # Parse arguments
    args = argparse.ArgumentParser()
    args.add_argument("--fold", type=int, default=None)
    args.add_argument(
        "--instruction_type", type=str, default="0-shot", choices=["0-shot", "few-shot"]
    )
    args.add_argument("--device", type=str, default="cuda")
    args.add_argument(
        "--model_name",
        type=str,
        default="qwen-0.5b-instruct",
        choices=[
            "qwen-0.5b-instruct",
            "llama-1b-instruct",
            "llama-3b-instruct",
            "qwen-0.5b-instruct-ft-lora",
        ],
    )
    args.add_argument(
        "--input_path", type=str, default="/home/eilia/nlp1/part3/data/cross_validation_sets.pkl"
    )
    args.add_argument("--output_path", type=str, default="/home/eilia/nlp1/part3/predictions")
    args.add_argument("--seed", type=int, default=0)  # few-shot: which examples are drawn
    args.add_argument(
        "--order_seed", type=int, default=None
    )  # few-shot: their order (default: --seed)
    args.add_argument("--adapter_path", type=str, default=None)
    args.add_argument("--num_examples_per_class", type=int, default=1)
    args.add_argument("--batch_size", type=int, default=16)
    args.add_argument("--max_new_tokens", type=int, default=32)  # longest label is 8 tokens
    # generate: the model writes the name (framing A); score: rank the 18 names by likelihood (framing C)
    args.add_argument("--framing", type=str, default="generate", choices=["generate", "score"])
    # minimal, expert or cues (see task.py); goes into the output file name
    args.add_argument(
        "--instruction_variant", type=str, default="minimal", choices=list(INSTRUCTIONS)
    )
    # Self-consistency (framing A only): draw num_samples answers per text and take the majority
    # vote instead of the greedy answer; 0 = off (greedy + retries)
    args.add_argument("--num_samples", type=int, default=0)
    args.add_argument("--temperature", type=float, default=0.7)  # only used with --num_samples
    args = args.parse_args()
    if args.num_samples and args.framing == "score":
        raise ValueError("--num_samples only works with --framing generate")

    random.seed(args.seed)
    order_seed = args.seed if args.order_seed is None else args.order_seed

    # Load cross validation sets
    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)

    original_model_name = args.model_name.split("-ft")[0]

    instruction = INSTRUCTIONS[args.instruction_variant]
    if args.instruction_type == "few-shot":
        # We use num_examples_per_class sampled instances of each class from the training set as few-shot examples
        examples_folds = {}
        demos_folds = {}  # per fold: the examples' passage ids and labels, in prompt order
        for fold, data in sets[0].items():
            examples_text = "\n\nHere are some examples of inputs and outputs:\n"
            examples = data["training"]
            ids = data.get("training_ids", list(range(len(examples))))

            # Separate random streams, so the same --seed with another --order_seed keeps the
            # examples and only changes their order
            choice_rng = random.Random(args.seed)
            order_rng = random.Random(order_seed)

            # Sample num_examples_per_class examples from each class
            gold_labels = [x[1] for x in examples]
            unique_labels = sorted(set(gold_labels))
            demos = []
            for l in unique_labels:
                index_for_class = [i for i, x in enumerate(gold_labels) if x == l]
                demos += choice_rng.sample(index_for_class, args.num_examples_per_class)
            order_rng.shuffle(demos)  # otherwise classes always come in label order

            # Match instruction / user turn: Answer: + model name
            for i in demos:
                examples_text += f"\nInput: {examples[i][0]}\nAnswer: {LABELS[examples[i][1]]}\n"

            examples_folds[fold] = instruction + examples_text
            demos_folds[fold] = [{"id": ids[i], "label": examples[i][1]} for i in demos]
            print(examples_folds)
    elif args.instruction_type != "0-shot":
        raise ValueError(f"Instruction type {args.instruction_type} not found")

    os.makedirs(args.output_path, exist_ok=True)

    def generate_predictions(
        gen, data, save_data_dict, fold: int, instruction: str, seed: int, batch_size: int
    ):
        save_data_dict[fold] = {}
        data = list(data)
        n = len(data)

        if args.framing == "score":
            # Framing C: score the 18 names per text, never invalid (pass 2 finds nothing to retry)
            for idx, (sentence, label) in enumerate(tqdm(data, desc=f"fold {fold} scoring")):
                scores = gen.score_labels(sentence, instruction)
                best = max(range(len(LABELS)), key=lambda j: scores[j])
                save_data_dict[fold][idx] = {
                    "sentence": sentence,
                    "generated_string": LABELS[best],
                    "predicted_label": best,
                    "label": label,
                    "label_scores": scores,
                }
        elif args.num_samples > 0:
            # Self-consistency: num_samples sampled answers per text, majority vote over the
            # readable ones (-1 only if none is readable; ties go to the lowest label id)
            for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} voting"):
                batch = data[start : start + batch_size]
                sentences = [s for s, _ in batch]
                _, groups = gen.generate_samples_batch(
                    sentences,
                    instruction,
                    num_return_sequences=args.num_samples,
                    seed=seed + start,  # a new seed per batch, so batches don't share noise
                    temperature=args.temperature,
                )
                if args.num_samples == 1:  # generate_samples_batch doesn't group a single sample
                    groups = [[s] for s in groups]

                for offset, ((sentence, label), samples) in enumerate(zip(batch, groups)):
                    sample_labels = [parse_label(s) for s in samples]
                    counts = [sample_labels.count(j) for j in range(len(LABELS))]
                    best = max(range(len(LABELS)), key=lambda j: counts[j])
                    save_data_dict[fold][start + offset] = {
                        "sentence": sentence,
                        "generated_string": LABELS[best] if counts[best] else "",
                        "predicted_label": best if counts[best] else -1,
                        "label": label,
                        "samples": samples,
                        "sample_labels": sample_labels,
                        "vote_counts": counts,
                    }
        else:
            # Pass 1: batched greedy decoding
            for start in tqdm(range(0, n, batch_size), desc=f"fold {fold} greedy"):
                batch = data[start : start + batch_size]
                sentences = [s for s, _ in batch]
                labels = [l for _, l in batch]

                _, generated_strings = gen.generate_greedy_batch(sentences, instruction)

                for offset, (sentence, label, generated_string) in enumerate(
                    zip(sentences, labels, generated_strings)
                ):
                    idx = start + offset
                    save_data_dict[fold][idx] = {
                        "sentence": sentence,
                        "generated_string": generated_string,
                        "predicted_label": parse_label(generated_string),
                        "label": label,
                        # the greedy answer, kept even if pass 2 retries: the strict score uses it
                        "greedy_string": generated_string,
                        "greedy_label": parse_label(generated_string),
                        "retried": False,
                    }

        # Pass 2: batched sampling retries for invalid predictions (not for votes: they already
        # are samples, and an all-unreadable vote should stay -1)
        for try_count in range(0 if args.num_samples > 0 else 3):
            failed_idxs = [i for i in range(n) if save_data_dict[fold][i]["predicted_label"] == -1]
            if not failed_idxs:
                break

            for start in tqdm(
                range(0, len(failed_idxs), batch_size),
                desc=f"fold {fold} retry {try_count + 1}",
            ):
                batch_idxs = failed_idxs[start : start + batch_size]
                sentences = [save_data_dict[fold][i]["sentence"] for i in batch_idxs]

                _, generated_strings = gen.generate_samples_batch(
                    sentences,
                    instruction,
                    num_return_sequences=1,
                    seed=(seed + try_count),
                )

                for i, generated_string in zip(batch_idxs, generated_strings):
                    save_data_dict[fold][i]["generated_string"] = generated_string
                    save_data_dict[fold][i]["predicted_label"] = parse_label(generated_string)
                    save_data_dict[fold][i]["retried"] = True

        # Save the predictions for fold. Every setting goes into the name, so runs never overwrite
        # each other: 0-shot-minimal, few-shot-cues-k2-s1-o1, ... plus "-score" for framing C and
        # "-vote10-t0.7" for self-consistency
        run_type = f"{args.instruction_type}-{args.instruction_variant}"
        if args.instruction_type == "few-shot":
            run_type += f"-k{args.num_examples_per_class}-s{args.seed}-o{order_seed}"
        run_type += "-score" if args.framing == "score" else ""
        if args.num_samples > 0:
            run_type += f"-vote{args.num_samples}-t{args.temperature:g}"
        with open(
            os.path.join(args.output_path, f"{args.model_name}_{run_type}_{fold}.json"),
            "w",
        ) as f:
            # JSON keys must be strings
            json.dump({str(k): v for k, v in save_data_dict[fold].items()}, f, indent=4)

        # Few-shot: which examples were in the prompt, in order (for the recency analysis)
        if args.instruction_type == "few-shot":
            with open(
                os.path.join(args.output_path, f"{args.model_name}_{run_type}_{fold}_demos.json"),
                "w",
            ) as f:
                json.dump(demos_folds[fold], f, indent=4)

    predictions = {}

    def resolve_adapter_path(fold):
        # Base models ignore adapters; only FT LoRA needs a fold-specific path.
        if "ft-lora" not in args.model_name:
            return None
        if args.adapter_path is None:
            raise ValueError("--adapter_path is required when using a fine-tuned LoRA model")
        return f"{args.adapter_path}/{original_model_name}-fold-{fold}/lora-adapter"

    def free_generation(gen):
        # Drop model/tokenizer refs so the next fold can load without OOM.
        if gen is None:
            return
        del gen.model
        del gen.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "paraphrases" in args.input_path:
        # For the purposes of the paraphrasing analysis experiment
        fold = args.input_path.split("/")[-2]

        # Initialize generation (use fold from input path, same as predictions key)
        gen = Generation(
            args.model_name,
            device=args.device,
            adapter_path=resolve_adapter_path(fold),
            max_new_tokens=args.max_new_tokens,
        )

        if args.instruction_type == "few-shot":
            instruction = examples_folds[fold]
        else:
            instruction = instruction
        generate_predictions(
            gen, sets, predictions, fold, instruction, seed=args.seed, batch_size=args.batch_size
        )
    else:
        if args.fold is None:
            # pickle layout: [ {fold: {"training": ..., "validation": ...}, ...} ]
            gen = None
            for fold, data in tqdm(sets[0].items()):
                # FT LoRA: one adapter per fold. Base model: load once and reuse.
                if gen is None or "ft-lora" in args.model_name:
                    free_generation(gen)
                    gen = Generation(
                        args.model_name,
                        device=args.device,
                        adapter_path=resolve_adapter_path(fold),
                        max_new_tokens=args.max_new_tokens,
                    )

                if args.instruction_type == "few-shot":
                    fold_instruction = examples_folds[fold]
                else:
                    fold_instruction = instruction
                generate_predictions(
                    gen,
                    data["validation"],
                    predictions,
                    fold,
                    fold_instruction,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
            free_generation(gen)
        else:
            if args.instruction_type == "few-shot":
                instruction = examples_folds[args.fold]
            else:
                instruction = instruction

            # Initialize generation
            gen = Generation(
                args.model_name,
                device=args.device,
                adapter_path=resolve_adapter_path(args.fold),
                max_new_tokens=args.max_new_tokens,
            )

            generate_predictions(
                gen,
                sets[0][args.fold]["validation"],
                predictions,
                args.fold,
                instruction,
                seed=args.seed,
                batch_size=args.batch_size,
            )
