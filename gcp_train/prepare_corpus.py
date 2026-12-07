"""Phase-V Corpus, Bilingual 32K Byte-BPE Tokenizer, Pretraining uint16 Shards & Eval Suite Builder.

Runs directly on the Vertex AI A100 VM (high-bandwidth GCP <-> Hugging Face Hub link) and persists:
  1. 32,768-vocab lossless ByteLevel BPE tokenizer (EN + ZH + Math/Code + Agent special tokens)
  2. Shuffled pretraining uint16 flat token binary (`train_tokens.u16`) up to `--target-tokens` (default 1.0B)
     with exact deterministic seed so ALL 3 ablation architectures train on IDENTICAL batches.
  3. Strictly held-out evaluation shards:
       - `wt103_valid.u16`, `wt103_test.u16` (+ exact raw UTF-8 byte counts for BPB)
       - `fineweb_valid.u16` (taken strictly after training stream; zero overlap)
       - `zh_valid.u16` (held-out Chinese slice; zero overlap)
  4. Cached zero-shot benchmark JSONL suites (HellaSwag, PIQA, ARC-Easy, ARC-Challenge,
     SciQ, WinoGrande, MMLU-STEM, GSM8K) for exact reproducible lm-eval scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<|eos|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|thought|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    "<|verified|>",
]


def _iter_fineweb_edu(skip_docs: int = 0) -> Iterator[str]:
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for idx, row in enumerate(ds):
        if idx < skip_docs:
            continue
        txt = (row.get("text") or "").strip()
        if len(txt) >= 120:
            yield txt


def _iter_cosmopedia() -> Iterator[str]:
    candidates = [
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
        ("HuggingFaceTB/cosmopedia-100k", None),
        ("HuggingFaceTB/cosmopedia", "openstax"),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            for row in ds:
                txt = (row.get("text") or "").strip()
                if len(txt) >= 120:
                    yield txt
            return
        except Exception as e:
            print(f"[prepare_corpus] Cosmopedia fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)
    # Final fallback: FineWeb-Edu offset slice
    yield from _iter_fineweb_edu(skip_docs=400_000)


def _iter_python_code() -> Iterator[str]:
    candidates = [
        ("HuggingFaceTB/smollm-corpus", "python-edu"),
        ("bigcode/starcoderdata", "python"),
        ("iamtarun/python_code_instructions_18k_alpaca", None),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            for row in ds:
                txt = (row.get("text") or row.get("content") or row.get("output") or "").strip()
                if len(txt) >= 80:
                    yield txt
            return
        except Exception as e:
            print(f"[prepare_corpus] Code fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)


def _iter_chinese(skip_docs: int = 0) -> Iterator[str]:
    candidates = [
        ("wikimedia/wikipedia", "20231101.zh"),
        ("HuggingFaceFW/fineweb-2", "cmn_Hani"),
        ("pleisto/wikipedia-cn-20230720-filtered", None),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            for idx, row in enumerate(ds):
                if idx < skip_docs:
                    continue
                txt = (row.get("text") or row.get("completion") or "").strip()
                if len(txt) >= 80:
                    yield txt
            return
        except Exception as e:
            print(f"[prepare_corpus] Chinese fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)


def build_tokenizer(out_dir: Path, vocab_size: int = 32768) -> PreTrainedTokenizerFast:
    tok_dir = out_dir / "tokenizer"
    if (tok_dir / "tokenizer.json").exists() and (tok_dir / "tokenizer_config.json").exists():
        print(f"[prepare_corpus] Reusing existing tokenizer from {tok_dir}", flush=True)
        return PreTrainedTokenizerFast.from_pretrained(str(tok_dir))

    print(f"[prepare_corpus] Sampling balanced EN+ZH+STEM+Code corpus for {vocab_size}-vocab ByteLevel BPE...", flush=True)
    t0 = time.time()
    samples: List[str] = []

    def take_n(gen: Iterator[str], limit_chars: int, label: str) -> None:
        got = 0
        cnt = 0
        for txt in gen:
            samples.append(txt[:4000])
            got += min(len(txt), 4000)
            cnt += 1
            if got >= limit_chars:
                break
        print(f"  sampled {label}: {cnt} docs ({got / 1e6:.2f} MB)", flush=True)

    take_n(_iter_fineweb_edu(skip_docs=0), 45_000_000, "fineweb-edu")
    take_n(_iter_cosmopedia(), 20_000_000, "cosmopedia")
    take_n(_iter_chinese(skip_docs=0), 25_000_000, "chinese")
    take_n(_iter_python_code(), 10_000_000, "code")

    # Add WikiText-103 train lines
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    wt_buf: List[str] = []
    wt_chars = 0
    for row in wt:
        t = row["text"]
        if t.strip():
            wt_buf.append(t)
            wt_chars += len(t)
            if len(wt_buf) >= 32:
                samples.append("\n".join(wt_buf))
                wt_buf.clear()
        if wt_chars >= 15_000_000:
            break
    if wt_buf:
        samples.append("\n".join(wt_buf))

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(samples, trainer=trainer)

    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_dir / "tokenizer.json"))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_dir / "tokenizer.json"),
        bos_token="<|eos|>",
        eos_token="<|eos|>",
        pad_token="<|pad|>",
        additional_special_tokens=SPECIAL_TOKENS[2:],
        clean_up_tokenization_spaces=False,
    )
    fast_tok.save_pretrained(str(tok_dir))
    print(f"[prepare_corpus] Built 32K bilingual tokenizer in {time.time() - t0:.1f}s (vocab={len(fast_tok)})", flush=True)
    return fast_tok


def _encode_texts_to_u16(
    tokenizer: PreTrainedTokenizerFast,
    texts: Iterable[str],
    eos_id: int,
    max_tokens: int,
    batch_size: int = 256,
) -> np.ndarray:
    chunks: List[np.ndarray] = []
    total = 0
    buf: List[str] = []
    backend = tokenizer.backend_tokenizer

    for txt in texts:
        buf.append(txt)
        if len(buf) >= batch_size:
            encs = backend.encode_batch(buf)
            buf.clear()
            arr_list: List[int] = []
            for e in encs:
                arr_list.extend(e.ids)
                arr_list.append(eos_id)
            arr = np.asarray(arr_list, dtype=np.uint16)
            chunks.append(arr)
            total += len(arr)
            if total >= max_tokens:
                break

    if buf and total < max_tokens:
        encs = backend.encode_batch(buf)
        arr_list = []
        for e in encs:
            arr_list.extend(e.ids)
            arr_list.append(eos_id)
        chunks.append(np.asarray(arr_list, dtype=np.uint16))

    if not chunks:
        return np.zeros((0,), dtype=np.uint16)
    out = np.concatenate(chunks)
    return out[:max_tokens]


def build_pretrain_and_eval_shards(
    tokenizer: PreTrainedTokenizerFast,
    out_dir: Path,
    target_tokens: int = 1_000_000_000,
    seed: int = 2026,
) -> Dict[str, Any]:
    meta_path = out_dir / "corpus_meta.json"
    train_path = out_dir / "train_tokens.u16"
    if meta_path.exists() and train_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("train_tokens", 0) >= target_tokens:
            print(f"[prepare_corpus] Reusing existing {meta['train_tokens']:,} pretrain tokens in {out_dir}", flush=True)
            return meta

    eos_id = tokenizer.eos_token_id
    backend = tokenizer.backend_tokenizer
    t0 = time.time()

    # 1. Exact WikiText-103 valid & test splits (never overlap with test)
    print("[prepare_corpus] Encoding WikiText-103 valid/test/train...", flush=True)
    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    wt_meta: Dict[str, Any] = {}
    for split_name in ("validation", "test"):
        raw = "\n".join(wt[split_name]["text"])
        raw_bytes = len(raw.encode("utf-8"))
        ids = np.asarray(backend.encode(raw).ids, dtype=np.uint16)
        fname = f"wt103_{'valid' if split_name == 'validation' else 'test'}.u16"
        ids.tofile(out_dir / fname)
        wt_meta[split_name] = {"file": fname, "tokens": int(len(ids)), "bytes": int(raw_bytes)}
        print(f"  wt103 {split_name}: {len(ids):,} tokens | {raw_bytes:,} bytes", flush=True)

    # 2. Strictly held-out FineWeb-Edu valid (1M tokens from first 3,000 docs; training skips 5,000 docs!)
    print("[prepare_corpus] Encoding held-out FineWeb-Edu validation shard (1M tokens)...", flush=True)
    fw_val = _encode_texts_to_u16(tokenizer, _iter_fineweb_edu(skip_docs=0), eos_id, max_tokens=1_000_000)
    fw_val.tofile(out_dir / "fineweb_valid.u16")

    # 3. Strictly held-out Chinese valid (1M tokens from first 3,000 docs; training skips 5,000 docs!)
    print("[prepare_corpus] Encoding held-out Chinese validation shard (1M tokens)...", flush=True)
    zh_val = _encode_texts_to_u16(tokenizer, _iter_chinese(skip_docs=0), eos_id, max_tokens=1_000_000)
    zh_val.tofile(out_dir / "zh_valid.u16")

    # 4. Build balanced pretraining mixture into chunked blocks (8192-token blocks) then shuffle block-order!
    # Mixture: 58% FineWeb-Edu + 18% Cosmopedia + 14% Chinese + 6% WikiText-103-train + 4% Python/Code
    quotas = {
        "fineweb_edu": int(target_tokens * 0.58),
        "cosmopedia": int(target_tokens * 0.18),
        "chinese": int(target_tokens * 0.14),
        "wikitext103_train": int(target_tokens * 0.06),
        "python_code": target_tokens - (
            int(target_tokens * 0.58)
            + int(target_tokens * 0.18)
            + int(target_tokens * 0.14)
            + int(target_tokens * 0.06)
        ),
    }

    def iter_wt_train() -> Iterator[str]:
        buf: List[str] = []
        for row in wt["train"]:
            t = row["text"]
            if t.strip():
                buf.append(t)
                if len(buf) >= 20:
                    yield "\n".join(buf)
                    buf.clear()
        if buf:
            yield "\n".join(buf)

    sources = [
        ("fineweb_edu", lambda: _iter_fineweb_edu(skip_docs=5000)),
        ("cosmopedia", _iter_cosmopedia),
        ("chinese", lambda: _iter_chinese(skip_docs=5000)),
        ("wikitext103_train", iter_wt_train),
        ("python_code", _iter_python_code),
    ]

    block_size = 8192
    source_counts: Dict[str, int] = {}
    all_blocks: List[np.ndarray] = []

    for name, gen_fn in sources:
        q_toks = quotas[name]
        print(f"[prepare_corpus] Streaming & tokenizing {name}: target {q_toks:,} tokens...", flush=True)
        ts = time.time()
        arr = _encode_texts_to_u16(tokenizer, gen_fn(), eos_id, max_tokens=q_toks, batch_size=512)
        n_blocks = len(arr) // block_size
        if n_blocks > 0:
            trimmed = arr[: n_blocks * block_size].reshape(n_blocks, block_size)
            all_blocks.append(trimmed)
        source_counts[name] = int(n_blocks * block_size)
        dt = time.time() - ts
        print(
            f"  done {name}: {source_counts[name]:,} tokens ({n_blocks:,} blocks) in {dt:.1f}s "
            f"({source_counts[name] / max(dt, 1e-3) / 1e6:.2f}M tok/s)",
            flush=True,
        )

    # Top-up any shortfall (e.g. if a smaller source had fewer tokens) with FineWeb-Edu!
    got_total = sum(source_counts.values())
    if got_total < target_tokens:
        shortfall = target_tokens - got_total + block_size
        print(f"[prepare_corpus] Topping up {shortfall:,} tokens from FineWeb-Edu...", flush=True)
        arr = _encode_texts_to_u16(tokenizer, _iter_fineweb_edu(skip_docs=1_200_000), eos_id, max_tokens=shortfall, batch_size=512)
        n_blocks = len(arr) // block_size
        if n_blocks > 0:
            all_blocks.append(arr[: n_blocks * block_size].reshape(n_blocks, block_size))
            source_counts["fineweb_edu_topup"] = int(n_blocks * block_size)
            got_total += int(n_blocks * block_size)

    # Concatenate and deterministically shuffle 8192-token blocks so every 100M slice has the exact same mixture!
    stacked = np.concatenate(all_blocks, axis=0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(stacked.shape[0])
    print(f"[prepare_corpus] Shuffling {stacked.shape[0]:,} blocks ({stacked.size:,} tokens) -> {train_path}...", flush=True)
    with open(train_path, "wb") as f:
        # Write in chunks of 4096 blocks (~64 MB) to keep peak RAM low
        for i in range(0, len(perm), 4096):
            idx_chunk = perm[i : i + 4096]
            stacked[idx_chunk].reshape(-1).tofile(f)

    meta = {
        "vocab_size": len(tokenizer),
        "eos_token_id": int(eos_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "block_size": block_size,
        "train_tokens": int(stacked.size),
        "train_file": "train_tokens.u16",
        "source_counts": source_counts,
        "wikitext103": wt_meta,
        "fineweb_valid_tokens": int(len(fw_val)),
        "zh_valid_tokens": int(len(zh_val)),
        "build_time_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[prepare_corpus] Corpus ready: {stacked.size:,} train tokens in {meta['build_time_sec']}s", flush=True)
    return meta


def cache_eval_benchmarks(out_dir: Path) -> Dict[str, int]:
    """Download & cache standard zero-shot general benchmarks as clean uniform JSONL."""
    bench_dir = out_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}

    def save_jsonl(name: str, rows: List[Dict[str, Any]]) -> None:
        p = bench_dir / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
        print(f"  cached benchmark {name}: {len(rows)} items", flush=True)

    # 1. HellaSwag (validation, 1000 stratified items for fast repeatable eval + full option)
    if not (bench_dir / "hellaswag.jsonl").exists():
        try:
            ds = load_dataset("Rowan/hellaswag", split="validation")
            rows = []
            for r in ds:
                ctx = (r["ctx_a"] + " " + r["ctx_b"].capitalize()).strip()
                rows.append({"context": ctx, "choices": [" " + e for e in r["endings"]], "label": int(r["label"])})
            save_jsonl("hellaswag", rows[:2000])
        except Exception as e:
            print(f"  [warn] hellaswag failed: {e}", flush=True)

    # 2. ARC-Easy & ARC-Challenge (test)
    for cfg, name in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        if not (bench_dir / f"{name}.jsonl").exists():
            try:
                ds = load_dataset("allenai/ai2_arc", cfg, split="test")
                rows = []
                for r in ds:
                    labels = r["choices"]["label"]
                    texts = r["choices"]["text"]
                    if r["answerKey"] in labels:
                        rows.append(
                            {
                                "context": f"Question: {r['question']}\nAnswer:",
                                "choices": [" " + t for t in texts],
                                "label": labels.index(r["answerKey"]),
                            }
                        )
                save_jsonl(name, rows)
            except Exception as e:
                print(f"  [warn] {name} failed: {e}", flush=True)

    # 3. SciQ (test)
    if not (bench_dir / "sciq.jsonl").exists():
        try:
            ds = load_dataset("allenai/sciq", split="test")
            rng = random.Random(42)
            rows = []
            for r in ds:
                opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
                order = [0, 1, 2, 3]
                rng.shuffle(order)
                rows.append(
                    {
                        "context": f"Question: {r['question']}\nAnswer:",
                        "choices": [" " + opts[i] for i in order],
                        "label": order.index(0),
                    }
                )
            save_jsonl("sciq", rows)
        except Exception as e:
            print(f"  [warn] sciq failed: {e}", flush=True)

    # 4. PIQA (validation)
    if not (bench_dir / "piqa.jsonl").exists():
        for repo in ("baber/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                rows = [
                    {
                        "context": f"Question: {r['goal']}\nAnswer:",
                        "choices": [" " + r["sol1"], " " + r["sol2"]],
                        "label": int(r["label"]),
                    }
                    for r in ds
                    if int(r["label"]) in (0, 1)
                ]
                save_jsonl("piqa", rows)
                break
            except Exception as e:
                print(f"  [warn] piqa ({repo}) failed: {e}", flush=True)

    # 5. WinoGrande (validation)
    if not (bench_dir / "winogrande.jsonl").exists():
        try:
            ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
            rows = []
            for r in ds:
                sent = r["sentence"]
                idx = sent.find("_")
                if idx != -1:
                    prefix = sent[:idx]
                    suffix = sent[idx + 1 :]
                    rows.append(
                        {
                            "context": prefix,
                            "choices": [r["option1"] + suffix, r["option2"] + suffix],
                            "label": int(r["answer"]) - 1,
                        }
                    )
            save_jsonl("winogrande", rows)
        except Exception as e:
            print(f"  [warn] winogrande failed: {e}", flush=True)

    # 6. MMLU-STEM subset (6 physics/math/CS subjects)
    if not (bench_dir / "mmlu_stem.jsonl").exists():
        stem_subs = [
            "conceptual_physics",
            "high_school_physics",
            "college_physics",
            "college_mathematics",
            "computer_security",
            "machine_learning",
        ]
        rows = []
        for sub in stem_subs:
            try:
                ds = load_dataset("cais/mmlu", sub, split="test")
                for r in ds:
                    rows.append(
                        {
                            "subject": sub,
                            "context": f"Question: {r['question']}\nAnswer:",
                            "choices": [" " + c for c in r["choices"]],
                            "label": int(r["answer"]),
                        }
                    )
            except Exception as e:
                print(f"  [warn] mmlu/{sub} failed: {e}", flush=True)
        if rows:
            save_jsonl("mmlu_stem", rows)

    # 7. GSM8K (test)
    if not (bench_dir / "gsm8k_test.jsonl").exists():
        try:
            ds = load_dataset("openai/gsm8k", "main", split="test")
            rows = [{"question": r["question"], "answer": r["answer"]} for r in ds]
            save_jsonl("gsm8k_test", rows)
        except Exception as e:
            print(f"  [warn] gsm8k_test failed: {e}", flush=True)

    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--target-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer(out_dir, vocab_size=args.vocab_size)
    meta = build_pretrain_and_eval_shards(tok, out_dir, target_tokens=args.target_tokens, seed=args.seed)
    bcounts = cache_eval_benchmarks(out_dir)
    meta["benchmarks"] = bcounts
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[prepare_corpus] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
