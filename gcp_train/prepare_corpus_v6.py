"""Phase-VI 2.0B-Token EN + ZH + Real Open Python Code + FineMath Corpus & Eval Suite Builder.

Directly fixes Phase-V's `python_code: 0` corpus gap and adds dedicated curated mathematical
pretraining (`HuggingFaceTB/finemath` finemath-4plus / `open-web-math`) plus strictly disjoint
validation shards for ALL 5 domains (`wt103`, `fineweb`, `code`, `math`, `zh`) and all 8 cached
zero-shot benchmarks (`11,772` prompts).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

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


def _iter_python_code(skip_docs: int = 0) -> Iterator[str]:
    candidates = [
        ("codeparrot/codeparrot-clean", None),
        ("codeparrot/github-code-clean", "Python-all"),
        ("flytech/python-codes-25k", None),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            yielded = 0
            for idx, row in enumerate(ds):
                if idx < skip_docs:
                    continue
                txt = (row.get("content") or row.get("code") or row.get("text") or row.get("output") or "").strip()
                if 100 <= len(txt) <= 40000:
                    yielded += 1
                    yield txt
            if yielded > 0:
                return
        except Exception as e:
            print(f"[prepare_corpus_v6] Code fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)


def _iter_math(skip_docs: int = 0) -> Iterator[str]:
    candidates = [
        ("HuggingFaceTB/finemath", "finemath-4plus"),
        ("HuggingFaceTB/finemath", "finemath-3plus"),
        ("open-web-math/open-web-math", None),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            yielded = 0
            for idx, row in enumerate(ds):
                if idx < skip_docs:
                    continue
                txt = (row.get("text") or "").strip()
                if len(txt) >= 120:
                    yielded += 1
                    yield txt
            if yielded > 0:
                return
        except Exception as e:
            print(f"[prepare_corpus_v6] Math fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)


def _iter_cosmopedia() -> Iterator[str]:
    candidates = [
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
        ("HuggingFaceTB/cosmopedia-100k", None),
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
            print(f"[prepare_corpus_v6] Cosmopedia fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)
    yield from _iter_fineweb_edu(skip_docs=600_000)


def _iter_chinese(skip_docs: int = 0) -> Iterator[str]:
    candidates = [
        ("wikimedia/wikipedia", "20231101.zh"),
        ("HuggingFaceFW/fineweb-2", "cmn_Hani"),
    ]
    for repo, cfg in candidates:
        try:
            ds = load_dataset(repo, name=cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
            yielded = 0
            for idx, row in enumerate(ds):
                if idx < skip_docs:
                    continue
                txt = (row.get("text") or "").strip()
                if len(txt) >= 80:
                    yielded += 1
                    yield txt
            if yielded > 0:
                return
        except Exception as e:
            print(f"[prepare_corpus_v6] Chinese fallback ({repo}/{cfg}): {type(e).__name__}: {e}", flush=True)


def build_tokenizer(out_dir: Path, vocab_size: int = 32768) -> PreTrainedTokenizerFast:
    tok_dir = out_dir / "tokenizer"
    if (tok_dir / "tokenizer.json").exists() and (tok_dir / "tokenizer_config.json").exists():
        print(f"[prepare_corpus_v6] Reusing existing tokenizer from {tok_dir}", flush=True)
        return PreTrainedTokenizerFast.from_pretrained(str(tok_dir))

    print(f"[prepare_corpus_v6] Sampling balanced EN+Math+Python+ZH corpus for {vocab_size}-vocab ByteLevel BPE...", flush=True)
    t0 = time.time()
    samples: List[str] = []

    def take_n(gen: Iterator[str], limit_chars: int, label: str) -> None:
        got, cnt = 0, 0
        for txt in gen:
            samples.append(txt[:4000])
            got += min(len(txt), 4000)
            cnt += 1
            if got >= limit_chars:
                break
        print(f"  sampled {label}: {cnt} docs ({got / 1e6:.2f} MB)", flush=True)

    take_n(_iter_fineweb_edu(skip_docs=0), 35_000_000, "fineweb-edu")
    take_n(_iter_python_code(skip_docs=0), 22_000_000, "python-code")
    take_n(_iter_math(skip_docs=0), 22_000_000, "finemath")
    take_n(_iter_chinese(skip_docs=0), 22_000_000, "chinese")
    take_n(_iter_cosmopedia(), 10_000_000, "cosmopedia")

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
        if wt_chars >= 12_000_000:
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
    print(f"[prepare_corpus_v6] Built 32K Code+Math+Bilingual tokenizer in {time.time() - t0:.1f}s (vocab={len(fast_tok)})", flush=True)
    return fast_tok


def _encode_texts_to_u16(
    tokenizer: PreTrainedTokenizerFast,
    texts: Iterable[str],
    eos_id: int,
    max_tokens: int,
    batch_size: int = 512,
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
    return np.concatenate(chunks)[:max_tokens]


def build_pretrain_and_eval_shards(
    tokenizer: PreTrainedTokenizerFast,
    out_dir: Path,
    target_tokens: int = 2_000_000_000,
    seed: int = 2026,
) -> Dict[str, Any]:
    meta_path = out_dir / "corpus_meta.json"
    train_path = out_dir / "train_tokens.u16"
    if meta_path.exists() and train_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("train_tokens", 0) >= target_tokens and meta.get("source_counts", {}).get("python_code", 0) > 0:
            print(f"[prepare_corpus_v6] Reusing existing {meta['train_tokens']:,} pretrain tokens in {out_dir}", flush=True)
            return meta

    eos_id = tokenizer.eos_token_id
    backend = tokenizer.backend_tokenizer
    t0 = time.time()

    # 1. WikiText-103 valid & test splits (+ exact UTF-8 bytes for tokenizer-independent BPB)
    print("[prepare_corpus_v6] Encoding WikiText-103 valid/test...", flush=True)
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

    # 2. Strictly disjoint domain validation shards (first 1M tokens; training skips >= 5,000 docs!)
    print("[prepare_corpus_v6] Encoding strictly disjoint domain validation shards (1M tok each)...", flush=True)
    fw_val = _encode_texts_to_u16(tokenizer, _iter_fineweb_edu(skip_docs=0), eos_id, max_tokens=1_000_000)
    fw_val.tofile(out_dir / "fineweb_valid.u16")

    code_val = _encode_texts_to_u16(tokenizer, _iter_python_code(skip_docs=0), eos_id, max_tokens=1_000_000)
    code_val.tofile(out_dir / "code_valid.u16")

    math_val = _encode_texts_to_u16(tokenizer, _iter_math(skip_docs=0), eos_id, max_tokens=1_000_000)
    math_val.tofile(out_dir / "math_valid.u16")

    zh_val = _encode_texts_to_u16(tokenizer, _iter_chinese(skip_docs=0), eos_id, max_tokens=1_000_000)
    zh_val.tofile(out_dir / "zh_valid.u16")

    print(
        f"  disjoint val shards: fineweb={len(fw_val):,} | code={len(code_val):,} | "
        f"math={len(math_val):,} | zh={len(zh_val):,}",
        flush=True,
    )
    assert len(code_val) >= 500_000 and len(math_val) >= 500_000, "Failed to load public code/math validation shards!"

    # 3. 2.0B-token balanced mixture: 42% FineWeb-Edu + 18% Python Code + 18% FineMath + 12% ZH + 6% Cosmopedia + 4% WT103
    quotas = {
        "fineweb_edu": int(target_tokens * 0.42),
        "python_code": int(target_tokens * 0.18),
        "finemath": int(target_tokens * 0.18),
        "chinese": int(target_tokens * 0.12),
        "cosmopedia": int(target_tokens * 0.06),
        "wikitext103_train": target_tokens
        - (
            int(target_tokens * 0.42)
            + int(target_tokens * 0.18)
            + int(target_tokens * 0.18)
            + int(target_tokens * 0.12)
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
        ("python_code", lambda: _iter_python_code(skip_docs=5000)),
        ("finemath", lambda: _iter_math(skip_docs=5000)),
        ("chinese", lambda: _iter_chinese(skip_docs=5000)),
        ("cosmopedia", _iter_cosmopedia),
        ("wikitext103_train", iter_wt_train),
    ]

    block_size = 8192
    source_counts: Dict[str, int] = {}
    all_blocks: List[np.ndarray] = []

    for name, gen_fn in sources:
        q_toks = quotas[name]
        print(f"[prepare_corpus_v6] Streaming & tokenizing {name}: target {q_toks:,} tokens...", flush=True)
        ts = time.time()
        arr = _encode_texts_to_u16(tokenizer, gen_fn(), eos_id, max_tokens=q_toks, batch_size=512)
        n_blocks = len(arr) // block_size
        if n_blocks > 0:
            all_blocks.append(arr[: n_blocks * block_size].reshape(n_blocks, block_size))
        source_counts[name] = int(n_blocks * block_size)
        dt = time.time() - ts
        print(
            f"  done {name}: {source_counts[name]:,} tokens ({n_blocks:,} blocks) in {dt:.1f}s "
            f"({source_counts[name] / max(dt, 1e-3) / 1e6:.2f}M tok/s)",
            flush=True,
        )

    # Zero-trust guard: Python Code and FineMath MUST be substantially populated!
    assert source_counts["python_code"] >= int(quotas["python_code"] * 0.5), f"Code shortfall: {source_counts}"
    assert source_counts["finemath"] >= int(quotas["finemath"] * 0.5), f"Math shortfall: {source_counts}"

    got_total = sum(source_counts.values())
    if got_total < target_tokens:
        shortfall = target_tokens - got_total + block_size
        print(f"[prepare_corpus_v6] Topping up {shortfall:,} tokens from FineWeb-Edu...", flush=True)
        arr = _encode_texts_to_u16(tokenizer, _iter_fineweb_edu(skip_docs=1_500_000), eos_id, max_tokens=shortfall, batch_size=512)
        n_blocks = len(arr) // block_size
        if n_blocks > 0:
            all_blocks.append(arr[: n_blocks * block_size].reshape(n_blocks, block_size))
            source_counts["fineweb_edu_topup"] = int(n_blocks * block_size)

    stacked = np.concatenate(all_blocks, axis=0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(stacked.shape[0])
    print(f"[prepare_corpus_v6] Shuffling {stacked.shape[0]:,} blocks ({stacked.size:,} tokens) -> {train_path}...", flush=True)
    with open(train_path, "wb") as f:
        for i in range(0, len(perm), 4096):
            stacked[perm[i : i + 4096]].reshape(-1).tofile(f)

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
        "code_valid_tokens": int(len(code_val)),
        "math_valid_tokens": int(len(math_val)),
        "zh_valid_tokens": int(len(zh_val)),
        "build_time_sec": round(time.time() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[prepare_corpus_v6] Corpus ready: {stacked.size:,} train tokens in {meta['build_time_sec']}s", flush=True)
    return meta


def cache_eval_benchmarks(out_dir: Path) -> Dict[str, int]:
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

    if not (bench_dir / "hellaswag.jsonl").exists():
        ds = load_dataset("Rowan/hellaswag", split="validation")
        rows = [
            {"context": (r["ctx_a"] + " " + r["ctx_b"].capitalize()).strip(), "choices": [" " + e for e in r["endings"]], "label": int(r["label"])}
            for r in ds
        ]
        save_jsonl("hellaswag", rows[:2000])

    for cfg, name in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        if not (bench_dir / f"{name}.jsonl").exists():
            ds = load_dataset("allenai/ai2_arc", cfg, split="test")
            rows = []
            for r in ds:
                labels, texts = r["choices"]["label"], r["choices"]["text"]
                if r["answerKey"] in labels:
                    rows.append({"context": f"Question: {r['question']}\nAnswer:", "choices": [" " + t for t in texts], "label": labels.index(r["answerKey"])})
            save_jsonl(name, rows)

    if not (bench_dir / "sciq.jsonl").exists():
        ds = load_dataset("allenai/sciq", split="test")
        rng = random.Random(42)
        rows = []
        for r in ds:
            opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            rows.append({"context": f"Question: {r['question']}\nAnswer:", "choices": [" " + opts[i] for i in order], "label": order.index(0)})
        save_jsonl("sciq", rows)

    if not (bench_dir / "piqa.jsonl").exists():
        for repo in ("baber/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                rows = [
                    {"context": f"Question: {r['goal']}\nAnswer:", "choices": [" " + r["sol1"], " " + r["sol2"]], "label": int(r["label"])}
                    for r in ds
                    if int(r["label"]) in (0, 1)
                ]
                save_jsonl("piqa", rows)
                break
            except Exception as e:
                print(f"  [warn] piqa ({repo}) failed: {e}", flush=True)

    if not (bench_dir / "winogrande.jsonl").exists():
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        rows = []
        for r in ds:
            sent = r["sentence"]
            idx = sent.find("_")
            if idx != -1:
                rows.append({"context": sent[:idx], "choices": [r["option1"] + sent[idx + 1 :], r["option2"] + sent[idx + 1 :]], "label": int(r["answer"]) - 1})
        save_jsonl("winogrande", rows)

    if not (bench_dir / "mmlu_stem.jsonl").exists():
        stem_subs = ["conceptual_physics", "high_school_physics", "college_physics", "college_mathematics", "computer_security", "machine_learning"]
        rows = []
        for sub in stem_subs:
            ds = load_dataset("cais/mmlu", sub, split="test")
            for r in ds:
                rows.append({"subject": sub, "context": f"Question: {r['question']}\nAnswer:", "choices": [" " + c for c in r["choices"]], "label": int(r["answer"])})
        save_jsonl("mmlu_stem", rows)

    if not (bench_dir / "gsm8k_test.jsonl").exists():
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"question": r["question"], "answer": r["answer"]} for r in ds]
        save_jsonl("gsm8k_test", rows)

    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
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
    print("[prepare_corpus_v6] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
