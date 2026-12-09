"""Stream and mix trusted HF corpora (Science/Edu, Math, Code, Indonesian) into .npy memmap shards."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DomainSource:
    """One streaming Hugging Face text source and its target token share."""

    name: str
    dataset_id: str
    subset: Optional[str]
    split: str
    text_column: str
    weight: float


DEFAULT_MIDTRAIN_SOURCES: Tuple[DomainSource, ...] = (
    DomainSource("science_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 0.30),
    DomainSource("math", "HuggingFaceTB/finemath", "finemath-4plus", "train", "text", 0.22),
    DomainSource("coding", "codeparrot/codeparrot-clean", None, "train", "content", 0.18),
    DomainSource("indonesian_web", "HuggingFaceFW/fineweb-2", "ind_Latn", "train", "text", 0.22),
    DomainSource("indonesian_wiki", "wikimedia/wikipedia", "20231101.id", "train", "text", 0.08),
)


def _iter_hf_texts(source: DomainSource) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(source.dataset_id, source.subset, split=source.split, streaming=True)
    for row in ds:
        text = row.get(source.text_column)
        if isinstance(text, str) and text.strip():
            yield text


def build_midtrain_memmap(
    output_dir: Path,
    total_tokens: int,
    val_tokens: int,
    shard_tokens: int = 100_000_000,
    sources: Sequence[DomainSource] = DEFAULT_MIDTRAIN_SOURCES,
    tokenizer_name: str = "gpt2",
    seed: int = 42,
    stream_factory: Optional[Callable[[DomainSource], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Mix streaming domain texts by token budget and write flat int32 .npy shards + val.npy."""
    if total_tokens <= val_tokens:
        raise ValueError("total_tokens must be greater than val_tokens")
    if shard_tokens <= 0:
        raise ValueError("shard_tokens must be positive")
    weight_sum = sum(s.weight for s in sources)
    if not sources or weight_sum <= 0:
        raise ValueError("sources must be non-empty with positive total weight")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    eos_id = int(tok.eos_token_id)
    make_stream = stream_factory or _iter_hf_texts

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    active: List[Tuple[DomainSource, Iterator[str], float]] = [
        (s, iter(make_stream(s)), s.weight / weight_sum) for s in sources
    ]
    counts: Dict[str, int] = {s.name: 0 for s in sources}

    val_buf: List[int] = []
    shard_buf: List[int] = []
    shard_idx = 0
    written_train = 0

    def _flush_shard(tokens: List[int], path: Path) -> None:
        arr = np.asarray(tokens, dtype=np.int32)
        np.save(path, arr)

    while len(val_buf) + written_train + len(shard_buf) < total_tokens and active:
        probs = np.array([a[2] for a in active], dtype=np.float64)
        probs /= probs.sum()
        idx = int(rng.choice(len(active), p=probs))
        src, stream, _ = active[idx]
        try:
            text = next(stream)
        except StopIteration:
            active.pop(idx)
            continue

        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        ids.append(eos_id)
        counts[src.name] += len(ids)

        if len(val_buf) < val_tokens:
            need = val_tokens - len(val_buf)
            val_buf.extend(ids[:need])
            ids = ids[need:]

        if ids:
            shard_buf.extend(ids)
            while len(shard_buf) >= shard_tokens and written_train < (total_tokens - val_tokens):
                take = min(shard_tokens, (total_tokens - val_tokens) - written_train)
                _flush_shard(shard_buf[:take], output_dir / f"train_{shard_idx:04d}.npy")
                shard_buf = shard_buf[take:]
                written_train += take
                shard_idx += 1

    _flush_shard(val_buf[:val_tokens], output_dir / "val.npy")
    rem = min(len(shard_buf), max(0, (total_tokens - val_tokens) - written_train))
    if rem > 0:
        _flush_shard(shard_buf[:rem], output_dir / f"train_{shard_idx:04d}.npy")
        written_train += rem
        shard_idx += 1

    meta = {
        "tokenizer": tokenizer_name,
        "vocab_size": int(tok.vocab_size),
        "val_tokens": len(val_buf[:val_tokens]),
        "train_tokens": written_train,
        "num_train_shards": shard_idx,
        "domain_tokens": counts,
        "sources": [asdict(s) for s in sources],
    }
    (output_dir / "midtrain_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _merge_bpe_vocab(
    base_json: Dict[str, Any],
    donor_merges: Sequence[Sequence[str] | str],
    base_tok_encode: Callable[[str], List[int]],
    donor_decode_token: Callable[[str], str],
    target_vocab_size: int,
) -> Tuple[Dict[str, Any], Dict[str, List[int]], int]:
    """Append non-overlapping donor BPE merges to base_json without altering base IDs or merges."""
    model = base_json["model"]
    vocab: Dict[str, int] = dict(model["vocab"])
    merges: List[Any] = list(model["merges"])
    base_len = len(vocab)
    added = 0
    subword_map: Dict[str, List[int]] = {}

    for entry in donor_merges:
        if len(vocab) >= target_vocab_size:
            break
        pair = entry.split(" ") if isinstance(entry, str) else list(entry)
        if len(pair) != 2:
            continue
        left, right = pair[0], pair[1]
        merged = left + right
        if merged in vocab or left not in vocab or right not in vocab:
            continue
        new_id = len(vocab)
        vocab[merged] = new_id
        merges.append(entry)
        raw_text = donor_decode_token(merged)
        sub_ids = base_tok_encode(raw_text)
        subword_map[str(new_id)] = sub_ids if sub_ids else [vocab[left], vocab[right]]
        added += 1

    model["vocab"] = vocab
    model["merges"] = merges
    return base_json, subword_map, added


def extend_gpt2_tokenizer(
    output_dir: Path,
    target_vocab_size: int = 58496,
    sample_docs_per_source: int = 25000,
    base_tokenizer: str = "gpt2",
    sources: Sequence[DomainSource] = (DEFAULT_MIDTRAIN_SOURCES[3], DEFAULT_MIDTRAIN_SOURCES[4], DEFAULT_MIDTRAIN_SOURCES[2]),
    stream_factory: Optional[Callable[[DomainSource], Iterable[str]]] = None,
) -> Dict[str, Any]:
    """Extend GPT-2 via true BPE merge injection (preserves all 50257 base IDs & English merges)."""
    from itertools import islice
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    base_tok = AutoTokenizer.from_pretrained(base_tokenizer, use_fast=True)
    base_len = len(base_tok)
    if target_vocab_size <= base_len:
        raise ValueError(f"target_vocab_size ({target_vocab_size}) must exceed base vocab ({base_len})")
    make_stream = stream_factory or _iter_hf_texts

    corpus = [t for src in sources for t in islice(make_stream(src), sample_docs_per_source)]
    donor = base_tok.train_new_from_iterator(iter(corpus), vocab_size=target_vocab_size)
    base_json = json.loads(base_tok._tokenizer.to_str())
    donor_json = json.loads(donor._tokenizer.to_str())

    merged_json, subword_map, added = _merge_bpe_vocab(
        base_json=base_json,
        donor_merges=donor_json["model"]["merges"],
        base_tok_encode=lambda s: base_tok.encode(s, add_special_tokens=False),
        donor_decode_token=lambda tok: donor.convert_tokens_to_string([tok]),
        target_vocab_size=target_vocab_size,
    )
    extended_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(merged_json)),
        bos_token=base_tok.bos_token,
        eos_token=base_tok.eos_token,
        unk_token=base_tok.unk_token,
        pad_token=base_tok.pad_token,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    extended_tok.save_pretrained(str(output_dir))
    (output_dir / "added_tokens_subwords.json").write_text(json.dumps(subword_map), encoding="utf-8")
    return {"base_vocab_size": base_len, "added_tokens": added, "new_vocab_size": len(extended_tok)}
