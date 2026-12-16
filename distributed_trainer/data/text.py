"""Text dataset downloaders (Hugging Face ``datasets``)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from distributed_trainer.data.base import BaseDatasetBuilder, DatasetSpec


@dataclass
class TextExample:
    """Tokenized classification example."""

    input_ids: torch.Tensor
    label: int


class TextClassificationDataset(Dataset):
    """In-memory tokenized text classification dataset."""

    def __init__(self, examples: list[TextExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.examples[index]
        return item.input_ids, item.label


def collate_text_batch(
    batch: list[tuple[torch.Tensor, int]],
    *,
    pad_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length token sequences for a DataLoader batch.

    Returns:
        ``(input_ids, lengths, labels)``
    """
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    input_ids = pad_sequence(list(sequences), batch_first=True, padding_value=pad_idx)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    return input_ids, lengths, label_tensor


class SimpleTokenizer:
    """Whitespace / punctuation tokenizer with a fixed vocabulary.

    Built for baseline experiments so we avoid shipping a heavyweight
    transformer tokenizer dependency into every image-only run.
    """

    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, vocab: dict[str, int], max_length: int = 256) -> None:
        self.vocab = vocab
        self.max_length = max_length
        self.pad_idx = vocab[self.PAD]
        self.unk_idx = vocab[self.UNK]

    @classmethod
    def build(
        cls,
        texts: list[str],
        *,
        vocab_size: int = 10000,
        max_length: int = 256,
        min_freq: int = 2,
    ) -> SimpleTokenizer:
        """Construct a vocabulary from raw training texts."""
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(cls._tokenize(text))

        vocab: dict[str, int] = {cls.PAD: 0, cls.UNK: 1}
        for token, freq in counts.most_common():
            if freq < min_freq:
                break
            if len(vocab) >= vocab_size:
                break
            if token not in vocab:
                vocab[token] = len(vocab)
        return cls(vocab=vocab, max_length=max_length)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
        return [tok for tok in cleaned.split() if tok]

    def encode(self, text: str) -> torch.Tensor:
        tokens = self._tokenize(text)[: self.max_length]
        ids = [self.vocab.get(tok, self.unk_idx) for tok in tokens] or [self.pad_idx]
        return torch.tensor(ids, dtype=torch.long)


class _HFTextBuilder(BaseDatasetBuilder):
    """Shared Hugging Face text-classification dataset builder."""

    hf_path: str
    hf_name: str | None
    text_field: str
    label_field: str
    train_split: str = "train"
    val_split: str | None = "test"
    max_length: int = 256

    def download(self, root: Path) -> Path:
        from datasets import load_dataset

        root.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"cache_dir": str(root / "hf_cache")}
        if self.hf_name is not None:
            load_dataset(self.hf_path, self.hf_name, **kwargs)
        else:
            load_dataset(self.hf_path, **kwargs)
        return root

    def _load_split(self, root: Path, split: str, download: bool):
        from datasets import load_dataset

        kwargs: dict[str, Any] = {
            "split": split,
            "cache_dir": str(root / "hf_cache"),
        }
        if not download:
            kwargs["download_mode"] = "reuse_dataset_if_exists"
        if self.hf_name is not None:
            return load_dataset(self.hf_path, self.hf_name, **kwargs)
        return load_dataset(self.hf_path, **kwargs)

    def build(
        self,
        root: Path,
        *,
        val_fraction: float,
        download: bool,
        max_train_samples: int | None = None,
        max_val_samples: int | None = None,
        seed: int = 42,
        vocab_size: int = 10000,
    ) -> tuple[Dataset, Dataset, dict[str, Any]]:
        del val_fraction  # Prefer official splits when present.
        root.mkdir(parents=True, exist_ok=True)

        train_hf = self._load_split(root, self.train_split, download)
        if self.val_split is not None:
            val_hf = self._load_split(root, self.val_split, download)
        else:
            split = train_hf.train_test_split(test_size=0.1, seed=seed)
            train_hf, val_hf = split["train"], split["test"]

        if max_train_samples is not None:
            train_hf = train_hf.select(range(min(max_train_samples, len(train_hf))))
        if max_val_samples is not None:
            val_hf = val_hf.select(range(min(max_val_samples, len(val_hf))))

        texts = [row[self.text_field] for row in train_hf]
        tokenizer = SimpleTokenizer.build(
            texts,
            vocab_size=vocab_size,
            max_length=self.max_length,
        )

        def _to_examples(hf_split) -> list[TextExample]:
            out: list[TextExample] = []
            for row in hf_split:
                out.append(
                    TextExample(
                        input_ids=tokenizer.encode(row[self.text_field]),
                        label=int(row[self.label_field]),
                    )
                )
            return out

        train_ds = TextClassificationDataset(_to_examples(train_hf))
        val_ds = TextClassificationDataset(_to_examples(val_hf))
        extras = {
            "modality": "text",
            "tokenizer": tokenizer,
            "vocab_size": len(tokenizer.vocab),
            "pad_idx": tokenizer.pad_idx,
            "collate_fn": _make_collate(tokenizer.pad_idx),
        }
        return train_ds, val_ds, extras


def _make_collate(pad_idx: int) -> Callable:
    def _collate(batch: list[tuple[torch.Tensor, int]]):
        return collate_text_batch(batch, pad_idx=pad_idx)

    return _collate


class AGNewsBuilder(_HFTextBuilder):
    """AG News topic classification (4 classes)."""

    spec = DatasetSpec(
        name="ag_news",
        modality="text",
        num_classes=4,
        description="AG News (Hugging Face)",
    )
    hf_path = "ag_news"
    hf_name = None
    text_field = "text"
    label_field = "label"


class IMDBBuilder(_HFTextBuilder):
    """IMDB movie-review sentiment (2 classes)."""

    spec = DatasetSpec(
        name="imdb",
        modality="text",
        num_classes=2,
        description="IMDB (Hugging Face)",
    )
    hf_path = "imdb"
    hf_name = None
    text_field = "text"
    label_field = "label"
    max_length = 512


class SST2Builder(_HFTextBuilder):
    """Stanford Sentiment Treebank binary (GLUE SST-2)."""

    spec = DatasetSpec(
        name="sst2",
        modality="text",
        num_classes=2,
        description="GLUE SST-2 (Hugging Face)",
    )
    hf_path = "glue"
    hf_name = "sst2"
    text_field = "sentence"
    label_field = "label"
    train_split = "train"
    val_split = "validation"
    max_length = 128


TEXT_BUILDERS: dict[str, BaseDatasetBuilder] = {
    "ag_news": AGNewsBuilder(),
    "imdb": IMDBBuilder(),
    "sst2": SST2Builder(),
}
