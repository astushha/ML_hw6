"""
text_dataset.py

Датасет для обучения decoder-only генератора текста.

1. Читаем текст (один или несколько .txt файлов).
2. Разбиваем его на ЗАКОНЧЕННЫЕ блоки: сначала по абзацам, а слишком длинные
   абзацы дополнительно режем по предложениям — так модель не видит
   "рваных" кусков текста без начала/конца мысли.
3. Каждый блок токенизируем и оборачиваем в <s> ... </s>.
4. Все блоки склеиваем в один длинный поток токенов и нарезаем на окна
   длиной max_length со сдвигом (шагом) max_length — так весь текст
   попадает в обучение, без пропусков и без лишнего дублирования.
"""

import glob
import os
import re
from typing import List, Optional

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers


SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?…])\s+')


def load_raw_text(paths: List[str]) -> str:
    """Принимает список путей к .txt файлам (или к папке с ними) и склеивает их в одну строку."""
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, '*.txt'))))
        else:
            files.append(p)

    texts = []
    for f in files:
        with open(f, encoding='utf-8') as fh:
            texts.append(fh.read())
    return '\n\n'.join(texts)


def split_into_blocks(text: str, max_block_chars: int = 800) -> List[str]:
    """Абзацы; слишком длинные абзацы дополнительно дробим по предложениям."""
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]

    blocks: List[str] = []
    for para in paragraphs:
        if len(para) <= max_block_chars:
            blocks.append(para)
            continue
        # длинный абзац -> режем по предложениям и собираем в куски поменьше
        sentences = SENTENCE_SPLIT_RE.split(para)
        chunk = ''
        for sent in sentences:
            if len(chunk) + len(sent) > max_block_chars and chunk:
                blocks.append(chunk.strip())
                chunk = sent
            else:
                chunk = f'{chunk} {sent}'.strip()
        if chunk:
            blocks.append(chunk.strip())
    return blocks


def train_bpe_tokenizer(blocks: List[str], vocab_size: int = 8000) -> Tokenizer:
    """Вариант 2 из задания: простой BPE-токенизатор, обученный на своём корпусе."""
    tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=['<pad>', '<s>', '</s>', '<unk>'],
    )
    tokenizer.train_from_iterator(blocks, trainer=trainer)
    return tokenizer


class TextGenDataset(Dataset):
    def __init__(
        self,
        text_paths: List[str],
        max_length: int = 128,
        tokenizer: Optional[Tokenizer] = None,
        vocab_size: int = 8000,
        max_block_chars: int = 800,
    ) -> None:
        """
        text_paths: список путей к .txt файлам (или к папке с ними).
        tokenizer: готовый Tokenizer (Вариант 1, например mistral_tokenizer.json).
                   Если None — обучаем свой BPE-токенизатор на этом же корпусе (Вариант 2).
        max_length: размер окна контекста (в токенах); каждый пример датасета
                    имеет длину max_length + 1 (последний токен — "цель" для сдвига на 1).
        """
        self.max_length = max_length

        raw_text = load_raw_text(text_paths)
        blocks = split_into_blocks(raw_text, max_block_chars=max_block_chars)
        if not blocks:
            raise ValueError('Не нашлось ни одного текстового блока — проверьте путь(и) к корпусу.')

        if tokenizer is None:
            tokenizer = train_bpe_tokenizer(blocks, vocab_size=vocab_size)
        else:
            # на случай, если в готовом токенизаторе ещё нет наших спецтокенов
            tokenizer.add_special_tokens(['<pad>', '<s>', '</s>'])
        self.tokenizer = tokenizer

        self.pad_id = self.tokenizer.token_to_id('<pad>')
        self.bos_id = self.tokenizer.token_to_id('<s>')
        self.eos_id = self.tokenizer.token_to_id('</s>')

        # Склеиваем все блоки в один поток токенов: <s> block1 </s> <s> block2 </s> ...
        token_stream: List[int] = []
        for block in blocks:
            ids = self.tokenizer.encode(block).ids
            if not ids:
                continue
            token_stream.append(self.bos_id)
            token_stream.extend(ids)
            token_stream.append(self.eos_id)
        self.token_stream = token_stream

        # Скользящее окно с шагом max_length -> проходим ВЕСЬ текст без пропусков
        window = max_length + 1  # +1: последний токен нужен как target для сдвига на 1
        self.examples: List[List[int]] = []
        for start in range(0, max(len(token_stream) - 1, 0), max_length):
            chunk = token_stream[start:start + window]
            if len(chunk) >= 2:
                self.examples.append(chunk)

        print(f'Блоков текста: {len(blocks)} | токенов всего: {len(token_stream)} | '
              f'обучающих окон: {len(self.examples)}')

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def get_pad_token_id(self) -> int:
        return self.pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.examples[idx], dtype=torch.long)


class Collator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[torch.Tensor]) -> torch.Tensor:
        max_len = max(x.size(0) for x in batch)
        padded = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        for i, x in enumerate(batch):
            padded[i, :x.size(0)] = x
        return padded
