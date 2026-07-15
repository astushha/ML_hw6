"""
generator_transformer.py

GeneratorTransformer — decoder-only трансформер для авторегрессивной
генерации текста (ДЗ 6, доп. часть — GPT-style генератор).

Архитектура:
    Embedding (token + positional)
        -> N x DecoderOnlyLayer (masked self-attention + FFN)
        -> LayerNorm
        -> Linear projection в vocab_size

Маскируется будущее (causal mask) + паддинг (pad mask), так что модель
не может "подсматривать" вперёд — это и есть авторегрессивность.
"""

from typing import Optional, List, Tuple

import torch
from tokenizers import Tokenizer

from layers import Embedding, MultiheadAttention, FeedForward, DecoderOnlyLayer, DecoderOnlyStack


def get_pad_mask(x: torch.Tensor, pad_index: int) -> torch.Tensor:
    """(batch, seq) -> (batch, 1, seq): True там, где токен НЕ паддинг."""
    return (x != pad_index).unsqueeze(-2)


def get_causal_mask(x: torch.Tensor) -> torch.Tensor:
    """(batch, seq) -> (batch, seq, seq): нижнетреугольная маска (нельзя смотреть в будущее)."""
    batch_size, seq_len = x.size()
    mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device)).bool()
    mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
    return mask


class GeneratorTransformer(torch.nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        d_ff: int = 1024,
        num_layers: int = 6,
        vocab_size: int = 8000,
        pad_index: int = 0,
        bos_index: int = 1,
        eos_index: int = 2,
        dropout: float = 0.1,
        context_len: int = 192,
        tokenizer: Optional[Tokenizer] = None,
        device: str = 'cuda',
    ) -> None:
        super().__init__()

        mha = MultiheadAttention(d_model, num_heads, dropout)
        ffn = FeedForward(d_model, d_ff, dropout)

        self.token_embedding = Embedding(d_model, vocab_size, pad_index)
        self.decoder = DecoderOnlyStack(DecoderOnlyLayer(mha, ffn, dropout), num_layers)
        self.norm = torch.nn.LayerNorm(d_model)
        self.vocab_projection = torch.nn.Linear(d_model, vocab_size)

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.pad_index = pad_index
        self.bos_index = bos_index
        self.eos_token_id = eos_index
        self.context_len = context_len
        self.tokenizer = tokenizer
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq) token ids -> logits: (batch, seq, vocab_size)."""
        pad_mask = get_pad_mask(x, self.pad_index).to(x.device)
        causal_mask = get_causal_mask(x).to(x.device)
        mask = pad_mask & causal_mask  # (batch, seq, seq), broadcast pad_mask по строкам

        h = self.token_embedding(x)
        h = self.decoder(h, mask)
        h = self.norm(h)
        logits = self.vocab_projection(h)
        return logits

    # ------------------------------------------------------------------ #
    # Авторегрессивная генерация
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        context_len: Optional[int] = None,
        temperature: float = 1.0,
        max_out_tokens: int = 200,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Генерирует продолжение текста по промпту.

        Ключевой момент (сдвиг контекста): на каждой итерации мы прогоняем
        через модель ПОСЛЕДНИЕ `context_len` токенов уже сгенерированной
        последовательности:
            Итерация 1: [A, B, C, D]      -> предсказываем E
            Итерация 2: [B, C, D, E]      -> предсказываем F
            Итерация 3: [C, D, E, F]      -> предсказываем G
        Это реализовано строкой `input_ids = generated[:, -context_len:]`.
        """
        self.eval()
        context_len = context_len or self.context_len

        bos_id = self.tokenizer.token_to_id('<s>')
        encoded = self.tokenizer.encode(prompt).ids
        if bos_id is not None:
            encoded = [bos_id] + encoded

        generated = torch.tensor([encoded], dtype=torch.long, device=self.device)
        input_ids = generated[:, -context_len:]

        for _ in range(max_out_tokens):
            outputs = self(input_ids)                      # (1, seq, vocab)
            next_token_logits = outputs[0, -1, :] / max(temperature, 1e-6)

            if top_k is not None:
                top_values, top_indices = torch.topk(next_token_logits, top_k)
                probs = torch.zeros_like(next_token_logits).scatter_(
                    0, top_indices, torch.softmax(top_values, dim=-1)
                )
            else:
                probs = torch.softmax(next_token_logits, dim=-1)

            next_token = torch.multinomial(probs, 1)  # (1,)
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)

            # Сдвигаем контекст на 1 токен влево для следующей итерации
            input_ids = generated[:, -context_len:]

            if next_token.item() == self.eos_token_id:
                break

        return self.tokenizer.decode(generated[0].tolist())

    # ------------------------------------------------------------------ #
    # Доп. задание: beam search
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def beam_search(
        self,
        prompt: str,
        beam_width: int = 5,
        max_out_tokens: int = 200,
        context_len: Optional[int] = None,
        length_penalty: float = 0.7,
    ) -> str:
        """
        Beam search: на каждом шаге держим `beam_width` лучших по суммарной
        log-вероятности гипотез вместо одной жадной/сэмплированной.
        Незавершённые (без EOS) гипотезы штрафуются length_penalty, чтобы
        не отдавать предпочтение просто более коротким продолжениям.
        """
        self.eval()
        context_len = context_len or self.context_len

        bos_id = self.tokenizer.token_to_id('<s>')
        encoded = self.tokenizer.encode(prompt).ids
        if bos_id is not None:
            encoded = [bos_id] + encoded

        # каждая гипотеза: (token_ids: List[int], log_prob: float, finished: bool)
        beams: List[Tuple[List[int], float, bool]] = [(encoded, 0.0, False)]

        # нормируем по длине (length_penalty), чтобы честно сравнивать гипотезы разной длины
        def score(c: Tuple[List[int], float, bool]) -> float:
            ids, lp, _ = c
            return lp / (len(ids) ** length_penalty)

        for _ in range(max_out_tokens):
            if all(finished for _, _, finished in beams):
                break

            candidates: List[Tuple[List[int], float, bool]] = []
            for token_ids, log_prob, finished in beams:
                if finished:
                    candidates.append((token_ids, log_prob, finished))
                    continue

                input_ids = torch.tensor([token_ids[-context_len:]], dtype=torch.long, device=self.device)
                logits = self(input_ids)[0, -1, :]
                log_probs = torch.log_softmax(logits, dim=-1)

                topk_log_probs, topk_ids = torch.topk(log_probs, beam_width)
                for lp, tid in zip(topk_log_probs.tolist(), topk_ids.tolist()):
                    new_ids = token_ids + [tid]
                    new_finished = tid == self.eos_token_id
                    candidates.append((new_ids, log_prob + lp, new_finished))

            candidates.sort(key=score, reverse=True)
            beams = candidates[:beam_width]

        best_ids, _, _ = max(beams, key=score)
        return self.tokenizer.decode(best_ids)

    # ------------------------------------------------------------------ #
    # Чекпоинты
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'tokenizer_json': self.tokenizer.to_str() if self.tokenizer is not None else None,
            'config': {
                'd_model': self.d_model,
                'num_heads': self.decoder.layers[0].attention.num_heads,
                'd_ff': self.decoder.layers[0].ffn.d_ff,
                'num_layers': len(self.decoder.layers),
                'vocab_size': self.vocab_size,
                'pad_index': self.pad_index,
                'bos_index': self.bos_index,
                'eos_index': self.eos_token_id,
                'context_len': self.context_len,
            },
        }
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, path)
        print(f'Checkpoint saved: {path}')

    @classmethod
    def load_from_checkpoint(cls, path: str, tokenizer: Optional[Tokenizer] = None,
                              device: str = 'cpu') -> 'GeneratorTransformer':
        checkpoint = torch.load(path, map_location=device)
        config = checkpoint['config']

        if tokenizer is None and checkpoint.get('tokenizer_json'):
            tokenizer = Tokenizer.from_str(checkpoint['tokenizer_json'])

        model = cls(
            d_model=config['d_model'],
            num_heads=config['num_heads'],
            d_ff=config['d_ff'],
            num_layers=config['num_layers'],
            vocab_size=config['vocab_size'],
            pad_index=config['pad_index'],
            bos_index=config['bos_index'],
            eos_index=config['eos_index'],
            dropout=0.0,
            context_len=config['context_len'],
            tokenizer=tokenizer,
            device=device,
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        return model
