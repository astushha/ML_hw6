"""
train_generator.py

Обучение GeneratorTransformer на своём текстовом корпусе.
Использует mixed precision training (autocast + GradScaler), как в уроке.
"""

import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from generator_transformer import GeneratorTransformer
from text_dataset import TextGenDataset, Collator


class GeneratorTrainer:
    def __init__(self, model: GeneratorTransformer, train_loader: DataLoader,
                 dataset: TextGenDataset, config: dict, device: str):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.dataset = dataset
        self.config = config
        self.device = device

        self.criterion = nn.CrossEntropyLoss(ignore_index=dataset.get_pad_token_id())
        self.optimizer = optim.Adam(model.parameters(), lr=config.get('learning_rate', 1e-4))

        self.save_dir = config.get('save_dir', 'checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)

        self.use_amp = device == 'cuda'
        self.scaler = GradScaler(enabled=self.use_amp)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for i, batch in enumerate(progress_bar):
            batch = batch.to(self.device)
            input_ids = batch[:, :-1]   # всё, кроме последнего токена
            targets = batch[:, 1:]      # сдвиг на 1 токен вправо — это и есть цель предсказания

            self.optimizer.zero_grad()

            with autocast(device_type='cuda' if self.use_amp else 'cpu',
                           dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(input_ids)
                loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f'{(total_loss / (i + 1)):.4f}'})

        return total_loss / (i + 1)

    def train(self) -> None:
        num_epochs = self.config.get('num_epochs', 3)
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch + 1}/{num_epochs}')
            avg_loss = self.train_epoch(epoch)
            print(f'Train loss: {avg_loss:.4f}')

            self.model.save_checkpoint(os.path.join(self.save_dir, f'epoch_{epoch + 1}.pt'))

            # быстрый качественный "смоук-тест" генерации после каждой эпохи
            sample = self.model.generate('Однажды', max_out_tokens=40, temperature=0.8)
            print(f'Пример генерации: {sample}')

        self.model.save_checkpoint(os.path.join(self.save_dir, 'final.pt'))


def main():
    config = {
        'corpus_paths': ['corpus.txt'],   # <- укажите свои файлы / папку с текстом
        'batch_size': 1,                  # экономия памяти, как рекомендовано в задании
        'max_length': 192,                # размер контекста
        'vocab_size': 8000,               # только для своего BPE-токенизатора
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 6,
        'd_ff': 1024,
        'dropout': 0.1,
        'learning_rate': 1e-4,
        'num_epochs': 8,
        'save_dir': 'checkpoints',
        'mistral_tokenizer_path': None,   # укажите путь к mistral_tokenizer.json, если хотите Вариант 1
    }

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    tokenizer = None
    if config['mistral_tokenizer_path']:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(config['mistral_tokenizer_path'])

    dataset = TextGenDataset(
        text_paths=config['corpus_paths'],
        max_length=config['max_length'],
        tokenizer=tokenizer,
        vocab_size=config['vocab_size'],
    )

    train_loader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=Collator(dataset.get_pad_token_id()),
    )

    model = GeneratorTransformer(
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        num_layers=config['num_layers'],
        vocab_size=dataset.get_vocab_size(),
        pad_index=dataset.pad_id,
        bos_index=dataset.bos_id,
        eos_index=dataset.eos_id,
        dropout=config['dropout'],
        context_len=config['max_length'],
        tokenizer=dataset.tokenizer,
        device=device,
    )
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    trainer = GeneratorTrainer(model, train_loader, dataset, config, device)
    trainer.train()


if __name__ == '__main__':
    main()
