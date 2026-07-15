"""
chat.py

Простой чат-интерфейс для проверки обученной модели (как в задании).
Запуск: python chat.py --checkpoint checkpoints/final.pt
"""

import argparse

import torch
from tokenizers import Tokenizer

from generator_transformer import GeneratorTransformer


def chat(checkpoint_path: str, tokenizer_path: str = None, beam: bool = False) -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tokenizer = Tokenizer.from_file(tokenizer_path) if tokenizer_path else None
    model = GeneratorTransformer.load_from_checkpoint(checkpoint_path, tokenizer=tokenizer, device=device)
    model.eval()

    print("Чат готов. Напишите 'quit' для выхода.")
    while True:
        user_input = input('Вы: ')
        if user_input.lower() == 'quit':
            break

        if beam:
            response = model.beam_search(user_input, beam_width=5, max_out_tokens=80)
        else:
            response = model.generate(user_input, max_out_tokens=80, temperature=0.8, top_k=50)
        print(f'Бот: {response}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/final.pt')
    parser.add_argument('--tokenizer', type=str, default=None,
                         help='Путь к сохранённому токенизатору (если не встроен в чекпоинт)')
    parser.add_argument('--beam', action='store_true', help='Использовать beam search вместо сэмплирования')
    args = parser.parse_args()

    chat(args.checkpoint, args.tokenizer, args.beam)
