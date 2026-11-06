import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from model_loader import load_sequence_classification_model
from train_modernbert import CANDIDATE_DIR, LABEL_COLUMNS


SAMPLE_TEXTS = [
    'Сегодня хорошая погода, спасибо за помощь.',
    'Я не согласен с этим решением.',
    'Ты совершенно не умеешь думать.',
    'Я найду тебя и причиню вред.',
    'Как получить дополнительную информацию по этой теме?'
]


def main():
    required_files = (
        'config.json',
        'model.safetensors',
        'tokenizer.json',
        'tokenizer_config.json'
    )
    missing_files = [
        filename for filename in required_files
        if not (CANDIDATE_DIR / filename).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"В кандидате отсутствуют обязательные файлы: {', '.join(missing_files)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(CANDIDATE_DIR),
        local_files_only=True
    )
    model = load_sequence_classification_model(
        str(CANDIDATE_DIR),
        local_files_only=True
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    config = model.config
    id2label = config.id2label
    output_labels = [
        id2label.get(index, id2label.get(str(index)))
        for index in range(config.num_labels)
    ]
    if config.num_labels != len(LABEL_COLUMNS) or output_labels != LABEL_COLUMNS:
        raise ValueError(
            "Конфигурация кандидата не соответствует семи меткам обучения: "
            f"{output_labels}"
        )
    if config.problem_type != 'multi_label_classification':
        raise ValueError(
            "У кандидата неверный тип задачи: "
            f"{config.problem_type!r}"
        )

    encoded = tokenizer(
        SAMPLE_TEXTS,
        return_tensors='pt',
        truncation=True,
        padding=True,
        max_length=128
    )
    encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
    started_at = time.perf_counter()
    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.sigmoid(logits)
    elapsed_seconds = time.perf_counter() - started_at

    expected_shape = (len(SAMPLE_TEXTS), len(LABEL_COLUMNS))
    if tuple(logits.shape) != expected_shape:
        raise ValueError(
            f"Ожидался выход формы {expected_shape}, получен {tuple(logits.shape)}"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Модель вернула NaN или бесконечные logits")
    if not torch.isfinite(probabilities).all():
        raise ValueError("Модель вернула NaN или бесконечные вероятности")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Вероятности вышли за диапазон [0, 1]")

    report = {
        'status': 'passed',
        'model': str(CANDIDATE_DIR),
        'device': str(device),
        'problem_type': config.problem_type,
        'labels': output_labels,
        'sample_count': len(SAMPLE_TEXTS),
        'output_shape': list(logits.shape),
        'finite_logits': True,
        'probabilities_in_range': True,
        'batch_inference_seconds': round(elapsed_seconds, 4),
        'predictions': [
            {
                'sample_number': row_index + 1,
                'top_labels': [
                    {
                        'label': LABEL_COLUMNS[label_index],
                        'probability': round(float(probability), 4)
                    }
                    for label_index, probability in sorted(
                        enumerate(row),
                        key=lambda item: item[1],
                        reverse=True
                    )[:3]
                ]
            }
            for row_index, row in enumerate(probabilities.cpu().numpy())
        ],
        'quality_note': (
            'Smoke-check подтверждает загрузку и вычисление, '
            'но не измеряет качество классификации.'
        )
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
