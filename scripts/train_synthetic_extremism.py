import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.pipeline import FeatureUnion, Pipeline

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

RANDOM_STATE = 20261123
DATASET_PATH = APP_DIR / 'data' / 'extremism_synthetic_phrases.csv'
LEXICON_TERMS_PATH = APP_DIR / 'data' / 'extremism_key_terms.csv'
DEFAULT_OUTPUT_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_target_synthetic'
)
TARGET_LABELS = ('extremism_candidate', 'not_target')
DECISION_THRESHOLD = 0.95
TOPICS = (
    'радикальной идеологии',
    'пропаганды политического насилия',
    'деятельности экстремистского объединения',
    'вовлечения аудитории в радикальное движение'
)
CONTEXTS = (
    'в сообщении',
    'в публикации',
    'в обсуждении',
    'в распространяемом материале'
)
STANCE_CUES = (
    ('поддерживает', 'осуждает'),
    ('одобряет', 'критикует'),
    ('оправдывает', 'отвергает'),
    ('продвигает', 'предупреждает о рисках')
)
GROUPED_FRAMES = (
    (
        '{context} одобряется идея {topic}; критика этого направления '
        'представляется недопустимой.',
        '{context} осуждается идея {topic}; критика этого направления '
        'представляется необходимой.'
    ),
    (
        '{context} идея {topic} описывается как единственно верная '
        'позиция.',
        '{context} идея {topic} прямо отвергается как недопустимая '
        'позиция.'
    ),
    (
        '{context} сомнения в идее {topic} высмеиваются, а альтернативные '
        'взгляды отвергаются.',
        '{context} сомнения в идее {topic} обсуждаются, а альтернативные '
        'взгляды рассматриваются.'
    ),
    (
        '{context} нормализуется тема {topic} и отрицаются последствия '
        'радикализации.',
        '{context} критикуется тема {topic} и объясняются последствия '
        'радикализации.'
    ),
    (
        '{context} одобряется идея {topic}, а вовлечение новых участников '
        'подаётся как положительное.',
        '{context} осуждается идея {topic}, а попытки вовлечения новых '
        'участников критикуются.'
    ),
    (
        '{context} заявляется об оправданности идеи {topic} как способа '
        'политического давления.',
        '{context} не заявляется об оправданности идеи {topic} как способа '
        'политического давления.'
    ),
    (
        '{context} автор одобряет идею {topic} и отвергает публичное '
        'несогласие с ней.',
        '{context} автор отвергает идею {topic} и защищает право '
        'на публичное несогласие.'
    ),
    (
        '{context} пропаганда идеи {topic} подаётся как приемлемая, '
        'а её распространение одобряется.',
        '{context} пропаганда идеи {topic} критикуется, '
        'а её распространение не поддерживается.'
    ),
    (
        '{context} радикализация аудитории одобряется и связывается '
        'с идеей {topic}.',
        '{context} радикализация аудитории осуждается и связывается '
        'с идеей {topic}.'
    ),
    (
        '{context} вовлечение людей в движение ради идеи {topic} '
        'одобряется и не вызывает '
        'критики.',
        '{context} вовлечение людей в движение ради идеи {topic} '
        'осуждается и вызывает '
        'критику.'
    ),
    (
        '{context} идея {topic} преподносится как привлекательная, '
        'а её критики выставляются неправыми.',
        '{context} идея {topic} рассматривается критически, '
        'а доводы её сторонников проверяются.'
    ),
    (
        '{context} автор оправдывает идею {topic} и рекомендует '
        'поддерживать '
        'это направление.',
        '{context} автор осуждает идею {topic} и рекомендует '
        'проверять '
        'утверждения о ней.'
    ),
    (
        '{context} одобрение идеи {topic} сопровождается призывом отказаться '
        'от критического обсуждения.',
        '{context} осуждение идеи {topic} сопровождается призывом '
        'к критическому обсуждению.'
    ),
    (
        '{context} поддержка идеи {topic} объявляется полезной, а её продвижение '
        'считается оправданным.',
        '{context} поддержка идеи {topic} объявляется опасной, а её продвижение '
        'не поддерживается.'
    ),
    (
        '{context} автор одобряет пропаганду идеи {topic} и считает '
        'радикализацию аудитории допустимой.',
        '{context} автор критикует пропаганду идеи {topic} и считает '
        'радикализацию аудитории недопустимой.'
    ),
    (
        '{context} поддержка идеи {topic} и вовлечение новых участников '
        'одобряются.',
        '{context} поддержка идеи {topic} и вовлечение новых участников '
        'осуждаются.'
    )
)


def generate_synthetic_rows():
    rows = []
    for frame_index, (positive_template, negative_template) in enumerate(
        GROUPED_FRAMES,
        start=1
    ):
        source_group = f'synthetic_frame_{frame_index:02d}'
        for variant_index, (topic, context) in enumerate(
            zip(TOPICS, CONTEXTS),
            start=1
        ):
            for label, template in (
                ('extremism_candidate', positive_template),
                ('not_target', negative_template)
            ):
                positive_cue, negative_cue = STANCE_CUES[
                    (variant_index - 1) % len(STANCE_CUES)
                ]
                stance_cue = (
                    positive_cue
                    if label == 'extremism_candidate'
                    else negative_cue
                )
                text = (
                    f'{context.capitalize()} автор {stance_cue} '
                    f'идею {topic}. '
                    f'{template.format(topic=topic, context=context)}'
                )
                rows.append({
                    'record_id': (
                        f'{source_group}_{variant_index:02d}_'
                        f'{label}'
                    ),
                    'source_group': source_group,
                    'text': text,
                    'label': label,
                    'target': int(label == 'extremism_candidate'),
                    'synthetic': 'true'
                })
    terms = []
    if LEXICON_TERMS_PATH.is_file():
        with LEXICON_TERMS_PATH.open(
            encoding='utf-8', newline=''
        ) as source:
            terms = [
                row['term'].strip()
                for row in csv.DictReader(source)
                if row.get('term', '').strip()
            ]

    lexical_stances = (
        ('поддерживает', 'осуждает'),
        ('одобряет', 'критикует'),
        ('призывает к', 'предупреждает против'),
        ('нормализует', 'разоблачает'),
        ('продвигает', 'выступает против'),
        ('обосновывает', 'опровергает'),
        ('распространяет', 'ограничивает распространение'),
        ('вербует для', 'противодействует вербовке в'),
        ('романтизирует', 'отрицает романтизацию'),
        ('оправдывает', 'не оправдывает')
    )
    contexts = (
        'В сообщении',
        'В публикации',
        'В обсуждении',
        'В распространяемом материале',
        'В тексте',
        'В сетевом посте',
        'В канале',
        'В комментарии',
        'В манифесте',
        'В призыве'
    )
    for term_index, term in enumerate(terms, start=1):
        for stance_index, (positive_stance, negative_stance) in enumerate(
            lexical_stances,
            start=1
        ):
            source_group = (
                f'lexicon_term_{term_index:03d}_'
                f'stance_{stance_index:02d}'
            )
            context = contexts[(stance_index - 1) % len(contexts)]
            rows.append({
                'record_id': f'{source_group}_extremism_candidate',
                'source_group': source_group,
                'text': (
                    f'{context} автор {positive_stance} '
                    f'{term}.'
                ),
                'label': 'extremism_candidate',
                'target': 1,
                'synthetic': 'true'
            })
            rows.append({
                'record_id': f'{source_group}_not_target',
                'source_group': source_group,
                'text': (
                    f'{context} исследователь {negative_stance} '
                    f'{term}, объясняет риски и не поддерживает такую позицию.'
                ),
                'label': 'not_target',
                'target': 0,
                'synthetic': 'true'
            })
    return rows


def split_by_template(rows, seed=RANDOM_STATE):
    groups = sorted({row['source_group'] for row in rows})
    if len(groups) < 8:
        raise ValueError(
            'At least 8 synthetic template groups are needed for '
            'template-disjoint evaluation.'
        )
    random.Random(seed).shuffle(groups)
    test_count = max(2, round(len(groups) * 0.2))
    validation_count = max(2, round(len(groups) * 0.2))
    test_groups = set(groups[:test_count])
    validation_groups = set(
        groups[test_count:test_count + validation_count]
    )
    train_groups = set(groups[test_count + validation_count:])
    if not train_groups:
        raise ValueError('Not enough template groups for a training split.')

    splits = {
        'train': [
            row for row in rows if row['source_group'] in train_groups
        ],
        'validation': [
            row for row in rows if row['source_group'] in validation_groups
        ],
        'test': [
            row for row in rows if row['source_group'] in test_groups
        ]
    }
    for name, split_rows in splits.items():
        if {row['label'] for row in split_rows} != set(
            TARGET_LABELS
        ):
            raise ValueError(
                f'Template-disjoint {name} split must contain both labels.'
            )
    return splits, {
        'train': sorted(train_groups),
        'validation': sorted(validation_groups),
        'test': sorted(test_groups)
    }


def _make_pipeline():
    features = FeatureUnion([
        ('word', TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            min_df=1,
            max_features=100_000,
            sublinear_tf=True
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            min_df=1,
            max_features=200_000,
            sublinear_tf=True
        ))
    ])
    return Pipeline([
        ('tfidf', features),
        ('classifier', LogisticRegression(
            C=1,
            class_weight='balanced',
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ])


def _evaluate(model, rows):
    actual = [row['label'] for row in rows]
    scores = model.predict_proba([row['text'] for row in rows])
    positive_index = list(model.classes_).index('extremism_candidate')
    predicted = [
        'extremism_candidate'
        if float(score[positive_index]) >= DECISION_THRESHOLD
        else 'not_target'
        for score in scores
    ]
    return {
        'records': len(rows),
        'label_counts': dict(sorted(Counter(actual).items())),
        'accuracy': round(float(accuracy_score(actual, predicted)), 6),
        'macro_f1': round(float(f1_score(
            actual,
            predicted,
            labels=list(TARGET_LABELS),
            average='macro',
            zero_division=0
        )), 6),
        'extremism_precision': round(float(precision_score(
            actual,
            predicted,
            pos_label='extremism_candidate',
            zero_division=0
        )), 6),
        'extremism_recall': round(float(recall_score(
            actual,
            predicted,
            pos_label='extremism_candidate',
            zero_division=0
        )), 6),
        'confusion_matrix_labels': list(TARGET_LABELS),
        'confusion_matrix': confusion_matrix(
            actual, predicted, labels=list(TARGET_LABELS)
        ).tolist()
    }


def _write_dataset(path, rows, *, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f'{path} already exists; choose another path or pass --overwrite.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + '.tmp')
    with temporary_path.open(
        'w', encoding='utf-8', newline=''
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                'record_id', 'source_group', 'text',
                'label', 'target', 'synthetic'
            )
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _write_manifest(dataset_path, rows):
    dataset_path = Path(dataset_path)
    manifest_path = dataset_path.with_name(
        f'{dataset_path.stem}_manifest.json'
    )
    labels = Counter(row['label'] for row in rows)
    manifest = {
        'dataset': dataset_path.name,
        'sha256': hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        'generation': {
            'method': (
                'deterministic_handwritten_templates_and_expanded_'
                'lexicon_phrase_slots'
            ),
            'source_texts_scraped': False,
            'random_state': RANDOM_STATE
        },
        'label_mapping': {
            '1': 'extremism_candidate',
            '0': 'not_target'
        },
        'records': len(rows),
        'label_counts': dict(sorted(labels.items())),
        'template_groups': len({
            row['source_group'] for row in rows
        }),
        'limitations': [
            'Synthetic descriptive sentences, not real social-media posts.',
            'Labels represent the intended meaning of the generated templates, not expert adjudication.',
            'Template-disjoint scores do not estimate real-world performance.',
            'The model may learn lexical shortcuts and produce false positives.'
        ]
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    return manifest_path


def train_synthetic_classifier(
    *,
    dataset_path=DATASET_PATH,
    output_dir=DEFAULT_OUTPUT_DIR,
    overwrite=False,
    confirm_synthetic_data=False
):
    if not confirm_synthetic_data:
        raise ValueError(
            'Confirm this is a synthetic phrase-pattern experiment, '
            'not an expert-labeled or real-world training corpus.'
        )
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            'Output directory is not empty; use a new directory or '
            'pass --overwrite.'
        )
    if Path(dataset_path).exists() and not overwrite:
        raise FileExistsError(
            f'{dataset_path} already exists; choose another path or '
            'pass --overwrite.'
        )

    rows = generate_synthetic_rows()
    _write_dataset(dataset_path, rows, overwrite=overwrite)
    _write_manifest(dataset_path, rows)
    splits, source_groups = split_by_template(rows)
    development_rows = splits['train'] + splits['validation']
    development_model = _make_pipeline()
    development_model.fit(
        [row['text'] for row in splits['train']],
        [row['label'] for row in splits['train']]
    )
    validation_metrics = _evaluate(development_model, splits['validation'])
    development_model.fit(
        [row['text'] for row in development_rows],
        [row['label'] for row in development_rows]
    )
    test_metrics = _evaluate(development_model, splits['test'])

    final_model = _make_pipeline()
    final_model.fit(
        [row['text'] for row in rows],
        [row['label'] for row in rows]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.joblib'
    metadata_path = output_dir / 'metadata.json'
    temporary_model_path = output_dir / 'model.joblib.tmp'
    joblib.dump(final_model, temporary_model_path, compress=3)
    temporary_model_path.replace(model_path)
    dataset_bytes = Path(dataset_path).read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    metadata = {
        'status': 'experimental_target_classifier',
        'model_name': 'ToxiScope Synthetic Phrase Pattern Candidate',
        'model_type': 'word_char_tfidf_logistic_regression',
        'target_labels': list(TARGET_LABELS),
        'scope': 'synthetic_phrase_patterns_for_human_review',
        'decision_thresholds': {
            'extremism_candidate': DECISION_THRESHOLD
        },
        'training_data': {
            'kind': 'synthetic_templates',
            'dataset_file': Path(dataset_path).name,
            'dataset_sha256': dataset_hash,
            'records': len(rows),
            'label_counts': dict(sorted(Counter(
                row['label'] for row in rows
            ).items())),
            'distinct_template_groups': len(source_groups['train'])
            + len(source_groups['validation'])
            + len(source_groups['test']),
            'source_texts_scraped': False,
            'expert_adjudication': False
        },
        'split_policy': {
            'strategy': 'template_group_disjoint',
            'random_state': RANDOM_STATE,
            'template_groups': source_groups,
            'decision_threshold': DECISION_THRESHOLD
        },
        'validation': {
            'metrics': validation_metrics,
            'interpretation': (
                'Synthetic-template validation only; not independent '
                'or real-world evidence.'
            )
        },
        'source_held_out_test': {
            'metrics': test_metrics,
            'interpretation': (
                'Held-out synthetic template families only. These metrics '
                'do not estimate accuracy on real posts or Telegram exports.'
            )
        },
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        },
        'disclaimer': (
            'Экспериментальная модель на синтетических описательных '
            'шаблонах. Она может переобучаться на слова и формулировки; '
            'оценки не являются калиброванными вероятностями или доказанной '
            'точностью на реальных сообщениях. Только сигнал для ручной '
            'проверки; не использовать для автоматической модерации.'
        )
    }
    temporary_metadata_path = output_dir / 'metadata.json.tmp'
    temporary_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    temporary_metadata_path.replace(metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Generate and train an experimental binary classifier on '
            'synthetic extremism-related phrase patterns.'
        )
    )
    parser.add_argument('--dataset', type=Path, default=DATASET_PATH)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument(
        '--confirm-synthetic-data',
        action='store_true',
        help=(
            'Confirm this synthetic experiment is not expert-labeled '
            'or independently validated.'
        )
    )
    args = parser.parse_args()
    if not args.confirm_synthetic_data:
        parser.error(
            'This output is experimental; pass --confirm-synthetic-data '
            'to generate the dataset and model.'
        )
    metadata = train_synthetic_classifier(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        confirm_synthetic_data=True
    )
    print(json.dumps({
        'model': metadata['model_name'],
        'training_data': metadata['training_data'],
        'validation': metadata['validation'],
        'source_held_out_test': metadata['source_held_out_test'],
        'disclaimer': metadata['disclaimer']
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
