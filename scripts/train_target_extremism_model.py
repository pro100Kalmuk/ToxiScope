import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import SVC

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from scripts.validate_target_annotations import (
    ALLOWED_LABELS,
    validate_target_annotations
)
from extremism_target import TARGET_LABELS
from extremism_pilot import normalized_text_hash


RANDOM_STATE = 20261120
DEFAULT_OUTPUT_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_target'
)


def read_target_rows(path):
    validation = validate_target_annotations(path)
    with Path(path).open('r', encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row['record_id'] = row['record_id'].strip()
        row['source_group'] = row['source_group'].strip()
        row['text'] = row['text'].strip()
        row['adjudicated_label'] = row['adjudicated_label'].strip()
        if row['adjudicated_label'] not in ALLOWED_LABELS:
            raise ValueError('Target annotation contains an unknown label.')
    trainable_rows = [
        row for row in rows
        if row['adjudicated_label'] in TARGET_LABELS
    ]
    if not trainable_rows:
        raise ValueError(
            'No adjudicated target-class examples are available; '
            'uncertain rows are excluded from model training.'
        )
    return trainable_rows, len(rows) - len(trainable_rows), validation


def split_by_source(rows, seed=RANDOM_STATE):
    labels = [row['adjudicated_label'] for row in rows]
    groups = [row['source_group'].casefold() for row in rows]
    unique_groups = set(groups)
    if len(unique_groups) < 8:
        raise ValueError(
            'At least 8 distinct source groups are required to create '
            'source-disjoint train, validation, and test splits with at '
            'least 2 groups in each split.'
        )

    required_labels = set(TARGET_LABELS)
    outer_splitter = GroupShuffleSplit(
        n_splits=200,
        test_size=0.2,
        random_state=seed
    )
    for attempt, (train_validation_indices, test_indices) in enumerate(
        outer_splitter.split(rows, labels, groups)
    ):
        train_validation_groups = {
            groups[index] for index in train_validation_indices
        }
        test_groups = {groups[index] for index in test_indices}
        if len(test_groups) < 2:
            continue

        local_rows = [rows[index] for index in train_validation_indices]
        local_labels = [labels[index] for index in train_validation_indices]
        local_groups = [
            groups[index] for index in train_validation_indices
        ]
        inner_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=seed + attempt + 1
        )
        train_local_indices, validation_local_indices = next(
            inner_splitter.split(local_rows, local_labels, local_groups)
        )
        train_groups = {
            local_groups[index] for index in train_local_indices
        }
        validation_groups = {
            local_groups[index] for index in validation_local_indices
        }
        if min(
            len(train_groups),
            len(validation_groups),
            len(test_groups)
        ) < 2:
            continue

        train_indices = [
            train_validation_indices[index]
            for index in train_local_indices
        ]
        validation_indices = [
            train_validation_indices[index]
            for index in validation_local_indices
        ]
        split_labels = (
            {labels[index] for index in train_indices},
            {labels[index] for index in validation_indices},
            {labels[index] for index in test_indices}
        )
        if all(label_set == required_labels for label_set in split_labels):
            if (
                train_groups.isdisjoint(validation_groups)
                and train_groups.isdisjoint(test_groups)
                and validation_groups.isdisjoint(test_groups)
                and train_validation_groups
                == train_groups | validation_groups
            ):
                return {
                    'train': train_indices,
                    'validation': validation_indices,
                    'test': list(test_indices),
                    'source_groups': {
                        'train': sorted(train_groups),
                        'validation': sorted(validation_groups),
                        'test': sorted(test_groups)
                    }
                }
    raise ValueError(
        'Could not create source-disjoint splits containing all three '
        'target labels in train, validation, and test. Add authorized '
        'examples across more independent source groups.'
    )


def _word_features():
    return TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True
    )


def _char_features():
    return TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(3, 5),
        min_df=2,
        max_features=200_000,
        sublinear_tf=True
    )


def make_candidate(name):
    if name == 'word_svm_c1':
        features = _word_features()
        classifier = SVC(
            C=1,
            kernel='linear',
            class_weight='balanced',
            probability=True,
            random_state=RANDOM_STATE
        )
    elif name == 'char_wb_svm_c5':
        features = _char_features()
        classifier = SVC(
            C=5,
            kernel='linear',
            class_weight='balanced',
            probability=True,
            random_state=RANDOM_STATE
        )
    elif name == 'word_char_svm_c5':
        features = FeatureUnion([
            ('word', _word_features()),
            ('char', _char_features())
        ])
        classifier = SVC(
            C=5,
            kernel='linear',
            class_weight='balanced',
            probability=True,
            random_state=RANDOM_STATE
        )
    elif name == 'word_logistic':
        features = _word_features()
        classifier = LogisticRegression(
            C=1,
            class_weight='balanced',
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    else:
        raise ValueError(f'Unknown target model candidate: {name}')
    return Pipeline([
        ('tfidf', features),
        ('classifier', classifier)
    ])


def _evaluate_model(model, rows):
    texts = [row['text'] for row in rows]
    y_true = [row['adjudicated_label'] for row in rows]
    y_pred = model.predict(texts)
    probabilities = model.predict_proba(texts)
    classes = list(model.classes_)
    predicted_scores = [
        float(probability[list(classes).index(prediction)])
        for probability, prediction in zip(probabilities, y_pred)
    ]
    confusion = confusion_matrix(
        y_true,
        y_pred,
        labels=list(TARGET_LABELS)
    )
    errors = [
        {
            'record_id': row['record_id'],
            'source_group': row['source_group'],
            'adjudicated_label': truth,
            'predicted_label': prediction,
            'predicted_class_score': round(score, 6)
        }
        for row, truth, prediction, score in zip(
            rows, y_true, y_pred, predicted_scores
        )
        if truth != prediction
    ]
    return {
        'records': len(rows),
        'label_counts': dict(sorted(Counter(y_true).items())),
        'accuracy': round(float(accuracy_score(y_true, y_pred)), 6),
        'macro_f1': round(float(f1_score(
            y_true,
            y_pred,
            labels=list(TARGET_LABELS),
            average='macro',
            zero_division=0
        )), 6),
        'confusion_matrix_labels': list(TARGET_LABELS),
        'confusion_matrix': confusion.tolist(),
        'classification_report': classification_report(
            y_true,
            y_pred,
            labels=list(TARGET_LABELS),
            output_dict=True,
            zero_division=0
        ),
        'errors_without_text': errors
    }


def train_target_classifier(
    csv_path,
    output_dir=DEFAULT_OUTPUT_DIR,
    confirm_approved_taxonomy=False,
    confirm_authorized_data=False
):
    if not confirm_approved_taxonomy:
        raise ValueError(
            'Supervisor-approved target criteria must be confirmed before '
            'training.'
        )
    if not confirm_authorized_data:
        raise ValueError(
            'Authorized collection, reuse basis, and anonymization must be '
            'confirmed before training.'
        )

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            'Output directory is not empty. Use a new directory so a '
            'source-held-out test report is not silently replaced or reused.'
        )
    rows, uncertain_count, source_validation = read_target_rows(csv_path)
    splits = split_by_source(rows)
    train_rows = [rows[index] for index in splits['train']]
    validation_rows = [rows[index] for index in splits['validation']]
    test_rows = [rows[index] for index in splits['test']]

    candidate_names = (
        'word_svm_c1',
        'char_wb_svm_c5',
        'word_char_svm_c5',
        'word_logistic'
    )
    validation_results = {}
    best_candidate = None
    best_validation_macro_f1 = -1.0
    for candidate_name in candidate_names:
        candidate = make_candidate(candidate_name)
        candidate.fit(
            [row['text'] for row in train_rows],
            [row['adjudicated_label'] for row in train_rows]
        )
        result = _evaluate_model(candidate, validation_rows)
        validation_results[candidate_name] = result
        if result['macro_f1'] > best_validation_macro_f1:
            best_candidate = candidate_name
            best_validation_macro_f1 = result['macro_f1']

    final_model = make_candidate(best_candidate)
    development_rows = train_rows + validation_rows
    final_model.fit(
        [row['text'] for row in development_rows],
        [row['adjudicated_label'] for row in development_rows]
    )
    test_metrics = _evaluate_model(final_model, test_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.joblib'
    metadata_path = output_dir / 'metadata.json'
    joblib.dump(final_model, model_path)

    source_bytes = Path(csv_path).read_bytes()
    metadata = {
        'status': 'experimental_target_classifier',
        'model_name': 'ToxiScope Target Extremism Review Classifier',
        'model_type': best_candidate,
        'target_labels': list(TARGET_LABELS),
        'excluded_uncertain_records': uncertain_count,
        'data_provenance': {
            'csv_sha256': hashlib.sha256(source_bytes).hexdigest(),
            'records_validated': source_validation['records'],
            'source_groups': source_validation['distinct_source_groups'],
            'rights_and_expertise_verified_by_script': False
        },
        'split_policy': {
            'strategy': 'source_disjoint_group_shuffle_split',
            'random_state': RANDOM_STATE,
            'source_groups': splits['source_groups'],
            'train_records': len(train_rows),
            'validation_records': len(validation_rows),
            'test_records': len(test_rows)
        },
        'validation': {
            'candidate_metrics': validation_results,
            'selection_metric': 'macro_f1',
            'selected_candidate': best_candidate,
            'test_used_for_selection': False
        },
        'source_held_out_test': {
            'metrics': test_metrics,
            'interpretation': (
                'One source-disjoint evaluation on expert-adjudicated rows. '
                'It is only as valid as the approved rubric, permissions, '
                'annotation quality, and source-group metadata.'
            )
        },
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        }
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Train and source-holdout evaluate a target-specific classifier '
            'from an approved, expert-adjudicated annotation CSV.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR
    )
    parser.add_argument(
        '--confirm-approved-taxonomy',
        action='store_true',
        help='Confirm the supervisor approved the target label definitions.'
    )
    parser.add_argument(
        '--confirm-authorized-data',
        action='store_true',
        help='Confirm data reuse permission and anonymization were reviewed.'
    )
    args = parser.parse_args()
    if not args.confirm_approved_taxonomy:
        parser.error(
            'Do not train until supervisor-approved target criteria are available.'
        )
    if not args.confirm_authorized_data:
        parser.error(
            'Do not train until source permission and anonymization are reviewed.'
        )
    metadata = train_target_classifier(
        args.csv_path,
        args.output_dir,
        confirm_approved_taxonomy=args.confirm_approved_taxonomy,
        confirm_authorized_data=args.confirm_authorized_data
    )
    print(json.dumps({
        'status': metadata['status'],
        'model_type': metadata['model_type'],
        'train_validation_test': metadata['split_policy'],
        'source_held_out_test': metadata['source_held_out_test'],
        'notice': (
            'Review this report before any integration. The classifier is '
            'not a legal determination or an automatic moderation action.'
        )
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
