from transformers import AutoConfig, AutoModelForSequenceClassification


def sequence_classification_class(config):
    if config.model_type == 'modernbert':
        from transformers.models.modernbert import ModernBertForSequenceClassification

        return ModernBertForSequenceClassification
    return AutoModelForSequenceClassification


def load_sequence_classification_model(model_name_or_path, **kwargs):
    local_files_only = kwargs.pop('local_files_only', False)
    cache_dir = kwargs.get('cache_dir')
    config = AutoConfig.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only
    )
    for name in ('num_labels', 'problem_type', 'id2label', 'label2id'):
        if name in kwargs:
            setattr(config, name, kwargs.pop(name))
    model_class = sequence_classification_class(config)
    return model_class.from_pretrained(
        model_name_or_path,
        config=config,
        local_files_only=local_files_only,
        **kwargs
    )
