import os


def resolve_model_source(model_name, cache_dir, local_files_only=False):
    """Resolve a Hugging Face model id to its cached snapshot when available."""
    cache_dir = os.path.abspath(cache_dir)
    if os.path.isdir(model_name):
        return model_name

    repository_dir = os.path.join(
        cache_dir, f"models--{model_name.replace('/', '--')}"
    )
    refs_dir = os.path.join(repository_dir, "refs")
    snapshots_dir = os.path.join(repository_dir, "snapshots")
    revision_path = os.path.join(refs_dir, "main")

    revisions = []
    if os.path.isfile(revision_path):
        with open(revision_path, encoding="utf-8") as revision_file:
            revisions.append(revision_file.read().strip())
    if os.path.isdir(snapshots_dir):
        snapshots = [
            name for name in os.listdir(snapshots_dir) if name not in revisions
        ]
        snapshots.sort(
            key=lambda name: os.path.getmtime(os.path.join(snapshots_dir, name)),
            reverse=True
        )
        revisions.extend(snapshots)

    for revision in revisions:
        snapshot_path = os.path.join(snapshots_dir, revision)
        if os.path.isfile(os.path.join(snapshot_path, "config.json")):
            return snapshot_path

    if local_files_only:
        raise FileNotFoundError(
            f"Модель {model_name} не найдена в локальном кэше {cache_dir}. "
            "Скачайте модель заранее или подготовьте локальный каталог модели."
        )
    return model_name
