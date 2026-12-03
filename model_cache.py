import os


def _huggingface_hub_cache_dir():
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return os.path.join(os.path.abspath(hf_home), "hub")

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return os.path.join(os.path.abspath(xdg_cache), "huggingface", "hub")

    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def resolve_model_source(model_name, cache_dir, local_files_only=False):
    """Resolve a Hugging Face model id to a local snapshot when available."""
    if os.path.isdir(model_name):
        return os.path.abspath(model_name)

    project_cache_dir = os.path.abspath(cache_dir)
    cache_dirs = [project_cache_dir, _huggingface_hub_cache_dir()]

    for current_cache_dir in cache_dirs:
        repository_dir = os.path.join(
            current_cache_dir, f"models--{model_name.replace('/', '--')}"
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
                name for name in os.listdir(snapshots_dir)
                if name not in revisions
            ]
            snapshots.sort(
                key=lambda name: os.path.getmtime(
                    os.path.join(snapshots_dir, name)
                ),
                reverse=True
            )
            revisions.extend(snapshots)

        for revision in revisions:
            snapshot_path = os.path.join(snapshots_dir, revision)
            if os.path.isfile(os.path.join(snapshot_path, "config.json")):
                return snapshot_path

    if local_files_only:
        raise FileNotFoundError(
            f"Модель {model_name} не найдена в локальном кэше. "
            f"Проверены каталоги: {project_cache_dir}; "
            f"{_huggingface_hub_cache_dir()}. "
            "Скачайте модель заранее или подготовьте локальный каталог модели."
        )
    return model_name
