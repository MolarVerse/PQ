"""Converts a MACE model for mace_mode = ultrafast; PQ calls export() on the first step.

The result is kept per model file, elements and Symmetrix version in
$XDG_CACHE_HOME/pq/symmetrix (default ~/.cache/pq/symmetrix).
"""

import contextlib
import hashlib
import io
import json
import os
import warnings
from pathlib import Path


def _checkpoint(foundations_models, model_type, model):
    if Path(model).is_file():
        return Path(model)
    if model_type == "mace_off":
        foundations_models.mace_off(model=model, device="cpu", return_raw_model=True)
        url = foundations_models.mace_off_urls[model].split("?")[0]
        return Path(foundations_models.get_cache_dir()) / Path(url).name
    return Path(foundations_models.download_mace_mp_checkpoint(model))


def export(model_type, model, atomic_numbers, version):
    # torch and mace warn a lot on import; errors still raise
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        from mace.calculators import foundations_models
        from symmetrix_extract_mace_data import extract_mace_data

        checkpoint = _checkpoint(foundations_models, model_type, model)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12]
        elements = "-".join(str(number) for number in atomic_numbers)
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pq" / "symmetrix"
        target = cache / f"{checkpoint.stem}-{digest}-{elements}-{version[:8]}.json"

        if not target.is_file():
            print(f"PQ converts {checkpoint.name} for Symmetrix once and keeps it in {cache}")
            cache.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            partial.write_text(json.dumps(extract_mace_data(str(checkpoint), atomic_numbers)))
            partial.replace(target)

    return str(target)
