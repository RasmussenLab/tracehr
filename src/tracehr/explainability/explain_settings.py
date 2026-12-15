# src/tracehr/explainability/explain_settings.py
"""The explainability block of the pipeline 03 and 06 configs: its keys, their defaults, and
the validation that runs before any data is read, so a typo fails at once rather than after a
long run. Both pipelines share the keys of EXPLAIN_KEYS; pipeline 03 also takes
target_token_names (resolve_target_token_names turns the names into vocabulary ids)."""

from ..dataset.vocabulary import normalize_tokens

# The keys both pipelines take, with the value a missing key gets
EXPLAIN_KEYS = {
    "enabled": False,       # pipeline 06 defaults to True (ENABLED_BY_DEFAULT)
    "num_samples": None,    # None = every prediction; N = a seeded random sample of N
    "top_k_tokens": 25,     # codes shown in each code figure (the tables keep every reportable code)
    "n_steps": 20,          # Integrated Gradients interpolation steps
    "n_baselines": 5,       # random code baselines each Integrated Gradients attribution averages over
}
# Pipeline 03 only: codes explained for every explained prediction
GENERATION_KEYS = {"target_token_names": None}
# 06 runs the explanation when its config has no explainability block or no enabled key, as it
# always has; 03 does not
ENABLED_BY_DEFAULT = {"03": False, "06": True}
# Keys of earlier versions, refused with what replaced them, so an old config cannot run with a
# setting silently ignored
REMOVED_KEYS = {
    "methods": "Integrated Gradients and occlusion now always run together",
    "plot_attention": "the attention summaries now always run (under 1% of the time)",
}


def resolve_explainability(block, pipeline: str) -> dict | None:
    """config['explainability'] of pipeline '03' or '06' -> None (off) or the settings, every
    key present (EXPLAIN_KEYS, and for 03 GENERATION_KEYS).

    The block is validated even when explainability is off, so a mistake surfaces before it
    is switched on for a long run. Unknown keys, keys of earlier versions (REMOVED_KEYS) and
    wrong types are refused. target_token_names is only checked to be a list here; its names
    are matched to the vocabulary by resolve_target_token_names once the vocabulary is loaded.
    """
    keys = {**EXPLAIN_KEYS, "enabled": ENABLED_BY_DEFAULT[pipeline],
            **(GENERATION_KEYS if pipeline == "03" else {})}
    if block is None:
        block = {}
    if not isinstance(block, dict):
        raise TypeError(f"explainability must be a block of settings, got {block!r}.")
    for key in block:
        if key in REMOVED_KEYS:
            raise ValueError(f"explainability.{key} was removed: {REMOVED_KEYS[key]}. Delete the key.")
        if key in GENERATION_KEYS and pipeline != "03":
            raise ValueError(f"explainability.{key} applies to pipeline 03 only. Delete the key.")
    unknown = sorted(set(block) - set(keys))
    if unknown:
        raise ValueError(f"explainability: unknown key(s) {unknown}; the keys are {list(keys)}.")
    cfg = {**keys, **block}

    if not isinstance(cfg["enabled"], bool):
        raise TypeError(f"explainability.enabled must be true or false, got {cfg['enabled']!r}.")
    # bool is an int subclass in Python, so true/false must be refused explicitly
    for key in ("top_k_tokens", "n_steps", "n_baselines", "num_samples"):
        value = cfg[key]
        if key == "num_samples" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            allowed = "null (every prediction) or " if key == "num_samples" else ""
            raise ValueError(f"explainability.{key} must be {allowed}a whole number >= 1, got {value!r}.")
    names = cfg.get("target_token_names")
    if names is not None and not isinstance(names, list):
        raise TypeError(f"explainability.target_token_names must be a list of codes, e.g. "
                        f"['f20', 'n03'], or null; got {names!r}.")
    return cfg if cfg["enabled"] else None


def resolve_target_token_names(names, stoi: dict[str, int], vocab_stats: dict) -> list[int]:
    """explainability.target_token_names -> the vocabulary ids to explain, in list order.

    Names are matched as data tokens are encoded (normalize_tokens: trimmed, lowercased); a
    name given twice counts once. Unlike prediction.allowed_token_names, a name that is not in
    the vocabulary stops the run: a target that cannot be explained must not vanish silently.
    Refused too: non-string entries (unquoted, YAML reads 250.00 as a number and no as
    False), and sex, static and structural tokens, which the model never predicts after the
    front block."""
    if not names:
        return []
    not_str = [n for n in names if not isinstance(n, str)]
    if not_str:
        raise TypeError(f"explainability.target_token_names entries must be strings, got {not_str}. "
                        f"Quote them in the yaml ('250.00', 'no'): unquoted, YAML reads such values "
                        f"as numbers or booleans.")
    first_spelling = {}
    for name in names:
        first_spelling.setdefault(normalize_tokens(name), name)
    missing = [name for key, name in first_spelling.items() if key not in stoi]
    if missing:
        raise ValueError(f"explainability.target_token_names: {missing} not in the vocabulary, so they "
                         f"cannot be explained. Names match the data tokens ignoring case and "
                         f"surrounding spaces.")
    never_predicted = (set(vocab_stats["special_tokens"].values()) | set(vocab_stats.get("sex_token_ids", []))
                       | set(vocab_stats.get("static_token_ids", [])))
    refused = [name for key, name in first_spelling.items() if stoi[key] in never_predicted]
    if refused:
        raise ValueError(f"explainability.target_token_names: {refused} are sex, static or structural "
                         f"tokens, which the model never predicts after the front block. Remove them.")
    return [int(stoi[key]) for key in first_spelling]
