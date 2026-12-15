# src/tracehr/explainability/outcome_explain.py
"""Explainability for NTPOutcomeModel (regression | binary | multiclass | survival), run by
pipeline 06 on the test split: every test prediction, or a seeded random sample of them. The
explained output is the head's raw scalar (binary event logit, multiclass predicted-class
logit, regression value, survival log relative risk). Each explained prediction gets one row
per position of its window, holding (methods in captum_core):
  1. Integrated Gradients of the codes (attribution, completeness_residual), averaged over
     n_baselines baselines drawn by the code frequencies of the training windows;
  2. Integrated Gradients of the Time2Vec features (attribution_time, completeness_residual_time;
     NaN without Time2Vec). Time that enters through age-RoPE is not attributed;
  3. the readout attention per layer and the uniform reference;
  4. occlusion: the output minus its value with every copy of the position's code dropped
     (attribution_occlusion_code; a sex or static token on its own), and with every code event
     of the position's time window dropped (attribution_occlusion_window). The start token and
     the structural tokens are never dropped (NaN).
A seeded sample of N_CHECKED predictions also gets the faithfulness checks. The rows go to
<output_dir>/token_attributions.parquet (patient level, joined to predictions.parquet on
patient_id + anchor_age); cohort_tables turns them into the cohort tables and figures of
<output_dir>/explainability/, which hold aggregates only.
"""

from pathlib import Path

import captum
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..finetuning.finetune_plots import HIDDEN, MIN_PATIENTS
from ..training.runtime import ProgressLog, batch_to_device, resolve_device
from .captum_core import (
    N_CHECKED,
    AttributionWriter,
    ablation,
    baseline_pools,
    draw_baselines,
    faithfulness,
    integrated_gradients,
    occlusion_groups,
    outcome_score,
    randomised_copy,
    readout_attention,
    time_attributions,
    trim_window,
)
from .cohort_tables import SEED, _unit, summarise_explanations

# Files earlier versions of pipeline 06 wrote into explainability/: per-patient figures, and
# the patient-level attributions now written one level up
OLD_INDIVIDUAL_FILES = ("sample_*_importance.png", "sample_*_attn.png",
                        "global_token_importance*.png", "global_token_importance*.json",
                        "token_attributions.parquet")
# The query weights r_t of readout_attention, per pooling (recorded in explainability.json)
_READOUT = {
    "last": "the last position",
    "mean": "every position equally",
    "attention": "the head's learned pooling weights",
    "max": "every position equally (max pooling has no single weight per position)",
}
_ATTENTION_NOTE = ("Attention shows where the information the head reads comes from, not how much "
                   "it changes the output; after layer 0 every position already mixes in the events "
                   "before it. Integrated Gradients is the attribution; attention complements it.")
_ROPE_NOTE = ("The time attribution covers the Time2Vec features only. With rope_mode 'age' or "
              "'hybrid', time also enters every attention layer through RoPE, which is not attributed.")
_OCCLUSION_NOTE = ("A code that another code stands in for (for example a diagnosis and its drug) "
                   "scores low: it is not needed given the rest of the history, which does not make "
                   "it unimportant. A window without its sex or static token never occurs in "
                   "training, so their occlusion measures the model on an input it has not seen; "
                   "Integrated Gradients measures them against another sex or static value.")
_OCCLUSION_LAST_NOTE = (" With pooling 'last', dropping the last event (or its code or window) also "
                        "moves the position the head reads, and its score includes that.")
_CHECKS_NOTE = ("On a seeded sample of the explained predictions, in the code groups of the "
                "occlusion (every copy of a code, a sex or static token): deletion = the output "
                "minus its value with the top 1, 2, 5, 10 codes dropped, ranked by Integrated "
                "Gradients, by occlusion or at random (AOPC = their mean); agreement = Spearman of "
                "the codes' IG and occlusion; randomisation = Spearman of the codes' IG for the "
                "model and for a copy with the head and the last block re-initialised (Adebayo "
                "et al., 2018); infidelity = Captum's infidelity (normalised) against dropping "
                "random sets of codes.")


def old_individual_files(expl_dir) -> list[Path]:
    """The files of OLD_INDIVIDUAL_FILES in expl_dir."""
    return sorted(p for pattern in OLD_INDIVIDUAL_FILES for p in Path(expl_dir).glob(pattern))


def _explain_sample(model, batch: dict[str, torch.Tensor], idx: int, *, target: int | None,
                    pid: str, anchor: float, vocab_itos: dict[int, str], front_ids: set[int],
                    baselines: tuple[np.ndarray, dict], n_steps: int, n_baselines: int,
                    randomised=None) -> tuple[dict, dict | None]:
    """(columns, checks) of one explained prediction: its rows, one per position of its window,
    as equal-length arrays (the token, its age, the IG of its code and of its times, the
    readout attention, the code- and window-level occlusion), and with randomised (the model
    copy of the randomisation check) its faithfulness checks, else None. target is the class
    explained (multiclass), else None; baselines is baseline_pools' (token_group, pools). The
    prediction's baselines are drawn with the seed [SEED, idx], so they do not depend on which
    other predictions are explained."""
    sample = trim_window(batch, 0)
    k = target if target is not None else 0               # the head output explained
    score = outcome_score(model)
    explained = lambda rows: score(rows)[:, [k]]           # noqa: E731 - the explained output only
    ids = sample["input_ids"][0].cpu().numpy()
    L = len(ids)
    ages = sample["time_age"][0].cpu().numpy() if "time_age" in sample else np.full(L, np.nan)
    token_group = baselines[0]
    baseline_ids = draw_baselines(ids, *baselines, rng=np.random.default_rng([SEED, idx]), n=n_baselines)
    signed, residual = integrated_gradients(score, model.backbone.tok, sample, baseline_ids, k, n_steps)
    signed_time, residual_time = time_attributions(score, model.backbone.time_emb, sample, k, n_steps)
    code_groups, window_groups = occlusion_groups(ids, ages, anchor, token_group)
    occlusion_code = ablation(explained, sample, code_groups)[0]
    occlusion_window = ablation(explained, sample, window_groups)[0]
    pool_score = model.head.pool_score if model.pooling == "attention" else None
    attention, uniform = readout_attention(model.backbone, sample, model.pooling, pool_score)

    columns = {
        "patient_id": np.full(L, pid, dtype=object),
        "sample_index": np.full(L, idx, dtype=np.int64),
        "position": np.arange(L, dtype=np.int64),
        "token": np.array([vocab_itos.get(int(t), f"tok_{t}") for t in ids], dtype=object),
        "age": ages.astype(np.float64),
        "attribution": signed.astype(np.float64),
        "abs_attribution": np.abs(signed).astype(np.float64),
        "completeness_residual": np.full(L, residual),
    }
    if target is not None:
        columns["target_class"] = np.full(L, target, dtype=np.int64)
    columns["anchor_age"] = np.full(L, anchor, dtype=np.float64)
    columns["front_block"] = np.isin(ids, list(front_ids))
    for layer in range(len(attention)):
        columns[f"attention_layer{layer}"] = attention[layer].astype(np.float64)
    columns["attention_uniform"] = uniform.astype(np.float64)
    columns["attribution_time"] = signed_time.astype(np.float64)
    columns["abs_attribution_time"] = np.abs(signed_time).astype(np.float64)
    columns["completeness_residual_time"] = np.full(L, residual_time)
    columns["attribution_occlusion_code"] = occlusion_code
    columns["attribution_occlusion_window"] = occlusion_window

    checks = None
    if randomised is not None:
        ig_randomised, _ = integrated_gradients(outcome_score(randomised), randomised.backbone.tok, sample,
                                                baseline_ids, k, n_steps)
        checks = {"patient_id": pid, "sample_index": idx,
                  **faithfulness(score, sample, code_groups, k, signed, occlusion_code, ig_randomised,
                                 rng=np.random.default_rng([SEED, idx, 1]))}
    return columns, checks


# ============================================================================ #
# The explainability run (pipeline 06)
# ============================================================================ #
def explain_outcome_predictions(
    model,
    dataset,
    vocab_itos: dict[int, str],
    task: str,
    output_dir: str,
    collate_fn,
    *,
    vocab_stats: dict,
    num_samples: int | None = None,
    top_k_tokens: int = 25,
    n_steps: int = 20,
    n_baselines: int = 5,
    batch_size: int = 64,
    device: str = "auto",
    min_patients: int = MIN_PATIENTS,
    evaluated_model: dict | None = None,
    baseline_loader=None,
) -> pd.DataFrame:
    """Integrated Gradients of the codes and of the Time2Vec features, code- and window-level
    occlusion and readout attention for the predictions of dataset: all of them (num_samples
    None), or num_samples drawn at random (seed SEED); the faithfulness checks on N_CHECKED of
    them.

    Writes the per-position rows to <output_dir>/token_attributions.parquet (patient level) and
    their cohort summaries to <output_dir>/explainability/ (summarise_explanations: aggregates
    of at least min_patients patients, top_k_tokens codes per figure, explainability.json with
    the settings and evaluated_model, the record of the weights explained). Files of earlier
    versions in explainability/ (OLD_INDIVIDUAL_FILES) are deleted once the new parquet is
    written. vocab_stats (load_vocab's) names the structural and front-block tokens.
    baseline_loader yields the training windows whose token frequencies the code baselines are
    drawn from (pipeline 06 passes the training split); None counts dataset's own windows
    (batch_size windows at a time). Returns the rows."""
    device = torch.device(resolve_device(device))
    model = model.to(device).eval()
    expl_dir = Path(output_dir) / "explainability"

    baseline_source = "the training windows" if baseline_loader is not None else "the explained windows"
    if baseline_loader is None:
        baseline_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    print(f"[explain] Counting the code frequencies of {baseline_source} for the baselines...")
    baselines = baseline_pools(baseline_loader, vocab_stats, model.backbone.tok.emb.num_embeddings)
    pool_sizes = {name: len(ids) for name, (ids, _) in baselines[1].items()}
    has_time2vec = model.backbone.time_emb is not None

    special = vocab_stats["special_tokens"]
    structural = set(special)
    sex_ids, static_ids = vocab_stats.get("sex_token_ids", []), vocab_stats.get("static_token_ids", [])
    front_ids = {special[t] for t in ("<SOS>", "<CON>") if t in special} | set(sex_ids) | set(static_ids)
    # The sex tokens and the static tokens, each hidden together in the code tables
    attributes = [{vocab_itos[i] for i in sex_ids if i in vocab_itos},
                  {vocab_itos[i] for i in static_ids if i in vocab_itos}]
    patient_ids = getattr(dataset, "patient_ids", None)
    # Each sample's own anchor (a patient may have several): with patient_id, the key of its
    # row in predictions.parquet
    anchor_ages = getattr(dataset, "anchor_ages", None)

    n = len(dataset)
    chosen = (np.arange(n) if num_samples is None or num_samples >= n
              else np.sort(np.random.default_rng(SEED).choice(n, num_samples, replace=False)))
    checked = set(np.random.default_rng(SEED).choice(chosen, min(N_CHECKED, len(chosen)), replace=False).tolist()
                  if len(chosen) else [])
    # The randomisation check's copy: the head and the last transformer block re-initialised
    randomised = randomised_copy(model, [lambda m: m.head, lambda m: m.backbone.blocks[-1]])
    print(f"[explain] Integrated Gradients, occlusion and attention (Captum) on {len(chosen)} of {n} "
          f"test predictions (n_steps={n_steps}, {n_baselines} baselines; time attribution "
          f"{'on the Time2Vec features' if has_time2vec else 'off: the backbone has no Time2Vec'}); "
          f"faithfulness checks on {len(checked)} of them...")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    parquet_path = Path(output_dir) / "token_attributions.parquet"
    writer = AttributionWriter(parquet_path)
    checks = []
    for idx in ProgressLog(chosen, "[explain]", unit="pred"):
        idx = int(idx)
        batch = batch_to_device(collate_fn([dataset[idx]]), device)
        target = None
        if task == "multiclass":           # each prediction is explained for its predicted class
            with torch.no_grad():
                target = int(model(batch)["logits"].argmax(dim=-1)[0].item())
        pid = str(patient_ids[idx]) if patient_ids is not None else str(idx)
        anchor = float(anchor_ages[idx]) if anchor_ages is not None else float("nan")
        columns, check = _explain_sample(model, batch, idx, target=target, pid=pid, anchor=anchor,
                                         vocab_itos=vocab_itos, front_ids=front_ids, baselines=baselines,
                                         n_steps=n_steps, n_baselines=n_baselines,
                                         randomised=randomised if idx in checked else None)
        writer.add(columns)
        if check is not None:
            checks.append(check)
    writer.close()
    del randomised
    attributions = pd.read_parquet(parquet_path)
    for old in old_individual_files(expl_dir):
        old.unlink()
        print(f"[explain] deleted {old.name}, an individual-level file of an earlier run")

    rows = len(attributions) > 0
    worst = float(attributions["completeness_residual"].abs().max()) if rows else 0.0
    worst_time = (float(attributions["completeness_residual_time"].abs().max())
                  if rows and has_time2vec else None)
    test_patients = len(set(map(str, patient_ids))) if patient_ids is not None else n
    explained_patients = attributions["patient_id"].nunique() if rows else 0
    backbone_config = model.backbone.config
    meta = {
        "task": task,
        "explained_output": _unit(task, None) if task != "multiclass" else "each prediction's own class logit",
        "selection": ("all test predictions" if len(chosen) == n
                      else f"{len(chosen)} test predictions drawn at random, seed {SEED}"),
        # 5-patient rule: a count of predictions from fewer than min_patients patients is hidden
        "n_test_predictions": n if test_patients >= min_patients else HIDDEN,
        "n_explained_predictions": len(chosen) if explained_patients >= min_patients else HIDDEN,
        "n_explained_patients": explained_patients if explained_patients >= min_patients else HIDDEN,
        "library": f"captum {captum.__version__}",
        "method": "integrated_gradients",
        "integration": "gausslegendre",
        "n_steps": n_steps,
        "n_baselines": n_baselines,
        "baselines": (f"each code replaced by a random code drawn by its frequency in "
                      f"{baseline_source} (sex and static tokens by their own groups; structural "
                      f"tokens kept, so they score 0); times and types kept; attributions averaged "
                      f"over the baselines, seed [{SEED}, sample_index]"),
        "baseline_pool_sizes": pool_sizes,
        "max_abs_completeness_residual": worst,
        "time_attribution": ("Integrated Gradients on the Time2Vec features against zero features, "
                             "codes and types kept" if has_time2vec
                             else "none: the backbone has no Time2Vec (use_time_age and use_time_abs are off)"),
        "max_abs_completeness_residual_time": worst_time,
        "rope_mode": backbone_config.rope_mode,
        "use_time_age": backbone_config.use_time_age,
        "use_time_abs": backbone_config.use_time_abs,
        "rope_note": _ROPE_NOTE,
        "structural_tokens": sorted(structural),
        "structural_share_of_abs_attribution": (
            float(attributions.loc[attributions["token"].isin(structural), "abs_attribution"].sum()
                  / attributions["abs_attribution"].sum()) if rows else None),
        "pooling": model.pooling,
        "evaluated_model": evaluated_model,
        "occlusion": {
            "method": "feature_ablation",
            "code_level": ("attribution_occlusion_code: the output minus its value with every copy of "
                           "the code dropped (its codes, times and types), on each copy; a sex or static "
                           "token dropped on its own; summarised per code (code_occlusion)"),
            "window_level": ("attribution_occlusion_window: the output minus its value with every code "
                             "event of the time window before the prediction dropped, on each of them; "
                             "summarised per window (window_occlusion)"),
            "never_dropped": "the start token (SOS/CON) and the structural tokens (NaN)",
            "note": _OCCLUSION_NOTE + (_OCCLUSION_LAST_NOTE if model.pooling == "last" else ""),
        },
        "checks": _CHECKS_NOTE,
        "readout_attention_queries": _READOUT[model.pooling],
        "n_layers": backbone_config.n_layers,
        "n_heads": backbone_config.n_heads,
        "attention_note": _ATTENTION_NOTE,
    }
    summarise_explanations(attributions, task=task, out_dir=expl_dir, structural=structural,
                           meta=meta, min_patients=min_patients, top_k=top_k_tokens,
                           attributes=attributes, checks=pd.DataFrame(checks))

    print(f"[explain] IG completeness: largest |residual| {worst:.2e}"
          + (f" (codes), {worst_time:.2e} (time)" if worst_time is not None else "")
          + " (raise n_steps if not small)")
    print(f"[explain] Wrote {parquet_path} and the summaries in {expl_dir}")
    return attributions
