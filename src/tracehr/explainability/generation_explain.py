# src/tracehr/explainability/generation_explain.py
"""Explainability for pipeline 03's generation. The prediction at the anchor (step 1, from the
real history) is explained on the exact window that produced it, for up to three kinds of
target (TARGET_KINDS), each the log probability the model gives the target code at the window's
last real position (full softmax):

  next_event  the real next event (the step's true_token, after allowed_token_names), at any
              rank: what in the history raised or lowered the probability of what happened.
              None when the record ends at the cutoff or the event is a structural token
              (<UNK>, a code outside the vocabulary); both are counted
  generated   the generated token (the greedy pick)
  listed      each code of explainability.target_token_names, for every explained prediction

The methods are captum_core's, as in pipeline 06: Integrated Gradients of the codes (baselines
drawn by the code frequencies of the prompts' windows) and of the Time2Vec features, code- and
window-level occlusion (one ablation pass serves every target), the readout attention of the
last position, and the faithfulness checks on N_CHECKED predictions (next_event and generated).
GenerationExplainer runs inside the generation loop and writes token_attributions.parquet;
summarise_generated_explanations writes the cohort summaries of explainability/: per target
kind, sign-free tables pooled over the targets (next_event, generated) and per-target tables and
figures, never pooling targets for a direction; the attention once.
"""

import json
from collections import Counter
from pathlib import Path

import captum
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from ..finetuning.finetune_plots import HIDDEN, MIN_PATIENTS, save_figure
from ..generation.model_io import json_safe
from .captum_core import (
    N_CHECKED,
    AttributionWriter,
    ablation,
    draw_baselines,
    faithfulness,
    integrated_gradients,
    occlusion_groups,
    randomised_copy,
    readout_attention,
    time_attributions,
    token_score,
    trim_window,
)
from .cohort_tables import (
    N_BOOTSTRAP,
    SEED,
    TIME_BIN_EDGES,
    TIME_BIN_LABELS,
    clear_summary_files,
    code_contributions,
    plot_target,
    summarise_checks,
    window_occlusion,
    write_attention,
    write_tables,
)

TARGET_KINDS = ("next_event", "generated", "listed")
# Kinds whose target differs between predictions: their pooled tables are sign-free, and their
# per-target figures show the N_TARGET_FIGURES most frequent target codes (listed: every code)
POOLED_KINDS = ("next_event", "generated")
N_TARGET_FIGURES = 5
_TARGET_NOTE = ("next_event: the real next event (03's true_token at step 1), at any rank, so the "
                "attributions say what in the history raised or lowered the probability of what "
                "happened; generated: the generated token; listed: each code of "
                "target_token_names, for every explained prediction. The explained output is "
                "log p(target) at the window's last real position, over the full vocabulary.")
_OCCLUSION_NOTE = ("code level: the output minus its value with every copy of the code dropped (a sex "
                   "or static token on its own); window level: with every code event of the time "
                   "window before the anchor dropped. The start token and the structural tokens are "
                   "never dropped. Dropping the last event (or its code or window) also makes the "
                   "previous event the one that predicts, and the score includes that. A window "
                   "without its sex or static token never occurs in training.")


class GenerationExplainer:
    """Explains the step-1 predictions of a generation run (one per prompt) as the generation
    loop produces them, and writes their rows to <output_dir>/token_attributions.parquet.

    settings: resolve_explainability's (num_samples, n_steps, n_baselines); target_ids: the
    listed codes (resolve_target_token_names); baselines: baseline_pools' (token_group, pools)
    over the prompts' windows; n_prompts: the prompts of the run, of which num_samples are
    explained (a seeded sample, seed SEED; all with None)."""

    def __init__(self, model, settings: dict, vocab_stats: dict, itos: list[str], target_ids: list[int],
                 baselines: tuple, n_prompts: int, output_dir):
        self.model, self.itos, self.target_ids, self.baselines = model, itos, target_ids, baselines
        self.n_steps, self.n_baselines = settings["n_steps"], settings["n_baselines"]
        num_samples = settings["num_samples"]
        chosen = (np.arange(n_prompts) if num_samples is None or num_samples >= n_prompts
                  else np.sort(np.random.default_rng(SEED).choice(n_prompts, num_samples, replace=False)))
        self.chosen = set(chosen.tolist())
        self.checked = set(np.random.default_rng(SEED).choice(chosen, min(N_CHECKED, len(chosen)),
                                                               replace=False).tolist() if len(chosen) else [])
        special = vocab_stats["special_tokens"]
        self.structural_ids = set(special.values())
        self.front_ids = ({special[t] for t in ("<SOS>", "<CON>") if t in special}
                          | set(vocab_stats.get("sex_token_ids", [])) | set(vocab_stats.get("static_token_ids", [])))
        # The randomisation check's copy: the last transformer block re-initialised (the LM head
        # is tied to the token embedding, which would change the input too)
        self.randomised = randomised_copy(model, [lambda m: m.blocks[-1]])
        self.path = Path(output_dir) / "token_attributions.parquet"
        self.writer = AttributionWriter(self.path)
        self.checks: list[dict] = []
        self.counts = Counter()        # explained prompts
        # The patients of the prompts without a next-event target, by reason (5-patient rule)
        self.without_next_event = {"record_ends": set(), "structural_token": set()}
        self.worst = {"codes": 0.0, "time": 0.0}

    def explain(self, batch: dict[str, torch.Tensor], ages: np.ndarray, picks: np.ndarray,
                prompts: list[tuple[int, dict]]) -> None:
        """Explain the chosen prompts of one generation batch: batch is generate_tokens' own
        step-1 input (right-padded), ages [B, T] its windows' time_age (for any model), picks the
        generated tokens, prompts the (prompt index, rollout state) of each row."""
        for j, (idx, prompt) in enumerate(prompts):
            if idx not in self.chosen:
                continue
            sample = trim_window(batch, j)
            L = sample["input_ids"].size(1)
            targets = self._targets(prompt, int(picks[j]))
            self._explain_prompt(sample, ages[j, :L], idx, prompt, targets)

    def _targets(self, prompt: dict, pick: int) -> list[tuple[str, int]]:
        """(kind, token id) of every target of one prompt (TARGET_KINDS)."""
        self.counts["explained"] += 1
        targets = []
        if not prompt["future"]:
            self.counts["record_ends"] += 1
            self.without_next_event["record_ends"].add(str(prompt["pid"]))
        elif prompt["future"][0][0] in self.structural_ids:
            self.counts["structural_token"] += 1
            self.without_next_event["structural_token"].add(str(prompt["pid"]))
        else:
            targets.append(("next_event", int(prompt["future"][0][0])))
        targets.append(("generated", pick))
        targets += [("listed", t) for t in self.target_ids]
        return targets

    def _explain_prompt(self, sample: dict, ages: np.ndarray, idx: int, prompt: dict,
                        targets: list[tuple[str, int]]) -> None:
        """Every method for one prompt's window: Integrated Gradients once per distinct target
        code, occlusion and attention once for all; then its rows, one block per target, and
        with idx among the checked ones its faithfulness checks."""
        model, (token_group, pools) = self.model, self.baselines
        distinct = list(dict.fromkeys(t for _, t in targets))
        score = token_score(model, distinct)
        ids = sample["input_ids"][0].cpu().numpy()
        anchor = float(prompt["anchor_age"])
        baseline_ids = draw_baselines(ids, token_group, pools, rng=np.random.default_rng([SEED, idx]),
                                      n=self.n_baselines)
        ig = [integrated_gradients(score, model.tok, sample, baseline_ids, c, self.n_steps)
              for c in range(len(distinct))]
        ig_time = [time_attributions(score, model.time_emb, sample, c, self.n_steps)
                   for c in range(len(distinct))]
        code_groups, window_groups = occlusion_groups(ids, ages, anchor, token_group)
        occlusion_code = ablation(score, sample, code_groups)                      # [k, L]
        occlusion_window = ablation(score, sample, window_groups)
        attention, uniform = readout_attention(model, sample, "last")
        with torch.no_grad():
            log_p = score(sample)[0].cpu().numpy()

        L = len(ids)
        shared = {
            "patient_id": np.full(L, str(prompt["pid"]), dtype=object),
            "sample_index": np.full(L, idx, dtype=np.int64),
            "position": np.arange(L, dtype=np.int64),
            "token": np.array([self.itos[int(t)] for t in ids], dtype=object),
            "age": np.asarray(ages, dtype=np.float64),
        }
        for kind, token in targets:
            c = distinct.index(token)
            (signed, residual), (signed_time, residual_time) = ig[c], ig_time[c]
            self.worst["codes"] = max(self.worst["codes"], abs(residual))
            if np.isfinite(residual_time):
                self.worst["time"] = max(self.worst["time"], abs(residual_time))
            columns = {
                **shared,
                "target_kind": np.full(L, kind, dtype=object),
                "target_token": np.full(L, self.itos[token], dtype=object),
                "target_log_prob": np.full(L, float(log_p[c])),
                "attribution": signed.astype(np.float64),
                "abs_attribution": np.abs(signed).astype(np.float64),
                "completeness_residual": np.full(L, residual),
                "anchor_age": np.full(L, anchor, dtype=np.float64),
                "front_block": np.isin(ids, list(self.front_ids)),
            }
            for layer in range(len(attention)):
                columns[f"attention_layer{layer}"] = attention[layer].astype(np.float64)
            columns["attention_uniform"] = uniform.astype(np.float64)
            columns["attribution_time"] = signed_time.astype(np.float64)
            columns["abs_attribution_time"] = np.abs(signed_time).astype(np.float64)
            columns["completeness_residual_time"] = np.full(L, residual_time)
            columns["attribution_occlusion_code"] = occlusion_code[c]
            columns["attribution_occlusion_window"] = occlusion_window[c]
            self.writer.add(columns)

            if idx in self.checked and kind in POOLED_KINDS:
                ig_randomised, _ = integrated_gradients(token_score(self.randomised, [token]), self.randomised.tok,
                                                        sample, baseline_ids, 0, self.n_steps)
                self.checks.append({"patient_id": str(prompt["pid"]), "sample_index": idx, "target_kind": kind,
                                    **faithfulness(score, sample, code_groups, c, signed, occlusion_code[c],
                                                   ig_randomised, rng=np.random.default_rng([SEED, idx, 1]))})

    def close(self) -> None:
        """Write the last rows of token_attributions.parquet and free the randomised copy."""
        self.writer.close()
        self.randomised = None


def summarise_generated_explanations(explainer: GenerationExplainer, settings: dict, vocab_stats: dict,
                                     itos: list[str], output_dir, has_time2vec: bool) -> None:
    """The cohort summaries of a run's explanations (explainer's token_attributions.parquet and
    checks) in <output_dir>/explainability/, every number pooling at least MIN_PATIENTS
    patients (a hidden count is written as HIDDEN):
      attention_by_code, attention_by_time       once (the attention does not depend on the target)
      <table>_<kind>                              next_event and generated: write_tables' tables,
                                                  sign-free (pooled over different targets)
      <table>_<kind>_by_target.csv                every kind: per target code of at least
                                                  MIN_PATIENTS explained patients, the IG and
                                                  occlusion code tables and the window occlusion
      target_<kind>_<n>.png/.svg                  per-target figures (plot_target): the
                                                  N_TARGET_FIGURES most frequent target codes
                                                  (listed: every one), the file -> code map in
                                                  explainability.json
      checks.json, faithfulness.csv               the faithfulness checks, per kind
      explainability.json                         the settings and counts
    An earlier run's summary files are deleted first (clear_summary_files)."""
    out_dir = Path(output_dir) / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_summary_files(out_dir)
    rng = np.random.default_rng(SEED)
    special = vocab_stats["special_tokens"]
    structural = set(special)
    attributes = [{itos[i] for i in vocab_stats.get("sex_token_ids", [])},
                  {itos[i] for i in vocab_stats.get("static_token_ids", [])}]
    top_k = settings["top_k_tokens"]
    path = explainer.path
    hide = lambda n, patients: n if patients >= MIN_PATIENTS else (HIDDEN if n else 0)  # noqa: E731

    n_patients = 0
    if explainer.writer.n_rows:
        attention_cols = [c for c in pq.read_schema(path).names if c.startswith("attention_")]
        positions = (pd.read_parquet(path, columns=["patient_id", "sample_index", "position", "token", "age",
                                                    "anchor_age", "front_block", *attention_cols])
                     .drop_duplicates(["sample_index", "position"]))
        n_patients = positions["patient_id"].nunique()
        if n_patients >= MIN_PATIENTS:
            write_attention(positions, out_dir, structural, attributes, rng, MIN_PATIENTS, top_k)
        del positions

    figures, reported, checks = {}, {}, {}
    faithfulness_tables = []
    for kind in TARGET_KINDS if n_patients >= MIN_PATIENTS else ():
        rows = pd.read_parquet(path, filters=[("target_kind", "==", kind)])
        if rows.empty:
            continue
        if kind in POOLED_KINDS and rows["patient_id"].nunique() >= MIN_PATIENTS:
            write_tables(rows, task="generation", target=None, out_dir=out_dir, suffix=f"_{kind}",
                         structural=structural, attributes=attributes, rng=rng, min_patients=MIN_PATIENTS,
                         top_k=top_k, signed=False)
        figures.update(_per_target(rows, kind, out_dir, structural, attributes, rng, top_k, reported))
        records = pd.DataFrame([c for c in explainer.checks if c["target_kind"] == kind])
        if kind in POOLED_KINDS:
            checks[kind], table = summarise_checks(records, rng, MIN_PATIENTS)
            faithfulness_tables.append(table.assign(target_kind=kind))

    if faithfulness_tables:
        pd.concat(faithfulness_tables, ignore_index=True).to_csv(out_dir / "faithfulness.csv", index=False,
                                                                 float_format="%.6g")
        with open(out_dir / "checks.json", "w") as f:
            json.dump(json_safe(checks), f, indent=2)

    counts = explainer.counts
    explained = counts["explained"]
    meta = {
        "explained": "the prediction at step 1, at the anchor from the real history",
        "explained_output": "log p(target) at the window's last real position, full softmax",
        "targets": _TARGET_NOTE,
        "target_token_names": [itos[t] for t in explainer.target_ids],
        "selection": ("every prompt" if settings["num_samples"] is None
                      else f"up to {settings['num_samples']} prompts drawn at random, seed {SEED}"),
        # 5-patient rule: a count of predictions from fewer than MIN_PATIENTS patients is hidden
        "n_explained_predictions": hide(explained, n_patients),
        "n_explained_patients": hide(n_patients, n_patients),
        "n_without_next_event": {reason: hide(counts[reason], len(patients))
                                 for reason, patients in explainer.without_next_event.items()},
        "target_codes_reported": reported,
        "target_figures": figures,
        "library": f"captum {captum.__version__}",
        "integration": "gausslegendre",
        "n_steps": settings["n_steps"],
        "n_baselines": settings["n_baselines"],
        "baselines": (f"each code replaced by a random code drawn by its frequency in the prompts' windows "
                      f"(sex and static tokens by their own groups; structural tokens kept); times and "
                      f"types kept; averaged over the baselines, seed [{SEED}, sample_index]"),
        "max_abs_completeness_residual": explainer.worst["codes"],
        "max_abs_completeness_residual_time": explainer.worst["time"] if has_time2vec else None,
        "occlusion": _OCCLUSION_NOTE,
        "readout_attention_queries": "the last position (the one that predicts the next event)",
        "min_patients": MIN_PATIENTS,
        "time_windows_days": {"edges": list(TIME_BIN_EDGES[:-1]), "labels": list(TIME_BIN_LABELS)},
        "n_bootstrap": N_BOOTSTRAP,
        "seed": SEED,
    }
    if n_patients < MIN_PATIENTS:
        meta["skipped"] = f"fewer than {MIN_PATIENTS} explained patients: no summary written"
    with open(out_dir / "explainability.json", "w") as f:
        json.dump(json_safe(meta), f, indent=2)


def _per_target(rows: pd.DataFrame, kind: str, out_dir: Path, structural: set, attributes,
                rng: np.random.Generator, top_k: int, reported: dict) -> dict:
    """The per-target tables of one target kind (<table>_<kind>_by_target.csv) and figures
    (target_<kind>_<n>); returns the figure file -> target code map, and records in reported
    the number of target codes shown and hidden (fewer than MIN_PATIENTS explained patients)."""
    patients = rows.groupby("target_token")["patient_id"].nunique()
    shown = patients[patients >= MIN_PATIENTS]
    reported[kind] = {"shown": len(shown), "hidden": int((patients < MIN_PATIENTS).sum())}
    per_target = {}                        # target code -> (codes, occlusion, windows) tables
    for target in shown.index:
        g = rows[rows["target_token"] == target]
        per_target[target] = (
            code_contributions(g, structural, rng, MIN_PATIENTS, attributes=attributes),
            code_contributions(g, structural, rng, MIN_PATIENTS, value_col="attribution_occlusion_code",
                               per_code=True, attributes=attributes),
            window_occlusion(g[g["anchor_age"].notna()], rng, MIN_PATIENTS))
    for i, name in enumerate(("code_contributions", "code_occlusion", "window_occlusion")):
        parts = [tables[i].assign(target_token=target, n_target_patients=int(shown[target]))
                 for target, tables in per_target.items()]
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["target_token"])
        first = ["target_token", "n_target_patients"] if parts else ["target_token"]
        table = table[first + [c for c in table.columns if c not in first]]
        table.to_csv(out_dir / f"{name}_{kind}_by_target.csv", index=False, float_format="%.6g")

    # The figures: the most frequent target codes (ties by name), or every listed code in list order
    if kind in POOLED_KINDS:
        order = sorted(shown.index, key=lambda t: (-shown[t], t))[:N_TARGET_FIGURES]
    else:
        order = list(dict.fromkeys(t for t in rows["target_token"] if t in per_target))
    figures = {}
    for n, target in enumerate(order, start=1):
        codes, occlusion, windows = per_target[target]
        if codes.empty and windows.empty:
            continue
        stem = out_dir / f"target_{kind}_{n}"         # codes such as ATC//N05AH03 hold a "/"
        title = f"{kind.replace('_', ' ')}: {target} (n={int(shown[target])} patients)"
        save_figure(plot_target(codes, occlusion, windows, title, top_k), stem)
        figures[stem.name] = target
    return figures
