#!/usr/bin/env python3
# src/tracehr/pipelines/generate_tokens.py
"""Autoregressive generation from anchor-truncated patient histories.

Inputs: the MEDS input and an anchors parquet with a patient id and an anchor
timestamp (an outcomes file without its target column works). Each anchor row is one
prompt: the patient's history cut at that anchor's time_age (the cutoff rule every anchored
pipeline shares; a patient may have several anchors, a missing anchor keeps the full
history, and the run reports how many there are), from which the model greedily generates
num_generated_tokens events (1-20, default 1). Every prediction step is logged to
generations.parquet: context seen, position, predicted token, the FULL raw
probability distribution keyed by token string, and the time provenance. Each step is
also scored against the real continuation right after the prompt (true_token /
true_age, correct, cum_accuracy / cum_overlap; empty past the end of the record), and
the rollouts are scored with pipeline 02's metrics next to the context copy and the
unigram (generation_metrics.json/.txt and three figures, rollout_metrics).
Optional explainability (explainability.enabled) explains the prediction at step 1, at the
anchor from the real history, for the real next event, the generated token and any listed
codes (token_attributions.parquet), and summarises the explanations over the cohort
(explainability/, aggregates of at least five patients).
"""

import argparse
import sys
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from tracehr.dataset.cohort import ANCHOR_KEEPS_FULL_HISTORY, load_anchors, report_missing_anchors
from tracehr.dataset.column_mapping import enabled_col, resolve_anchor_columns, resolve_columns
from tracehr.dataset.meds_reader import load_event_times
from tracehr.dataset.ntp_batching import collate_fn
from tracehr.dataset.streaming_datasets import StreamingAnchorsDataset
from tracehr.dataset.vocabulary import load_vocab, type_id_map
from tracehr.explainability.captum_core import baseline_pools
from tracehr.explainability.explain_settings import resolve_explainability, resolve_target_token_names
from tracehr.explainability.generation_explain import GenerationExplainer, summarise_generated_explanations
from tracehr.generation.model_io import load_checkpoint
from tracehr.generation.predict import (
    allowed_token_ids_from_names,
    generate_tokens,
    score_generations,
    token_modal_types,
    write_generations_parquet,
)
from tracehr.generation.rollout_metrics import write_rollout_metrics
from tracehr.training.runtime import labelled, resolve_device, run_footer, run_header, section


def _report_continuation(gen_df, n_gen: int) -> None:
    """Print the cohort summary of the comparison with the real continuation: how many
    prompts have events after them, the accuracy at each step, and the mean cumulative
    accuracy and overlap over the n_gen steps."""
    scored = gen_df[gen_df["correct"].notna()]
    if scored.empty:
        labelled("Continuation", "no prompt has a scorable event after it (columns left empty)")
        return
    final = gen_df[gen_df["step"] == n_gen]                     # each prompt's cumulative scores
    n_scored = scored.groupby(["patient_id", "anchor_age"], dropna=False).ngroups
    labelled("Continuation", f"{n_scored:,} of {len(final):,} prompts have real events after the prompt")
    by_step = scored.groupby("step")["correct"].agg(["mean", "size"])
    print("  accuracy by step: " + ", ".join(
        f"{step}: {mean:.3f} (n={n})" for step, mean, n in by_step.itertuples()))
    print(f"  over {n_gen} step(s): mean cum_accuracy {final['cum_accuracy'].mean():.3f}, "
          f"mean cum_overlap {final['cum_overlap'].mean():.3f}")


def main(config_path: str):
    """Generate from every anchor of the yaml at config_path and write generations.parquet."""
    start = run_header("03 generate_tokens", config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device_str = resolve_device(config["hardware"]["device"])
    labelled("Device", device_str)

    pcfg = config["prediction"]
    output_dir = Path(pcfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    n_gen = pcfg.get("num_generated_tokens")
    n_gen = 1 if n_gen is None else int(n_gen)           # None/absent -> 1 (next position only)
    if not 1 <= n_gen <= 20:
        raise ValueError(f"num_generated_tokens must be in [1, 20], got {n_gen}: it is the number of "
                         f"tokens generated per prompt (1 = predict only the next token).")

    # Optional explainability, validated before the slow steps (None = off)
    explain = resolve_explainability(config.get("explainability"), "03")
    labelled("Explain", "off" if explain is None else
             f"on for step 1 (n_steps={explain['n_steps']}, n_baselines={explain['n_baselines']}, "
             f"num_samples={explain['num_samples']}, top_k_tokens={explain['top_k_tokens']})")

    section("Model")
    stoi, itos, stats = load_vocab(config["data"]["vocab_path"])
    labelled("Vocabulary", f"{len(itos):,} tokens in {config['data']['vocab_path']}")

    # Optional restriction of the generated tokens, by name (resolved before the slow steps).
    # The id-based key it replaced is refused when set: ignoring it would silently lift the
    # restriction.
    if pcfg.get("allowed_token_ids"):
        raise ValueError("prediction.allowed_token_ids was replaced by allowed_token_names, which "
                         "lists token names (e.g. ['e11.9', 'death']) instead of vocabulary ids. "
                         "Rename the key and list the tokens by name.")
    allowed_ids = allowed_token_ids_from_names(
        pcfg.get("allowed_token_names"), stoi,
        stats.get("sex_token_ids", []) + stats.get("static_token_ids", []))
    if allowed_ids is not None:
        labelled("Allowed", f"generation restricted to {len(allowed_ids):,} token(s) from "
                            f"allowed_token_names (probs stay full-vocabulary)")
    # The codes explained for every explained prediction (resolved before the slow steps)
    target_ids = resolve_target_token_names(explain["target_token_names"], stoi, stats) if explain else []
    if target_ids:
        labelled("Explain codes", ", ".join(itos[t] for t in target_ids))

    model, checkpoint = load_checkpoint(
        checkpoint_path=config["checkpoint"]["model_path"],
        vocab_path=config["data"]["vocab_path"],
        device=device_str,
    )
    labelled("Checkpoint", f"{config['checkpoint']['model_path']}: epoch {checkpoint.get('epoch', '?')} "
                           f"(loss_mode={model.loss_mode}, t2e_weight={model.t2e_weight:g})")

    section("Input")

    # Anchor-truncated prompt windows streamed from the MEDS input (encoded on the fly, cut
    # by the cutoff rule every anchored pipeline shares; no intermediate file)
    raw_parquet = pcfg["raw_parquet_path"]
    cols = resolve_columns(config, parquet_path=raw_parquet)
    acols = resolve_anchor_columns(config, parquet_path=pcfg["anchors_path"])
    id_col, age_col = acols["id_col"], acols["age_col"]
    time_abs_col = enabled_col(cols, "abstime_col", model.use_time_abs, "model.use_time_abs")
    event_times = load_event_times(raw_parquet, cols, config["data"]["vocab_path"])
    anchors = load_anchors(pcfg["anchors_path"], id_col, age_col,
                           event_times=event_times, timestamp_col=acols["timestamp_col"])
    gen_ds = StreamingAnchorsDataset(
        parquet_path=raw_parquet,
        vocab_path=config["data"]["vocab_path"],
        anchors=anchors,
        patient_ids=set(anchors[id_col]),
        time_before_event=pcfg.get("time_before_event", 0),
        remove_cutoff_token=pcfg.get("remove_cutoff_token", True),
        max_seq_len=model.max_seq_len,
        overlap_percent=0,
        id_col=cols["id_col"],
        tok_col=cols["tok_col"],
        time_age_col=cols["age_col"],
        time_abs_col=time_abs_col,
        type_col=enabled_col(cols, "type_col", model.use_type, "model.use_type"),
        outcome_patient_col=id_col,
        outcome_age_col=age_col,
        start_from_end=True,
        final_windows_only=True,
        event_times=event_times,
    )
    labelled("Prompts", f"{len(gen_ds):,} ({len(set(gen_ds.patient_table)):,} patients) with events "
                        f"before their cutoff")
    if len(gen_ds) == 0:
        raise ValueError("No anchored patient has an event before their cutoff (anchor age - "
                         "time_before_event), so there is nothing to generate from. Check the anchor "
                         "ages and time_before_event.")
    # A missing (NaN) anchor keeps the whole history, so generation predicts the next event
    # after the end of the record.
    report_missing_anchors(gen_ds.cutoff_table, ANCHOR_KEEPS_FULL_HISTORY)

    # Rollout and save (one row per prediction step per prompt)
    type_to_id = type_id_map(stats) if model.use_type else {}
    type_lookup = (token_modal_types(raw_parquet, stoi, int(stoi["<UNK>"]), type_to_id, len(itos),
                                     event_times, tok_col=cols["tok_col"],
                                     type_col=cols["type_col"])
                   if model.use_type else None)
    explainer = None
    if explain is not None:
        # The code baselines are drawn by the code frequencies of the prompts' windows
        baselines = baseline_pools(DataLoader(gen_ds, batch_size=pcfg["batch_size"], collate_fn=collate_fn),
                                   stats, model.tok.emb.num_embeddings)
        explainer = GenerationExplainer(model, explain, stats, itos, target_ids, baselines, len(gen_ds),
                                        output_dir)
    section("Generation")
    labelled("Generating", f"{n_gen} token(s) per prompt (greedy, deterministic)")
    gen_df = generate_tokens(
        model, gen_ds, itos, stoi,
        num_tokens=n_gen,
        batch_size=pcfg["batch_size"],
        type_lookup=type_lookup,
        allowed_token_ids=allowed_ids,
        explainer=explainer,
    )
    if explainer is not None:
        explainer.close()
    gen_df = score_generations(gen_df)
    out_path = output_dir / "generations.parquet"
    write_generations_parquet(gen_df, out_path)
    labelled("Saved", f"{len(gen_df):,} generation steps ({len(gen_ds):,} prompts x {n_gen}) -> {out_path.name}")

    _report_continuation(gen_df, n_gen)

    # Pipeline 02's metrics on the rollouts, next to the context copy and the unigram
    # (generation_metrics.json/.txt and figures), after the table is saved
    write_rollout_metrics(gen_df, stoi, stats, output_dir, allowed_ids)

    # Cohort summaries after the table is saved, so a summary failure never costs the generations
    if explain is not None:
        summarise_generated_explanations(explainer, explain, stats, itos, output_dir,
                                         has_time2vec=model.time_emb is not None)

    run_footer(start, f"{len(gen_ds):,} prompts -> generations.parquet, generation_metrics and figures "
                      f"in {output_dir}")


def cli():
    """Console entry point (tracehr-generate): run main on --config."""
    parser = argparse.ArgumentParser(description="Autoregressive generation from anchor-truncated histories")
    parser.add_argument("--config", type=str, required=True, help="Path to the stage's YAML config")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # every line reaches a job log when printed
    main(args.config)


if __name__ == "__main__":
    cli()
