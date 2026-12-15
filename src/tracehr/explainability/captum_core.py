# src/tracehr/explainability/captum_core.py
"""The attribution methods pipelines 03 and 06 share, all on Captum, for one window trimmed to
its real positions (a [1, L] sample: right padding never reaches a real position under the
causal mask, so the trim is exact):

  integrated_gradients  Captum's Integrated Gradients on the token embeddings, averaged over
                        random baselines that replace every code by a code drawn by its
                        frequency (sex and static tokens by their own groups; times, types and
                        structural tokens kept); with the completeness residual
  time_attributions     Captum's Integrated Gradients on the Time2Vec features, against zero
                        features, the codes kept
  ablation              Captum's FeatureAblation: the output minus its value with one group of
                        positions dropped from the window (occlusion_groups: every copy of a code,
                        a sex or static token, or every code event of one time window)
  readout_attention     the attention feeding the position(s) the output reads
  faithfulness          the checks of the attributions of one prediction (deletion, agreement,
                        model randomisation, Captum's infidelity)

What is explained is a scorer, fn(rows, **backbone_kwargs) -> [n, k] outputs: outcome_score
(pipeline 06: the head's raw output) or token_score (pipeline 03: log p(target) at the last
real position). AttributionWriter appends the per-position rows to a parquet in chunks.
"""

import copy

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from captum.attr import FeatureAblation, IntegratedGradients
from captum.metrics import infidelity

from .cohort_tables import SEED, TIME_BIN_EDGES

# The token groups a baseline draws from; a token in none of them (a structural token) is kept
BASELINE_GROUPS = ("code", "sex", "static")
CODE, SEX, STATIC = range(len(BASELINE_GROUPS))
# Tokens per forward: a window of L positions runs TOKENS_PER_FORWARD // L rows at once, so
# short windows fill the device as long ones do (64 rows of 1,024 positions)
TOKENS_PER_FORWARD = 64 * 1024
# The faithfulness checks: codes dropped for the deletion curve, and the random perturbations
# Captum's infidelity averages over
DELETION_K = (1, 2, 5, 10)
INFIDELITY_SAMPLES = 10
# Predictions the faithfulness checks run on (a seeded random sample of the explained ones)
N_CHECKED = 300


def rows_per_forward(length: int) -> int:
    """Rows of a window of `length` positions that run in one forward (TOKENS_PER_FORWARD)."""
    return max(1, TOKENS_PER_FORWARD // max(int(length), 1))


def trim_window(batch: dict[str, torch.Tensor], row: int) -> dict[str, torch.Tensor]:
    """Row `row` of a right-padded batch as a [1, L] window of its L real positions (labels
    left out)."""
    n = int(batch["attention_mask"][row].sum().item())
    return {key: v[row:row + 1, :n] for key, v in batch.items() if key != "labels"}


def _repeat(sample: dict[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    """One [1, L] window as n identical rows (views, no copies)."""
    return {key: v.expand(n, -1) for key, v in sample.items()}


# ============================================================================ #
# What is explained
# ============================================================================ #
def outcome_score(model):
    """Pipeline 06: fn(rows, **backbone_kwargs) -> [n, out_dim], the head's raw outputs
    (binary event logit, class logits, regression value, survival log relative risk). The
    backbone runs to its hidden states only."""
    def score(rows, **backbone_kwargs):
        hidden = model.backbone(rows, hidden_only=True, **backbone_kwargs)["hidden_states"]
        return model.head(model._pool_hidden_states(hidden, rows["attention_mask"]))
    return score


def token_score(model, target_ids: list[int]):
    """Pipeline 03: fn(rows, **backbone_kwargs) -> [n, len(target_ids)], log p(target) at each
    row's last real position (the position that predicts the next event), over the full
    vocabulary. The scorer is model.head on that position's hidden state, as in the forward,
    so a row whose dropped positions sit behind it as padding is read at its own last event."""
    ids = torch.as_tensor(target_ids, dtype=torch.long)

    def score(rows, **backbone_kwargs):
        hidden = model(rows, hidden_only=True, **backbone_kwargs)["hidden_states"]
        last = rows["attention_mask"].sum(dim=1) - 1
        logits = model.head(hidden[torch.arange(len(last), device=hidden.device), last])
        return F.log_softmax(logits.float(), dim=-1)[:, ids.to(logits.device)]
    return score


# ============================================================================ #
# Baselines of the code attribution
# ============================================================================ #
def baseline_pools(loader, vocab_stats: dict, vocab_size: int) -> tuple[np.ndarray, dict]:
    """(token_group, pools) for draw_baselines, from one pass over loader's windows.

    token_group [vocab_size]: each token id's index in BASELINE_GROUPS (sex, then static, then
    code for every other non-special token), or -1 for the structural (special) tokens.
    pools: {group: (token ids, draw probabilities)}, the frequency of each token of the group
    among the real positions of the windows. A group no window holds has an empty pool."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for batch in loader:
        ids = batch["input_ids"][batch["attention_mask"].bool()]
        counts += np.bincount(ids.cpu().numpy(), minlength=vocab_size)

    token_group = np.full(vocab_size, CODE)
    token_group[list(vocab_stats.get("static_token_ids", []))] = STATIC
    token_group[list(vocab_stats.get("sex_token_ids", []))] = SEX
    token_group[list(vocab_stats["special_tokens"].values())] = -1
    pools = {}
    for g, name in enumerate(BASELINE_GROUPS):
        ids = np.flatnonzero((token_group == g) & (counts > 0))
        pools[name] = (ids, counts[ids] / max(counts[ids].sum(), 1))
    return token_group, pools


def draw_baselines(ids: np.ndarray, token_group: np.ndarray, pools: dict,
                   rng: np.random.Generator, n: int) -> np.ndarray:
    """[n, L] baseline token ids of one window's ids [L]: every position takes a token drawn from
    its own group's pool (baseline_pools). Structural positions, and positions of a group whose
    pool is empty, keep their token, so their attribution is 0."""
    out = np.tile(ids, (n, 1))
    for g, name in enumerate(BASELINE_GROUPS):
        positions = np.flatnonzero(token_group[ids] == g)
        pool_ids, p = pools[name]
        if len(positions) and len(pool_ids):
            out[:, positions] = rng.choice(pool_ids, size=(n, len(positions)), p=p)
    return out


# ============================================================================ #
# The attributions of one window
# ============================================================================ #
def integrated_gradients(score, embedding, sample: dict[str, torch.Tensor], baseline_ids: np.ndarray,
                         target: int, n_steps: int) -> tuple[np.ndarray, float]:
    """(signed attribution per position [L], completeness residual) of output column `target`.

    Captum's Integrated Gradients (Gauss-Legendre, n_steps points) on the token embeddings
    (embedding: the model's token embedding module), once per baseline row of baseline_ids
    [K, L], with the times and types kept; the K attributions are averaged. They sum to the
    output minus the mean baseline output, up to the residual (the mean of Captum's
    convergence deltas). Gradients are taken w.r.t. the path embeddings only."""
    k = len(baseline_ids)
    with torch.no_grad():
        inputs = embedding(sample["input_ids"]).expand(k, -1, -1)                  # [K, L, D]
        baselines = embedding(torch.as_tensor(baseline_ids, device=sample["input_ids"].device))
    ig = IntegratedGradients(lambda embeds: score(_repeat(sample, len(embeds)), input_embeds=embeds))
    with torch.enable_grad():          # pipeline 03 generates under no_grad
        # Captum runs at least one path point per baseline at once (it warns and does so otherwise)
        attributions, delta = ig.attribute(
            inputs, baselines=baselines, target=target, n_steps=n_steps,
            internal_batch_size=max(rows_per_forward(inputs.size(1)), k), return_convergence_delta=True)
    return attributions.sum(dim=-1).mean(dim=0).cpu().numpy(), float(delta.mean())


def time_attributions(score, time_emb, sample: dict[str, torch.Tensor], target: int,
                      n_steps: int) -> tuple[np.ndarray, float]:
    """(signed attribution per position [L], completeness residual) of output column `target`
    to the Time2Vec features (time_emb: the backbone's time embedding module).

    Captum's Integrated Gradients (Gauss-Legendre) from zero features to the real ones, with the
    codes, types and RoPE ages kept: the features are swapped in by a forward hook on the time
    embedding, registered for each forward only. A backbone without Time2Vec (time_emb None)
    gives NaN for both."""
    L = sample["input_ids"].size(1)
    if time_emb is None:
        return np.full(L, np.nan), float("nan")

    captured = []                                       # the real features, from a plain forward
    handle = time_emb.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.no_grad():
            score(sample)
    finally:
        handle.remove()
    features = captured[0]                                                         # [1, L, D]

    def forward(path: torch.Tensor) -> torch.Tensor:
        handle = time_emb.register_forward_hook(lambda module, args, output: path)
        try:
            return score(_repeat(sample, len(path)))
        finally:
            handle.remove()

    with torch.enable_grad():
        attributions, delta = IntegratedGradients(forward).attribute(
            features, baselines=torch.zeros_like(features), target=target, n_steps=n_steps,
            internal_batch_size=rows_per_forward(L), return_convergence_delta=True)
    return attributions.sum(dim=-1)[0].cpu().numpy(), float(delta[0])


def occlusion_groups(ids: np.ndarray, ages: np.ndarray, anchor_age: float,
                     token_group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(code groups [L], window groups [L]) of one window for ablation; -1 = never dropped.

    code groups: every copy of a code is one group, and a sex or static token is a group of
    its own (both by token id); the start token and structural tokens are never dropped.
    window groups: the code events (no sex or static token: they have no time) by their time
    window before the anchor (TIME_BIN_EDGES, in days); all -1 without an anchor (NaN)."""
    group = token_group[ids]
    code_groups = np.where(group >= 0, ids, -1)
    window_groups = np.full(len(ids), -1)
    if np.isfinite(anchor_age):
        before = anchor_age - ages
        timed = (group == CODE) & np.isfinite(before) & (before >= 0)
        window_groups[timed] = np.searchsorted(TIME_BIN_EDGES, before[timed], side="right") - 1
    return code_groups, window_groups


def _kept_rows(sample: dict[str, torch.Tensor], kept: torch.Tensor) -> dict[str, torch.Tensor]:
    """The window with the positions where kept [n, L] is False dropped, one row per row of
    kept: the kept positions move to the front in order and the dropped ones behind them as
    padding (attention mask 0). Attention is causal and the scorers read real positions only,
    so this equals the shorter window. Masking in place would not: the backbone has no
    key-padding mask, so later positions would still attend to a masked one."""
    n = kept.size(0)
    order = torch.argsort((~kept).long(), dim=1, stable=True)       # kept positions first, in order
    rows = {key: v.expand(n, -1).gather(1, order) for key, v in sample.items()}
    rows["attention_mask"] = kept.gather(1, order).to(sample["attention_mask"].dtype)
    return rows


def _group_forward(score, sample: dict[str, torch.Tensor], groups: np.ndarray):
    """(forward, droppable, index): forward(keep [n, G]) -> score of the window with the groups
    whose keep is 0 dropped; groups [L] holds each position's group id (-1 = always kept);
    droppable the positions of a group, index their group numbered 0..G-1 (in id order)."""
    droppable = np.flatnonzero(groups >= 0)
    index = np.unique(groups[droppable], return_inverse=True)[1]
    device = sample["input_ids"].device
    positions = torch.as_tensor(droppable, device=device)
    group_of = torch.as_tensor(index, device=device)
    L = sample["input_ids"].size(1)

    def forward(keep: torch.Tensor) -> torch.Tensor:
        kept = torch.ones(keep.size(0), L, dtype=torch.bool, device=device)
        kept[:, positions] = keep[:, group_of] != 0
        return score(_kept_rows(sample, kept))
    return forward, droppable, index


@torch.no_grad()
def ablation(score, sample: dict[str, torch.Tensor], groups: np.ndarray) -> np.ndarray:
    """[k, L]: per output column of score, the output minus its value with the position's group
    dropped from the window, on every position of the group; NaN on the positions that are
    never dropped (groups -1).

    Captum's FeatureAblation on a keep vector over the groups (1 = kept, baseline 0 =
    dropped), every output column at once (one pass serves every target)."""
    L = sample["input_ids"].size(1)
    k = score(sample).size(1)
    scores = np.full((k, L), np.nan)
    forward, droppable, index = _group_forward(score, sample, groups)
    if len(droppable) == 0:
        return scores
    n_groups = int(index.max()) + 1
    device = sample["input_ids"].device
    by_group = FeatureAblation(forward).attribute(
        torch.ones(1, n_groups, device=device), baselines=0.0, target=None,
        feature_mask=torch.arange(n_groups, device=device).unsqueeze(0),
        perturbations_per_eval=rows_per_forward(L))                                   # [k, G]
    scores[:, droppable] = by_group.reshape(k, n_groups).cpu().numpy()[:, index]
    return scores


@torch.no_grad()
def readout_attention(backbone, sample: dict[str, torch.Tensor], pooling: str,
                      pool_score: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray]:
    """([L, T] readout attention per layer, [T] uniform reference) of one window of T real
    positions; pooling is how the output reads the positions (pipeline 06: the head's pooling,
    pool_score its learned weights for 'attention'; pipeline 03: 'last', the position that
    predicts the next event).

    The readout attention on position j in layer l is sum_t r_t A_l[t, j]: A_l is the layer's
    causal attention averaged over its heads, and r_t how much query position t feeds what the
    output reads. Every row of A_l sums to 1 over the keys its query sees, so the readout
    attention sums to 1. The uniform reference is the same sum with every query spreading its
    attention evenly over what it sees. The backbone's attention capture is restored afterwards."""
    was_capturing = backbone.store_attn
    backbone.enable_attention_capture(True)
    try:
        hidden = backbone(sample, hidden_only=True)["hidden_states"][0]                  # [T, D]
        attn = torch.stack([m[0].mean(dim=0) for m in backbone.get_attention_maps()])    # [L, T, T]
    finally:
        backbone.enable_attention_capture(was_capturing)
    T = hidden.size(0)
    if pooling == "last":
        r = torch.zeros(T, device=hidden.device)
        r[-1] = 1.0
    elif pooling == "attention":
        r = (hidden @ pool_score).softmax(dim=0)
    else:                                                      # mean; max has no single weight
        r = torch.full((T,), 1.0 / T, device=hidden.device)
    uniform = (torch.ones(T, T, device=hidden.device).tril()
               / torch.arange(1, T + 1, device=hidden.device).unsqueeze(1))
    return (r @ attn).float().cpu().numpy(), (r @ uniform).float().cpu().numpy()


# ============================================================================ #
# Faithfulness checks of one prediction
# ============================================================================ #
def randomised_copy(model, modules) -> torch.nn.Module:
    """A copy of model whose modules (given as functions of the copy, e.g. lambda m: m.head)
    are re-initialised with PyTorch's default initialisation, seeded, without touching the
    global random state; the original model is left as it is (model randomisation test,
    Adebayo et al., 2018)."""
    twin = copy.deepcopy(model)
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(SEED)
        for get in modules:
            for module in get(twin).modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
    return twin.eval()


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rank correlation of a and b; NaN with fewer than 3 values or a constant one."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


@torch.no_grad()
def faithfulness(score, sample: dict[str, torch.Tensor], code_groups: np.ndarray, target: int,
                 ig: np.ndarray, occlusion: np.ndarray, ig_randomised: np.ndarray,
                 rng: np.random.Generator) -> dict:
    """The checks of one prediction's code attributions, in the code groups (every copy of a
    code, a sex or static token): ig and ig_randomised are Integrated Gradients per position
    (of the model and of its randomised copy), occlusion the code-level occlusion per position.

      deletion_<method>_<k>  the output minus its value with the method's top k groups dropped
                             (method: integrated_gradients, occlusion, random; k: DELETION_K)
      agreement              Spearman of the groups' IG and occlusion scores
      randomisation          Spearman of the groups' IG for the model and its randomised copy
      infidelity_<method>    Captum's infidelity (normalised) of the groups' scores against
                             dropping random sets of groups (each kept with probability 1/2)
    A group's IG is the sum over its positions, its occlusion the value on its positions."""
    forward, droppable, index = _group_forward(lambda rows: score(rows)[:, [target]], sample, code_groups)
    out = {}
    if len(droppable) == 0:
        return out
    n_groups = int(index.max()) + 1
    per_group = {name: np.bincount(index, weights=values[droppable], minlength=n_groups)
                 for name, values in (("integrated_gradients", ig), ("randomised", ig_randomised))}
    per_group["occlusion"] = np.zeros(n_groups)
    per_group["occlusion"][index] = occlusion[droppable]

    device = sample["input_ids"].device
    full = forward(torch.ones(1, n_groups, device=device))[0, 0]
    orders = {"integrated_gradients": np.argsort(-per_group["integrated_gradients"], kind="stable"),
              "occlusion": np.argsort(-per_group["occlusion"], kind="stable"),
              "random": rng.permutation(n_groups)}
    for method, order in orders.items():
        keep = torch.ones(len(DELETION_K), n_groups, device=device)
        for row, k in enumerate(DELETION_K):
            keep[row, torch.as_tensor(order[:k], device=device)] = 0
        changes = (full - forward(keep)[:, 0]).cpu().numpy()
        for k, change in zip(DELETION_K, changes):
            out[f"deletion_{method}_{k}"] = float(change)
    out["agreement"] = _spearman(per_group["integrated_gradients"], per_group["occlusion"])
    out["randomisation"] = _spearman(per_group["integrated_gradients"], per_group["randomised"])

    generator = torch.Generator(device=device).manual_seed(int(rng.integers(2 ** 31)))
    state = generator.get_state()

    def drop_random(inputs):
        """(perturbation, perturbed inputs): every group dropped with probability 1/2."""
        dropped = (torch.rand(inputs.shape, generator=generator, device=device) < 0.5).to(inputs.dtype)
        return inputs * dropped, inputs * (1 - dropped)

    for method in ("integrated_gradients", "occlusion"):
        generator.set_state(state)             # both methods meet the same perturbations
        out[f"infidelity_{method}"] = float(infidelity(
            forward, drop_random, torch.ones(1, n_groups, device=device),
            torch.as_tensor(per_group[method], dtype=torch.float32, device=device).unsqueeze(0),
            target=0, n_perturb_samples=INFIDELITY_SAMPLES, normalize=True)[0])
    return out


# ============================================================================ #
# The per-position rows
# ============================================================================ #
class AttributionWriter:
    """token_attributions.parquet, written in chunks: add() takes one prediction's columns
    (equal-length arrays) and every CHUNK_ROWS rows the buffered predictions are appended as a
    row group, so memory stays bounded however many predictions are explained. close()
    writes the rest (an empty file when nothing was added)."""

    CHUNK_ROWS = 500_000

    def __init__(self, path):
        self.path = path
        self._parts: list[pd.DataFrame] = []
        self._buffered = 0
        self._writer = None
        self.n_rows = 0

    def add(self, columns: dict) -> None:
        part = pd.DataFrame(columns)
        self._parts.append(part)
        self._buffered += len(part)
        if self._buffered >= self.CHUNK_ROWS:
            self._flush()

    def _flush(self) -> None:
        if not self._parts:
            return
        table = pa.Table.from_pandas(pd.concat(self._parts, ignore_index=True), preserve_index=False)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.path, table.schema)
        self._writer.write_table(table.cast(self._writer.schema))
        self.n_rows += table.num_rows
        self._parts, self._buffered = [], 0

    def close(self) -> None:
        self._flush()
        if self._writer is None:
            pd.DataFrame().to_parquet(self.path, index=False)
        else:
            self._writer.close()
