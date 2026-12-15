r"""Training objectives and recipes for the DFlash-family block drafters.

The default objective is ``controlled_ce``: the decay-weighted block CE that
every pre-recipe run in this repo used. ``upstream_two_stage`` ports the
upstream AngelSpec DFly training recipe (Tencent/AngelSpec @ d3412bed — the
loss ops are the MIT-licensed LightSeek Foundation code, see
``docs/upstream/dfly.md``):

* stage 1 cold start: the LK acceptance-rate distillation loss with D-PACE
  position weighting and **no CE**;
* stage 2: D-PACE-weighted block CE **plus** the end-to-end multi-step TV term.

Formulas (p = teacher, q = student, per supervised slot; ``sg`` = stop-grad):

.. math::
    \mathrm{TV} = \tfrac12 \sum_i |p_i - q_i|, \qquad
    \mathrm{KL} = \sum_i p_i (\log p_i - \log q_i)

    \mathrm{LK_{hybrid}} = \lambda\,\mathrm{KL} + (1-\lambda)\,\mathrm{TV},
    \quad \lambda = \exp(-\eta \cdot sg(1 - \mathrm{TV}))

    \mathrm{LK_{alpha}} = -\log \sum_i \min(p_i, q_i)

    w_j^{\mathrm{dpace}} = \sum_{t \ge j} \prod_{s \le t}
        \bigl((1-\alpha)\,c_s + \alpha\bigr), \quad c_s = sg\,e^{-\mathrm{CE}_s}

    \alpha_j = \sum_i \min(p_{j,i}, q_{j,i}), \qquad
    L_{\mathrm{e2e}} = 1 - \frac{1}{\Gamma}\sum_{j=1}^{\Gamma}
        \prod_{i \le j} \alpha_i

The recipe is selected with ``algorithm.train_recipe`` (a name or a mapping
``{name, cold_start_fraction}``). It is supported by the algorithms that share
the block-CE trainer core (``dflash``, ``dflare``, ``dfly``); the other
algorithms reject it instead of silently ignoring it. Both upstream stages
consume the target's final hidden states as the teacher signal, so a recipe run
requires ``capture.store_final_hidden=true`` and a feature store with
``stores_final_hidden=true``.

Everything here is intentionally pure math + config resolution; the trainer
module (``vlm_dflash.dflash.trainer_core``) projects the teacher logits lazily
through :class:`TeacherLogitsStream` and applies the loss. All loss arithmetic
runs in fp32 in bounded chunks. By default the teacher projection is replayed
in backward. The optional path retains the state needed by each operator and
keeps the actual loss reduction and scaling in autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import runtime
from .recipe_ops import TokenNLL, compact_overlap, compiled_chunk

__all__ = [
    "CONFIDENCE_LOGITS_AUX_KEY",
    "RECIPE_ALGORITHMS",
    "RECIPE_SCHEME_VERSION",
    "RECIPE_SUPPORT",
    "RecipeStage",
    "ResolvedRecipe",
    "TeacherLogitsStream",
    "dpace_position_weights",
    "e2e_tv_term",
    "gather_teacher_logits",
    "lk_per_position",
    "lk_term",
    "per_slot_nll",
    "plan_recipe_knobs",
    "recipe_loss",
    "resolve_recipe",
]

#: Version tag for the recipe block inside the training-plan digest.
RECIPE_SCHEME_VERSION = "vlm-dflash-recipe-v1"

#: Recipe name -> the algorithms whose trainer supports it. This is the single
#: supports-matrix: selecting a recipe outside its list fails loud in
#: :func:`resolve_recipe` instead of being silently ignored. Extend it only
#: together with trainer-side support and tests.
RECIPE_SUPPORT: dict[str, tuple[str, ...]] = {
    "controlled_ce": ("dflash", "dflare", "dfly"),
    "upstream_two_stage": ("dflash", "dflare", "dfly"),
    "upstream_dspark": ("dspark",),
}

#: Every algorithm that accepts at least one recipe (derived view of
#: :data:`RECIPE_SUPPORT`, for messages and compatibility checks).
RECIPE_ALGORITHMS = tuple(
    sorted({algorithm for algorithms in RECIPE_SUPPORT.values() for algorithm in algorithms})
)

#: Algorithm-internal aux-metrics key (underscore prefix: stripped before
#: logging) through which a trainer passes the supervised-slot confidence
#: logits into the shared recipe loss, which trains the confidence head against
#: the analytic acceptance target computed from the same teacher chunk stream.
CONFIDENCE_LOGITS_AUX_KEY = "_confidence_logits"

# Chunk sizes for the fp32 loss arithmetic (rows of positions / blocks per
# chunk). Bounds the transient fp32 memory at full vocab (~152k) without
# changing any math.
LK_CHUNK_ROWS = 1024
E2E_CHUNK_BLOCKS = 128


@dataclass(frozen=True)
class RecipeStage:
    """One resolved training stage: loss coefficients + position weighting."""

    name: str
    weighting: str  # "decay" | "dpace"
    ce_coef: float
    lk_coef: float
    e2e_tv_coef: float
    lk_loss_type: str = "hybrid"
    lk_eta: float = 3.0
    dpace_alpha: float = 0.5
    #: Weight of the confidence BCE term trained against the analytic
    #: acceptance rate (0 disables it).
    confidence_coef: float = 0.0

    def as_dict(self) -> dict:
        record = {
            "name": self.name,
            "weighting": self.weighting,
            "ce_coef": float(self.ce_coef),
            "lk_coef": float(self.lk_coef),
            "e2e_tv_coef": float(self.e2e_tv_coef),
            "lk_loss_type": self.lk_loss_type,
            "lk_eta": float(self.lk_eta),
            "dpace_alpha": float(self.dpace_alpha),
        }
        # Emitted only when selected, so plans of runs that never use the
        # confidence objective keep their recorded digests byte-identical
        # (their checkpoints stay exactly resumable).
        if self.confidence_coef:
            record["confidence_coef"] = float(self.confidence_coef)
        return record


@dataclass(frozen=True)
class ResolvedRecipe:
    """A resolved recipe: stages plus the stage boundary (as a fraction)."""

    name: str
    stages: tuple[RecipeStage, ...]
    cold_start_fraction: float
    needs_teacher: bool

    def split_step(self, total_steps: int) -> int:
        """Step at which stage 2 starts (0 = skip stage 1, total = skip stage 2)."""
        total = max(1, int(total_steps))
        return min(total, max(0, int(round(self.cold_start_fraction * total))))

    def stage_index(self, step: int, total_steps: int) -> int:
        if len(self.stages) == 1:
            return 0
        return 0 if int(step) < self.split_step(total_steps) else 1

    def stage_of(self, step: int, total_steps: int) -> RecipeStage:
        return self.stages[self.stage_index(step, total_steps)]

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "scheme": RECIPE_SCHEME_VERSION,
            "cold_start_fraction": float(self.cold_start_fraction),
            "needs_teacher": bool(self.needs_teacher),
            "stages": [stage.as_dict() for stage in self.stages],
        }


def _controlled_ce() -> ResolvedRecipe:
    return ResolvedRecipe(
        name="controlled_ce",
        stages=(
            RecipeStage(
                name="decayed_ce", weighting="decay", ce_coef=1.0, lk_coef=0.0, e2e_tv_coef=0.0
            ),
        ),
        cold_start_fraction=1.0,
        needs_teacher=False,
    )


def _upstream_two_stage(cold_start_fraction: float) -> ResolvedRecipe:
    if not 0.0 <= cold_start_fraction <= 1.0:
        raise ValueError(
            "algorithm.train_recipe.cold_start_fraction must be in [0, 1], got "
            f"{cold_start_fraction!r}."
        )
    return ResolvedRecipe(
        name="upstream_two_stage",
        stages=(
            RecipeStage(
                name="cold_start_lk_dpace",
                weighting="dpace",
                ce_coef=0.0,
                lk_coef=1.0,
                e2e_tv_coef=0.0,
                lk_loss_type="hybrid",
                lk_eta=3.0,
                dpace_alpha=0.5,
            ),
            RecipeStage(
                name="e2e_tv",
                weighting="dpace",
                ce_coef=1.0,
                lk_coef=0.0,
                e2e_tv_coef=1.0,
                dpace_alpha=0.5,
            ),
        ),
        cold_start_fraction=float(cold_start_fraction),
        needs_teacher=True,
    )


def _upstream_dspark(confidence_coef: float) -> ResolvedRecipe:
    """The upstream speculators DSpark default objective (single stage).

    Distils the block logits against the target's next-token distribution with
    the plain forward KL (``kl_div`` weight 1.0 in speculators
    ``TrainConfig._resolve_derived_defaults``) and trains the confidence head
    against the analytic acceptance rate ``sum_v min(p, q) = 1 - TV`` (their
    ``compute_metrics``), both position-decayed. The teacher distribution is
    reconstructed on demand from the target's final hidden states through the
    frozen output head (``TeacherLogitsStream``); the drafter's live
    probabilities enter the confidence target at every step, so it is computed
    dynamically and never cached as a fixed feature.
    """
    if confidence_coef < 0.0:
        raise ValueError(
            "algorithm.train_recipe.confidence_coef must be >= 0, got "
            f"{confidence_coef!r}."
        )
    return ResolvedRecipe(
        name="upstream_dspark",
        stages=(
            RecipeStage(
                name="verifier_kl_confidence",
                weighting="decay",
                ce_coef=0.0,
                lk_coef=1.0,
                e2e_tv_coef=0.0,
                lk_loss_type="kl",
                confidence_coef=float(confidence_coef),
            ),
        ),
        cold_start_fraction=1.0,
        needs_teacher=True,
    )


_RECIPE_BUILDERS = {
    "controlled_ce": lambda options: _controlled_ce(),
    "upstream_two_stage": lambda options: _upstream_two_stage(
        float(options.get("cold_start_fraction", 0.5))
    ),
    "upstream_dspark": lambda options: _upstream_dspark(
        float(options.get("confidence_coef", 1.0))
    ),
}

#: Option keys each recipe mapping may carry besides ``name``.
_RECIPE_ALLOWED_OPTIONS: dict[str, tuple[str, ...]] = {
    "controlled_ce": (),
    "upstream_two_stage": ("cold_start_fraction",),
    "upstream_dspark": ("confidence_coef",),
}


def resolve_recipe(cfg: dict, algorithm_name: str) -> ResolvedRecipe | None:
    """Resolve ``algorithm.train_recipe`` for ``algorithm_name`` (or ``None``).

    Bounded schema: unknown recipe names, unknown option keys and recipe /
    algorithm pairs outside :data:`RECIPE_SUPPORT` all fail loud, so a config
    can never ask for an objective the run would silently not train.
    """
    algorithm_cfg = cfg.get("algorithm") if isinstance(cfg, dict) else None
    if not isinstance(algorithm_cfg, dict):
        return None
    block = algorithm_cfg.get("train_recipe")
    if block is None:
        return None
    if isinstance(block, str):
        name, options = block, {}
    elif isinstance(block, dict):
        options = {key: value for key, value in block.items() if key != "name"}
        name = block.get("name")
    else:
        raise ValueError(
            "algorithm.train_recipe must be a recipe name or a mapping {name, cold_start_fraction}; "
            f"got {type(block).__name__}."
        )
    if not isinstance(name, str) or name not in _RECIPE_BUILDERS:
        raise ValueError(
            f"algorithm.train_recipe has unknown recipe name {name!r}; supported: "
            f"{sorted(_RECIPE_BUILDERS)}."
        )
    supported_here = sorted(
        recipe for recipe, algorithms in RECIPE_SUPPORT.items() if algorithm_name in algorithms
    )
    if name not in supported_here:
        raise ValueError(
            f"algorithm.train_recipe {name!r} is not supported for algorithm={algorithm_name!r}; "
            f"that algorithm supports: {supported_here or 'no recipes'}. The supports-matrix is "
            "RECIPE_SUPPORT in vlm_dflash/objectives.py — a pairing is only added together with "
            "trainer-side support and tests."
        )
    allowed = _RECIPE_ALLOWED_OPTIONS[name]
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(
            f"algorithm.train_recipe for {name!r} has unsupported keys {unknown}; supported: "
            f"{sorted(allowed)}."
        )
    return _RECIPE_BUILDERS[name](options)


def plan_recipe_knobs(cfg: dict, algorithm_name: str) -> dict:
    """Plan-digest fragment for ``algorithm.train_recipe`` ({} when unset).

    The fragment is only emitted when the config selects a recipe, so plans of
    runs that never mention the key keep their pre-recipe digests byte-identical
    (their recorded checkpoints stay exactly resumable).
    """
    recipe = resolve_recipe(cfg, algorithm_name)
    if recipe is None:
        return {}
    return {"train_recipe": recipe.as_dict()}


def assert_recipe_capture(
    recipe: ResolvedRecipe | None, cfg: dict, *, algorithm_name: str
) -> None:
    """Fail loud when a recipe needs the teacher signal but capture is off."""
    if recipe is None or not recipe.needs_teacher:
        return
    capture = cfg.get("capture") or {}
    if not bool(capture.get("store_final_hidden", False)):
        raise ValueError(
            f"algorithm={algorithm_name} train_recipe={recipe.name!r} distills the target "
            "distribution, which requires capture.store_final_hidden=true so the target's final "
            "hidden states (the teacher signal) reach the trainer."
        )


# --------------------------------------------------------------------------- #
# loss math (exact ports of the upstream formulas)
# --------------------------------------------------------------------------- #


def dpace_position_weights(confidences: torch.Tensor, alpha: float) -> torch.Tensor:
    """Detached D-PACE continuation-value weights from per-position confidences.

    Exact port of ``angelspec.models.dflash._dpace_position_weights``: with
    ``s_j = (1-alpha) c_j + alpha`` the weight of position *j* is the suffix sum
    of the prefix products, ``w_j = Σ_{t ≥ j} Π_{s ≤ t} s_s`` — high weights
    early in the block, decaying with depth.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"dpace_alpha must be in [0, 1], got {alpha!r}")
    with torch.no_grad():
        smoothed = (1.0 - alpha) * confidences.float() + alpha
        prefix_products = torch.cumprod(smoothed, dim=-1)
        weights = torch.flip(
            torch.cumsum(torch.flip(prefix_products, dims=[-1]), dim=-1), dims=[-1]
        )
    return weights.to(dtype=confidences.dtype)


def _tv_kl(student_chunk: torch.Tensor, teacher_chunk: torch.Tensor):
    """fp32 ``(tv, kl)`` for one chunk of positions (``[rows, V]``)."""
    t = teacher_chunk.float()
    s = student_chunk.float()
    s_logp = F.log_softmax(s, dim=-1)
    q = s_logp.exp()
    p = F.softmax(t, dim=-1)
    tv = 0.5 * (p - q).abs().sum(dim=-1)
    eps = 1e-9
    kl = (p * (p.clamp_min(eps).log() - s_logp)).sum(dim=-1)
    return tv, kl


def _checkpoint_tv_kl(student, teacher):
    # Inductor rematerializes probabilities. If compilation is disabled or
    # falls back to eager execution, keep that memory bound explicitly.
    if torch.compiler.is_compiling():
        return _tv_kl(student, teacher)
    return checkpoint(_tv_kl, student, teacher, use_reentrant=False)


def _compiled_tv_kl(*, precompute=False):
    """Only the path retaining teacher logits needs an inner checkpoint."""
    return compiled_chunk(_checkpoint_tv_kl if precompute else _tv_kl)


def lk_per_position(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    loss_type: str,
    eta: float,
    return_accept: bool = False,
    tv_kl_impl=None,
):
    """Per-position acceptance-family loss ``[rows]`` (chunked; fp32 arithmetic).

    ``loss_type`` selects the per-position objective:

    - ``"alpha"`` / ``"hybrid"``: the DFly upstream LK losses;
    - ``"kl"``: pure forward ``KL(p_teacher || p_student)`` — the speculators
      DSpark default loss (``kl_div_loss`` in ``speculators/losses/eager.py``,
      full-vocab semantics, no top-k truncation);
    - ``"tv"``: pure total variation ``0.5 * |p - q|_1``.

    With ``return_accept=True`` the chunk also yields the per-position
    distributional acceptance rate ``sum_v min(p, q) = 1 - TV`` (fp32,
    detached — the analytic confidence target of the upstream DSpark
    objective).
    """
    rows = student_logits.shape[0]
    impl = tv_kl_impl if tv_kl_impl is not None else _tv_kl
    out = []
    accepts = [] if return_accept else None
    for start in range(0, rows, LK_CHUNK_ROWS):
        stop = min(rows, start + LK_CHUNK_ROWS)
        tv, kl = impl(student_logits[start:stop], teacher_logits[start:stop])
        if loss_type == "alpha":
            ell = -torch.log((1.0 - tv).clamp_min(1e-10))
        elif loss_type == "hybrid":
            lam = torch.exp(-eta * (1.0 - tv).detach().clamp(0.0, 1.0))
            ell = lam * kl + (1.0 - lam) * tv
        elif loss_type == "kl":
            ell = kl
        elif loss_type == "tv":
            ell = tv
        else:
            raise ValueError(
                f"unknown lk_loss_type {loss_type!r}; expected 'alpha', 'hybrid', 'kl' or 'tv'."
            )
        out.append(ell)
        if accepts is not None:
            accepts.append((1.0 - tv).detach())
    ell_all = torch.cat(out, dim=0) if len(out) > 1 else out[0]
    if accepts is None:
        return ell_all
    accept_all = torch.cat(accepts, dim=0) if len(accepts) > 1 else accepts[0]
    return ell_all, accept_all


def _chunked_mean(student, width, denom, score, *, checkpoint_chunks, metrics=None):
    """One split joins disjoint gradients once. Preserve the scalar reduction order."""
    total = student.new_zeros((), dtype=torch.float32)
    replay = checkpoint_chunks and torch.is_grad_enabled() and student.requires_grad
    for start, chunk in zip(range(0, len(student), width), student.split(width)):
        if replay:
            loss, metric = checkpoint(score, chunk, start, use_reentrant=False)
        else:
            loss, metric = score(chunk, start)
        total = total + loss
        if metrics is not None:
            metrics[start] = metric
    return total / denom


def lk_term(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    *,
    loss_type: str,
    eta: float,
    teacher_chunk_fn=None,
    accept_out: dict | None = None,
    tv_kl_impl=None,
    precompute: bool = False,
) -> torch.Tensor:
    """Weighted-mean LK term over the flat supervised slots.

    The teacher distribution arrives either as one full ``[rows, V]`` tensor
    or lazily through ``teacher_chunk_fn(start, stop) -> [rows, V]`` (the
    trainer's :class:`TeacherLogitsStream`). The default replays each chunk
    on demand. With ``precompute`` all projected teacher chunks are retained
    for backward outside the activation checkpoint.
    ``accept_out`` collects detached acceptance rates for the confidence head.

    ``tv_kl_impl`` overrides the fp32 TV/KL chunk arithmetic (default: the
    eager ``_tv_kl``); the trainer passes the compiled variant for stages that
    opted in (see :func:`_compiled_tv_kl`).
    """
    if (teacher_logits is None) == (teacher_chunk_fn is None):
        raise ValueError("pass exactly one of teacher_logits / teacher_chunk_fn.")
    flat_w = weights.reshape(-1)
    denom = flat_w.sum().clamp_min(1e-6).to(torch.float32)

    if precompute and tv_kl_impl is None:
        tv_kl_impl = _checkpoint_tv_kl

    def score(chunk, start):
        stop = start + len(chunk)
        teacher = teacher_chunk_fn(start, stop) if teacher_chunk_fn is not None else teacher_logits[start:stop]
        result = lk_per_position(
            chunk, teacher, loss_type=loss_type, eta=eta,
            return_accept=accept_out is not None, tv_kl_impl=tv_kl_impl,
        )
        ell, accept = result if accept_out is not None else (result, None)
        return (ell * flat_w[start:stop]).sum(), accept

    return _chunked_mean(
        student_logits, LK_CHUNK_ROWS, denom, score, checkpoint_chunks=not precompute, metrics=accept_out
    )


def _overlap(student, teacher):
    t = torch.softmax(teacher.float(), dim=-1)
    s = torch.softmax(student.float(), dim=-1)
    return torch.minimum(t, s).sum(dim=-1)


def e2e_tv_term(
    student_logits_pb: torch.Tensor,
    teacher_logits_pb: torch.Tensor | None = None,
    valid_mask_pb: torch.Tensor | None = None,
    *,
    teacher_chunk_fn=None,
    precompute: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """End-to-end multi-step TV loss + detached accepted length.

    ``student`` / ``teacher`` are ``[B, n, S, V]``; ``valid_mask_pb`` is the
    ``[B, n, S]`` slot mask (masked slots act as identity in the prefix chain,
    so a per-block accepted length only advances over supervised slots).
    Chunked over blocks; returns ``(loss, accept_length)`` scalars. The teacher
    side may also be a lazy ``teacher_chunk_fn(row_start, row_stop)`` over flat
    slot rows (``block * S + slot``), which is how the trainer avoids
    materializing the full teacher tensor.

    ``precompute`` keeps the teacher projection out of backward.
    """
    loss, accepted, _ = _block_terms(
        student_logits_pb, teacher_logits_pb, valid_mask_pb, teacher_chunk_fn, precompute
    )
    return loss, accepted


def _block_terms(student_logits_pb, teacher_logits_pb, valid_mask_pb, teacher_chunk_fn, precompute, targets=None):
    """Compute TV and optionally NLL on the same split so their gradients meet per chunk."""
    if (teacher_logits_pb is None) == (teacher_chunk_fn is None):
        raise ValueError("pass exactly one of teacher_logits_pb / teacher_chunk_fn.")
    bsz, nblocks, slots, _ = student_logits_pb.shape
    blocks = bsz * nblocks
    student_flat = student_logits_pb.reshape(blocks, slots, -1)
    teacher_flat = None if teacher_chunk_fn is not None else teacher_logits_pb.reshape(blocks, slots, -1)
    mask_flat = valid_mask_pb.reshape(blocks, slots).float()

    counts = mask_flat.sum(dim=-1)
    valid = (counts > 0).float()
    denom = valid.sum().clamp_min(1.0)

    # Interleave the two forwards so autograd can release a chunk's CE
    # gradient as soon as its TV contribution arrives.
    overlap = _overlap
    nll_chunks = []
    labels = None
    if precompute and torch.is_grad_enabled() and student_flat.requires_grad:
        if student_flat.is_cuda:
            overlap = compact_overlap
            if targets is not None:
                labels = targets.flatten(0, 1)
        else:
            overlap = partial(checkpoint, _overlap, use_reentrant=False)

    def score(chunk, start):
        stop = start + len(chunk)
        if labels is not None:
            nll_chunks.append(TokenNLL.apply(chunk.flatten(0, 1), labels[start:stop].flatten()))
        if teacher_chunk_fn is not None:
            teacher = teacher_chunk_fn(start * slots, stop * slots).view_as(chunk)
        else:
            teacher = teacher_flat[start:stop]
        alpha = overlap(chunk, teacher)
        mask = mask_flat[start:stop]
        prefix = torch.cumprod(alpha * mask + (1.0 - mask), dim=-1)
        accepted = (prefix * mask).sum(dim=-1)
        loss = 1.0 - accepted / counts[start:stop].clamp_min(1.0)
        keep = valid[start:stop]
        return (loss * keep).sum(), (accepted.detach() * keep).sum()

    accepted = {}
    loss = _chunked_mean(
        student_flat, E2E_CHUNK_BLOCKS, denom, score, checkpoint_chunks=not precompute, metrics=accepted
    )
    nll = torch.cat(nll_chunks).view_as(targets) if nll_chunks else None
    return loss, sum(accepted.values()) / denom, nll


def per_slot_nll(
    student_logits: torch.Tensor, target_ids: torch.Tensor, *, chunk_rows: int = LK_CHUNK_ROWS
) -> torch.Tensor:
    """fp32 per-slot NLL ``[B, n, S]`` (chunked over positions)."""
    shape = target_ids.shape
    flat_logits = student_logits.reshape(-1, student_logits.size(-1))
    flat_targets = target_ids.reshape(-1)
    out = [
        F.cross_entropy(logits.float(), labels, reduction="none")
        for logits, labels in zip(flat_logits.split(chunk_rows), flat_targets.split(chunk_rows), strict=True)
    ]
    nll = torch.cat(out, dim=0) if len(out) > 1 else out[0]
    return nll.view(shape)


def recipe_loss(
    stage: RecipeStage,
    *,
    student_logits: torch.Tensor,
    target_ids: torch.Tensor,
    block_mask: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    teacher_chunk_fn=None,
    loss_decay_gamma: float | None,
    confidence_logits: torch.Tensor | None = None,
    compile_tv_kl: bool = False,
    precompute: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Loss for one recipe stage + logging components.

    ``student_logits`` ``[B, n, S, V]`` (supervised slots only), ``target_ids``
    ``[B, n, S]``, ``block_mask`` ``[B, n, S]`` float (no objective weighting),
    and the teacher distribution as either ``teacher_logits`` ``[B, n, S, V]``
    (materialized) or ``teacher_chunk_fn(row_start, row_stop)`` over flat slot
    rows (lazy; the trainer's :class:`TeacherLogitsStream`). Any stage whose
    ``lk_coef`` or ``e2e_tv_coef`` is non-zero requires the teacher; pass
    exactly one of the two forms.

    ``confidence_coef > 0`` additionally trains a confidence head: pass its
    per-slot logits as ``confidence_logits`` ``[B, n, S]``. The BCE target is
    the analytic acceptance rate ``sum_v min(p_student, p_teacher)`` computed
    from the very same teacher chunks and the *current* student logits
    (detached) — exactly the upstream DSpark confidence objective, which is why
    it must be computed here, per step, next to the distribution term, and
    never cached as a fixed feature.

    ``compile_tv_kl`` (opt-in, default off) routes stages that need
    ``_tv_kl`` through its compiled variant; stages whose objective does not
    use it are unaffected by construction. With ``precompute``, the
    backward reuses teacher information saved during the forward pass.
    """
    if (
        stage.ce_coef <= 0.0
        and stage.lk_coef <= 0.0
        and stage.e2e_tv_coef <= 0.0
        and stage.confidence_coef <= 0.0
    ):
        raise ValueError(f"recipe stage {stage.name!r} has no active loss term.")
    mask = block_mask.to(torch.float32)
    if stage.confidence_coef > 0.0:
        if stage.lk_coef <= 0.0:
            raise ValueError(
                f"recipe stage {stage.name!r} trains the confidence head but has no distribution "
                "term: the analytic acceptance target is computed from the same teacher chunk "
                "stream as the KL/TV term, so at least one of them must be active in this stage."
            )
        if confidence_logits is None:
            raise ValueError(
                f"recipe stage {stage.name!r} trains a confidence head (confidence_coef="
                f"{stage.confidence_coef}); pass the per-slot logits as confidence_logits."
            )
        if tuple(confidence_logits.shape) != tuple(block_mask.shape):
            raise ValueError(
                "confidence_logits must have the same [B, n, S] shape as block_mask; got "
                f"{tuple(confidence_logits.shape)} vs {tuple(block_mask.shape)}."
            )

    needs_teacher = stage.lk_coef > 0.0 or stage.e2e_tv_coef > 0.0 or stage.confidence_coef > 0.0
    if needs_teacher and teacher_logits is None and teacher_chunk_fn is None:
        raise ValueError(
            f"recipe stage {stage.name!r} needs the target's final hidden states as the teacher "
            "signal, but the batch carries none: enable capture.store_final_hidden=true and train "
            "from a feature store with stores_final_hidden=true (or run online capture with it on)."
        )
    if teacher_logits is not None and teacher_chunk_fn is not None:
        raise ValueError("pass exactly one of teacher_logits / teacher_chunk_fn to recipe_loss.")

    nll = None
    if stage.e2e_tv_coef > 0.0:
        e2e, accept_len, nll = _block_terms(
            student_logits, teacher_logits, mask, teacher_chunk_fn, precompute,
            targets=target_ids if stage.ce_coef > 0 else None,
        )

    if nll is None and (stage.ce_coef > 0.0 or stage.weighting == "dpace"):
        # D-PACE only consumes detached confidences. Avoid retaining every
        # FP32 log-softmax chunk when the stage does not train on CE.
        nll = per_slot_nll(student_logits if stage.ce_coef > 0 else student_logits.detach(), target_ids)

    if stage.weighting == "dpace":
        confidences = torch.exp(-nll.detach())
        position_weights = dpace_position_weights(confidences, stage.dpace_alpha)
        weights = mask * position_weights
    elif stage.weighting == "decay":
        gamma = 7.0 if loss_decay_gamma is None else float(loss_decay_gamma)
        depth = torch.exp(-torch.arange(mask.size(-1), device=mask.device, dtype=torch.float32) / gamma)
        weights = mask * depth.view(1, 1, -1)
    else:
        raise ValueError(f"unknown stage weighting {stage.weighting!r}.")
    denom = weights.sum().clamp_min(1e-6)

    components: dict[str, float] = {}
    total = torch.zeros((), device=student_logits.device, dtype=torch.float32)

    if stage.ce_coef > 0.0:
        ce_term = (nll * weights).sum() / denom
        total = total + float(stage.ce_coef) * ce_term
        components["ce_loss"] = float(ce_term.detach())

    if stage.lk_coef > 0.0:
        accept_out: dict | None = {} if stage.confidence_coef > 0.0 else None
        # Execution-optimization gate: compile the fp32 TV/KL chunk arithmetic
        # only when this stage's objective actually routes through it
        # (``lk_coef`` > 0) *and* the run opted in. Stages whose objective does
        # not call ``_tv_kl`` (e.g. ``e2e_tv``) never reach the compiled path.
        # NPU keeps the eager fp32 arithmetic by default: torch.compile/Inductor
        # coverage for this fused elementwise chain is not assumed on TorchNPU.
        tv_kl_impl = (
            _compiled_tv_kl(precompute=precompute)
            if compile_tv_kl and runtime.compile_supported(student_logits.device)
            else None
        )
        lk = lk_term(
            student_logits.reshape(-1, student_logits.size(-1)),
            None if teacher_chunk_fn is not None else teacher_logits.reshape(-1, teacher_logits.size(-1)),
            weights.reshape(-1),
            loss_type=stage.lk_loss_type,
            eta=stage.lk_eta,
            teacher_chunk_fn=teacher_chunk_fn,
            accept_out=accept_out,
            tv_kl_impl=tv_kl_impl,
            precompute=precompute,
        )
        total = total + float(stage.lk_coef) * lk
        components["lk_loss"] = float(lk.detach())
    else:
        accept_out = None

    if stage.confidence_coef > 0.0:
        accept_rows = torch.cat(
            [accept_out[start] for start in sorted(accept_out)], dim=0
        ).to(torch.float32)
        if accept_rows.numel() != mask.numel():
            raise RuntimeError(
                "internal: the collected acceptance rows do not cover every supervised slot "
                f"({accept_rows.numel()} vs {mask.numel()}); this is a bug in the chunk collector."
            )
        conf_flat = confidence_logits.reshape(-1).to(torch.float32)
        bce = F.binary_cross_entropy_with_logits(conf_flat, accept_rows, reduction="none")
        conf_term = (bce * weights.reshape(-1)).sum() / denom
        total = total + float(stage.confidence_coef) * conf_term
        with torch.no_grad():
            mask_flat = mask.reshape(-1)
            mask_total = mask_flat.sum().clamp_min(1e-6)
            probs = conf_flat.detach().sigmoid()
            components["confidence_bce"] = float(conf_term.detach())
            components["confidence_target_mean"] = float((accept_rows * mask_flat).sum() / mask_total)
            components["confidence_pred_mean"] = float((probs * mask_flat).sum() / mask_total)
            components["confidence_abs_error"] = float(
                ((probs - accept_rows).abs() * mask_flat).sum() / mask_total
            )

    if stage.e2e_tv_coef > 0.0:
        total = total + float(stage.e2e_tv_coef) * e2e
        components["e2e_tv_loss"] = float(e2e.detach())
        components["e2e_accept_len"] = float(accept_len)

    return total, components


class TeacherLogitsStream:
    """Lazy teacher next-token logits over the supervised slots.

    The teacher LM at position ``p`` emits the distribution for token ``p+1``,
    so slot ``k`` (predicting the token at ``label_indices[..., k]``) reads the
    teacher hidden state at ``label_indices[..., k] - 1`` — the same convention
    the trainer uses for the teacher-forced previous tokens. Computed under
    ``no_grad`` in the head's dtype (ports upstream's detached teacher).

    Rows are flat ``(B * n) * S + ...`` slots in block-major order: row ``r``
    belongs to block ``r // S`` (batch ``(r // S) // n``) and slot ``r % S``.
    :meth:`logits` projects a bounded slab on demand. Its consumer determines
    the lifetime of each chunk. LK can retain all chunks for backward.

    ``sample_index`` names the batch sample of every block when the caller's
    blocks are not the dense ``[B, n]`` grid (row compaction keeps an arbitrary
    subset of blocks); the dense path passes ``None``.
    """

    def __init__(
        self,
        lm_head,
        teacher_hidden: torch.Tensor,
        label_indices: torch.Tensor,
        *,
        first_slot: int,
        sample_index: torch.Tensor | None = None,
        counter=None,
        projection_dedup: bool = False,
    ) -> None:
        self._counter = counter
        self._projection_dedup = bool(projection_dedup)
        if self._projection_dedup:
            from torch.distributed.tensor import DTensor

            # Reuse assumes a deterministic, row-local, frozen projection.
            # TP/quantized/custom heads need their own execution validation.
            if (type(lm_head) is not torch.nn.Linear
                    or any(p.requires_grad or isinstance(p, DTensor) for p in lm_head.parameters())):
                raise ValueError("teacher projection dedup requires a frozen, unsharded torch.nn.Linear head.")
        bsz, nblocks, block_size = label_indices.shape
        slots = int(block_size) - int(first_slot)
        if slots < 1:
            raise ValueError(
                f"first_slot={first_slot} leaves no supervised slots in block_size={block_size}."
            )
        seq_len = teacher_hidden.size(1)
        positions = (
            (label_indices - 1).clamp(min=0, max=max(0, seq_len - 1))[:, :, int(first_slot):]
        ).reshape(-1)
        self.num_rows = int(positions.numel())
        self.num_blocks = int(bsz) * int(nblocks)
        self.slots = slots
        self.seq_len = int(seq_len)
        self.hidden_size = int(teacher_hidden.size(-1))
        self._lm_head = lm_head
        self._hidden = teacher_hidden.reshape(-1, self.hidden_size)
        self._positions = positions
        if sample_index is None:
            self._batch = (
                torch.arange(self.num_rows, device=positions.device) // (int(nblocks) * slots)
            )
        else:
            sample_index = sample_index.to(device=positions.device, dtype=torch.long)
            if int(sample_index.numel()) != int(bsz) * int(nblocks):
                raise ValueError(
                    "sample_index must name one sample per block "
                    f"({int(bsz) * int(nblocks)} values), got {int(sample_index.numel())}."
                )
            if bool((sample_index < 0).any()) or bool((sample_index >= int(teacher_hidden.size(0))).any()):
                raise ValueError(
                    f"sample_index entries must be in [0, {int(teacher_hidden.size(0))}) for the "
                    "teacher hidden states of this call."
                )
            self._batch = sample_index.repeat_interleave(slots)

    def logits(self, row_start: int, row_stop: int) -> torch.Tensor:
        """Teacher logits for flat rows ``[row_start, row_stop)``, shape ``[k, V]``."""
        start = max(0, min(int(row_start), self.num_rows))
        stop = max(start, min(int(row_stop), self.num_rows))
        index = self._batch[start:stop] * self.seq_len + self._positions[start:stop]
        inverse = None
        requested = stop - start
        if self._projection_dedup and requested:
            unique, restore = torch.unique(index, sorted=True, return_inverse=True)
            # At low overlap this avoids an unnecessary gather/allocation.
            if unique.numel() < index.numel():
                index, inverse = unique, restore
        projected = int(index.numel())
        rows = self._hidden[index]
        if self._counter is not None:
            # Projections replayed by an activation-checkpoint recompute count too.
            self._counter(
                teacher_head_calls=1, teacher_head_rows=projected,
                teacher_requested_rows=requested, teacher_reused_rows=requested - projected,
            )
        with torch.no_grad():
            logits = self._lm_head(rows)
            return logits if inverse is None else logits[inverse]

    def full(self) -> torch.Tensor:
        """Materialize every row (``[B*n*S, V]``); for tests / small batches."""
        return self.logits(0, self.num_rows)


def gather_teacher_logits(
    lm_head,
    teacher_hidden: torch.Tensor,
    label_indices: torch.Tensor,
    *,
    first_slot: int,
) -> torch.Tensor:
    """Teacher next-token logits for every supervised slot, shape ``[B, n, S, V]``.

    Thin materializing wrapper around :class:`TeacherLogitsStream` for tests and
    small batches; the trainer streams (:meth:`TeacherLogitsStream.logits`)
    instead, which is the only way to stay memory-bounded at canonical batches.
    """
    bsz, nblocks, block_size = label_indices.shape
    stream = TeacherLogitsStream(lm_head, teacher_hidden, label_indices, first_slot=first_slot)
    return stream.full().view(bsz, nblocks, block_size - int(first_slot), -1)
