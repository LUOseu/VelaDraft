"""Image-grouped selection and held-out evaluation of visual-probe candidates."""

from collections import defaultdict
import math

import numpy as np

from ..utils import sha256_json


def _ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def _rank_correlation(first, second):
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def spearman(first, second):
    """Pearson correlation of average tied ranks. Undefined correlations serialize as null."""
    return _rank_correlation(_ranks(first), _ranks(second))


def split_probe_images(rows, *, calibration_fraction, seed):
    """Allocate unique decoded image digests per stratum before comparing any scores."""
    if not 0 < calibration_fraction < 1:
        raise ValueError("The calibration fraction must be strictly between zero and one.")
    by_stratum = defaultdict(set)
    memberships = defaultdict(set)
    for row in rows:
        digest, stratum = row["image_rgb_sha256"], row["stratum"]
        by_stratum[stratum].add(digest)
        memberships[digest].add(stratum)
    for stratum, images in by_stratum.items():
        if len(images) < 2:
            raise ValueError(f"Stratum {stratum!r} needs at least two distinct images for calibration and heldout.")

    assignment = {}
    for stratum, images in sorted(by_stratum.items(), key=lambda item: (len(item[1]), item[0])):
        # Commit each digest globally. Prefer exclusive images when choosing a stratum's split.
        unassigned = sorted(images - assignment.keys(),
                            key=lambda digest: (len(memberships[digest]), sha256_json([seed, digest])))
        calibration = sum(assignment.get(digest) == "calibration" for digest in images)
        heldout = len(images) - calibration - len(unassigned)
        minimum = int(calibration == 0)
        maximum = len(unassigned) - int(heldout == 0)
        if minimum > maximum:
            raise ValueError(f"Shared images leave stratum {stratum!r} without both splits for seed {seed}.")
        target = round(calibration_fraction * len(images)) - calibration
        cutoff = max(minimum, min(target, maximum))
        assignment.update((digest, "calibration" if i < cutoff else "heldout")
                          for i, digest in enumerate(unassigned))

    split = {"calibration": [], "heldout": []}
    for i, row in enumerate(rows):
        split[assignment[row["image_rgb_sha256"]]].append(i)
    return split


def _mass_candidates(name, family, mass, entropy, **details):
    yield f"{name}_mass", {"family": family, "uses_entropy": False, **details}, mass
    yield f"{name}_mass_entropy", {"family": family, "uses_entropy": True, **details}, mass * entropy


def _candidates(head_masses, reference_mass, entropy, layer_ids):
    # Fixed comparators come first so a tie cannot prefer a fitted layer or head.
    yield from _mass_candidates("reference", "reference", reference_mass, entropy)
    yield "entropy", {"family": "entropy", "uses_entropy": True}, entropy
    yield from _mass_candidates("all_mean", "all_mean", head_masses.mean((1, 2)), entropy)
    yield from _mass_candidates("all_max", "all_max", head_masses.max((1, 2)), entropy)
    for layer_index, layer_id in enumerate(layer_ids):
        masses = head_masses[:, layer_index]
        yield from _mass_candidates(f"layer_{layer_id}_mean", "layer_mean", masses.mean(1), entropy, layer_id=layer_id)
        for head_id in range(masses.shape[1]):
            yield from _mass_candidates(
                f"layer_{layer_id}_head_{head_id}", "layer_head", masses[:, head_id], entropy,
                layer_id=layer_id, query_head_id=head_id,
            )


def _split_data(rows, indices, layer_ids, vocab_size):
    selected_rows = [rows[i] for i in indices]
    masses, tokens, strata = [], [], []
    for row in selected_rows:
        raw = np.asarray(row["visual_head_mass"])
        if (raw.ndim != 3 or raw.shape[:2] != (len(row["tokens"]), len(layer_ids)) or not raw.shape[-1]
                or not np.isfinite(raw).all()):
            raise ValueError(f"Invalid visual head masses for sample {row['sample_id']}.")
        masses.append(raw)
        tokens.extend(row["tokens"])
        strata.extend([row["stratum"]] * len(row["tokens"]))
    entropy = np.asarray([token["target_entropy"] for token in tokens]) / math.log(vocab_size)
    reference_mass = np.asarray([token["visual_mass"] for token in tokens])
    kl = np.asarray([token["kl_image_to_text"] for token in tokens])
    return np.concatenate(masses), reference_mass, entropy, kl, np.asarray(strata)


def _split_manifest(rows, indices):
    membership, strata = [], defaultdict(list)
    for index in indices:
        row = rows[index]
        membership.append({"input_row_index": index, **{k: row[k] for k in (
            "sample_id", "stratum", "image_sha256", "image_rgb_sha256",
        )}})
        strata[row["stratum"]].append(row)
    return {
        "sample_count": len(membership),
        "image_count": len({row["image_rgb_sha256"] for row in membership}),
        "token_count": sum(len(rows[i]["tokens"]) for i in indices),
        "by_stratum": {stratum: {
            "sample_count": len(group), "image_count": len({row["image_rgb_sha256"] for row in group}),
            "token_count": sum(len(row["tokens"]) for row in group),
        } for stratum, group in sorted(strata.items())},
        "rows": membership,
    }


def summarize_head_audit(rows, split, *, layer_ids, reference_layer_ids, vocab_size):
    """Rank a fixed family on calibration tokens and evaluate its winner exactly once on heldout."""
    manifests = {name: _split_manifest(rows, indices) for name, indices in split.items()}
    calibration, heldout = (manifests[name]["rows"] for name in ("calibration", "heldout"))
    if not calibration or not heldout or {r["image_rgb_sha256"] for r in calibration}.intersection(
        r["image_rgb_sha256"] for r in heldout
    ):
        raise ValueError("Head audit requires nonempty, image-disjoint calibration and heldout splits.")

    masses, reference, entropy, kl, _ = _split_data(rows, split["calibration"], layer_ids, vocab_size)
    calibration_kl_ranks = _ranks(kl)
    candidates = {}
    selected, best = None, -math.inf
    for name, details, values in _candidates(masses, reference, entropy, layer_ids):
        score = _rank_correlation(_ranks(values), calibration_kl_ranks)
        candidates[name] = {**details, "calibration_spearman_kl": score}
        if score is not None and score > best:
            selected, best = name, score

    masses, reference, entropy, kl, strata = _split_data(rows, split["heldout"], layer_ids, vocab_size)
    by_stratum = {stratum: strata == stratum for stratum in sorted(set(strata))}
    fixed = {}
    selected_result = None
    for name, details, values in _candidates(masses, reference, entropy, layer_ids):
        is_fixed = details["family"] in ("reference", "entropy", "all_mean", "all_max")
        if is_fixed or name == selected:
            score = {"spearman_kl": spearman(values, kl), "by_stratum": {
                stratum: {"spearman_kl": spearman(values[mask], kl[mask])} for stratum, mask in by_stratum.items()
            }}
            if is_fixed:
                fixed[name] = score
            if name == selected:
                selected_result = {"candidate": name, **score}
    winner = selected_result["spearman_kl"] if selected_result else None
    reference_score = fixed["reference_mass_entropy"]["spearman_kl"]
    return {
        "layer_ids": list(layer_ids), "reference_layer_ids": list(reference_layer_ids), "vocab_size": vocab_size,
        "mass_layout": "answer offset, ascending decoder layer ID, zero-based query head ID",
        "normalized_entropy": "target_entropy / log(vocab_size)",
        "split": manifests,
        "selection_objective": "Maximum calibration Spearman with KL across pooled answer tokens. Exact ties use candidate report order.",
        "candidates": candidates, "selected_candidate": selected,
        "heldout": {"fixed": fixed, "selected": selected_result,
                    "selected_minus_reference_spearman_kl": None if winner is None or reference_score is None
                    else winner - reference_score},
    }
