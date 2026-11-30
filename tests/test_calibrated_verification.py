import json

import pytest

from vlm_dflash.serving.calibrated_verification import (
    UnsupportedVerifierProfileError,
    VerificationCalibration,
    VerificationObservation,
    VerificationRequest,
    VerifierCostProfile,
    fit_verification_calibration,
    select_verification_widths,
)


def test_fit_censoring_and_slotwise_pooled_fallback_on_heldout_requests():
    calibration = fit_verification_calibration(
        [
            VerificationObservation(.1, .2, 2, 2),
            VerificationObservation(.1, .2, 1, 1),
            VerificationObservation(.9, 1., 3, 3),
            VerificationObservation(.9, 1., 3, 0),
            VerificationObservation(.9, 1., 1, 1),
            VerificationObservation(0., 0., 0, 0),
        ],
        calibration_id="training-panel",
        min_at_risk=2,
    )
    assert calibration.visual_mass_threshold == .9
    assert calibration.margin_threshold == 1.
    assert calibration.pooled.at_risk == (5, 2, 1)
    assert calibration.pooled.successes == (4, 2, 1)
    original = calibration.to_payload()
    profile = VerifierCostProfile("fixture-device", 2, "128-255", "measured-panel", {3: 1.})
    requests = [VerificationRequest(.05, .3, 0, 6), VerificationRequest(None, .2, 0, 2)]
    result = select_verification_widths(
        calibration, requests, capacity=3, profile=profile, hardware="fixture-device", context_bucket="128-255"
    )
    low, unknown = result.predictions
    assert low.stratum == (False, False)
    assert low.conditional_success == (1., 1., 1.)
    assert low.evidence == ("stratum", "pooled", "pooled")
    assert low.at_risk == (2, 2, 1)
    assert unknown.stratum is None
    assert unknown.conditional_success == (.8, 1.)
    assert unknown.evidence == ("pooled", "pooled")
    assert result.allocation.widths == (3, 0)
    assert result.calibration_id == "training-panel"
    assert result.profile.measurement_id == "measured-panel"
    assert calibration.to_payload() == original


def test_required_widths_and_exact_profile_match_with_stable_tie_break():
    calibration = fit_verification_calibration(
        [VerificationObservation(.2, .2, 2, 2), VerificationObservation(.8, .8, 2, 2)],
        calibration_id="fixture-calibration",
        min_at_risk=1,
    )
    requests = [VerificationRequest(.3, .3, 0, 2), VerificationRequest(.7, .7, 1, 2)]
    profile = VerifierCostProfile("fixture-device", 2, "batch-context", "measured-fixture", {0: .01, 2: 1., 6: .01})
    kwargs = dict(capacity=2, profile=profile, hardware="fixture-device", context_bucket="batch-context")
    result = select_verification_widths(calibration, requests, **kwargs)
    assert result.allocation.widths == (1, 1)
    assert result.allocation.expected_progress == 4.
    assert result.allocation.profiled_time_s == 1.
    assert select_verification_widths(calibration, requests, **kwargs) == result

    for changed in (
        {"profile": None},
        {"hardware": "unprofiled-device"},
        {"context_bucket": "unprofiled-context"},
        {"profile": VerifierCostProfile("fixture-device", 1, "batch-context", "single", {2: 1.})},
        {"profile": VerifierCostProfile("fixture-device", 2, "batch-context", "unattainable", {0: 1., 3: 1.})},
    ):
        with pytest.raises(UnsupportedVerifierProfileError, match="profile|measured"):
            select_verification_widths(calibration, requests, **(kwargs | changed))
    with pytest.raises(UnsupportedVerifierProfileError, match="profile"):
        select_verification_widths(calibration, requests, capacity=2, hardware="fixture-device",
                                   context_bucket="batch-context")
    with pytest.raises(ValueError, match="calibrated"):
        select_verification_widths(
            calibration, [VerificationRequest(.3, .3, 3, 4), requests[1]], **(kwargs | {"capacity": 5})
        )
    with pytest.raises(ValueError, match="capacity"):
        select_verification_widths(calibration, requests, **(kwargs | {"capacity": 0}))

    restored = VerificationCalibration.from_payload(json.loads(json.dumps(calibration.to_payload())))
    restored_profile = VerifierCostProfile.from_payload(json.loads(json.dumps(profile.to_payload())))
    assert select_verification_widths(restored, requests, **(kwargs | {"profile": restored_profile})) == result


@pytest.mark.parametrize("observation", [(1.1, .2, 1, 1), (.3, -.1, 1, 0), (.3, .2, 1, 2)])
def test_invalid_calibration_observation_is_rejected(observation):
    with pytest.raises(ValueError):
        VerificationObservation(*observation)


def test_pooled_only_measurements_and_empty_offers():
    with pytest.raises(ValueError, match="offered"):
        fit_verification_calibration([VerificationObservation(.1, None, 0, 0)], calibration_id="empty-eligible")
    calibration = fit_verification_calibration(
        [VerificationObservation(None, .4, 1, 0), VerificationObservation(.3, None, 1, 1)],
        calibration_id="pooled-only",
    )
    profile = VerifierCostProfile("fixture-device", 1, "128-255", "measured-panel", {1: .1})
    result = select_verification_widths(
        calibration, [VerificationRequest(.1, .9, 0, 1)], capacity=1,
        profile=profile, hardware="fixture-device", context_bucket="128-255",
    )
    assert result.predictions[0].stratum is None
    assert result.predictions[0].conditional_success == (.5,)
    assert result.predictions[0].evidence == ("pooled",)


def test_large_finite_margin_cutoff_and_zero_width_request():
    calibration = fit_verification_calibration(
        [VerificationObservation(.3, 1e308, 1, 1), VerificationObservation(.5, 1e308, 1, 0)],
        calibration_id="large-finite-margins",
    )
    assert calibration.margin_threshold == 1e308
    profile = VerifierCostProfile("fixture-device", 1, "128-255", "measured-panel", {0: .1})
    result = select_verification_widths(
        calibration, [VerificationRequest(None, None, 0, 0)], capacity=0,
        profile=profile, hardware="fixture-device", context_bucket="128-255",
    )
    assert result.allocation.widths == (0,)
    assert result.allocation.expected_progress == 1.
    assert result.predictions[0].conditional_success == ()
