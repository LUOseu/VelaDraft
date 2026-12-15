"""Exercise the two-stage backward through the real BF16 CPU training loop."""

from scripts.npu.audit_recipes import assert_state_equal
from tests.test_objectives import _tiny_recipe_setup
from vlm_dflash.dflash import train
from vlm_dflash.training_plan import training_plan_digest


def test_precompute_is_part_of_the_training_plan():
    cfg = {"algorithm": {"train_recipe": "upstream_two_stage"}, "drafter": {}}
    original = training_plan_digest(cfg, "dflash")
    cfg["drafter"]["recipe_precompute_grad"] = False
    assert training_plan_digest(cfg, "dflash") == original
    cfg["drafter"]["recipe_precompute_grad"] = True
    assert training_plan_digest(cfg, "dflash") != original


def test_recipe_accumulation_and_stage_boundary_resume(monkeypatch, tmp_path):
    cfg, contract, _, features = _tiny_recipe_setup(monkeypatch, tmp_path, store_final_hidden=True)
    cfg["train"].update(grad_accumulation_steps=3, overfit_sanity={"enabled": True, "steps": 2})

    # The sanity loop shares the module but resets accumulation to one. Its
    # optimizer state is discarded before training, so observe both loops here.
    loop = train.run_training_loop
    states = []

    def observe(*args, **kwargs):
        result = loop(*args, **kwargs)
        states.append(result["final_state"])
        return result

    monkeypatch.setattr(train, "run_training_loop", observe)

    def run(name, *, resume=False):
        states.clear()
        summary = train.train_dflash(cfg, tmp_path / name, contract, steps=4, features_dir=features, resume=resume)
        assert summary["execution_switches"]["recipe_precompute_grad"] is cfg["drafter"]["recipe_precompute_grad"]
        return tuple(states)

    cfg["drafter"]["recipe_precompute_grad"] = False
    sanity, reference = run("reference")
    assert sanity["micro_step"] == 2
    assert reference["micro_step"] == 12

    cfg["drafter"]["recipe_precompute_grad"] = True
    optimized_sanity, continuous = run("continuous")
    assert_state_equal(sanity, optimized_sanity)
    assert_state_equal(reference, continuous)

    cfg["train"]["stop_at_step"] = 2
    _, boundary = run("interrupted")
    assert boundary["step"] == 2 and boundary["recipe_stage"] == 1
    del cfg["train"]["stop_at_step"]
    (resumed,) = run("interrupted", resume=True)
    assert_state_equal(continuous, resumed)
