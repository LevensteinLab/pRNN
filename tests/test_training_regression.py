"""
test_training_regression.py

Golden-output regression test for training speedups: a change that only makes
training faster must not change what the network learns.

Workflow (run on a GPU node so the CUDA path is covered)
--------------------------------------------------------
1. On the code BEFORE the speedup, generate the reference:

       python tests/test_training_regression.py --make-reference

   Writes tests/data/training_regression_reference.pt with the input data and the
   trained outputs on every available device (cpu, and cuda if present).
   Keep the file untracked (or commit it) so it survives `git checkout`.

2. On the speedup branch, check correctness:

       pytest tests/test_training_regression.py -v

3. On both branches, time a realistic-size run (hidden=256, seq=500, batch=8):

       python tests/test_training_regression.py --benchmark

What is compared (per device x mode)
------------------------------------
- W, W_in, W_out, bias (the full pRNN state_dict) after training
- h on a fixed held-out sequence after training
- the predicted observations on that sequence
- the loss at every training step

Modes
-----
- "single":   trainStep on fixed pre-generated tensors, one trajectory per step
- "batched":  trainStep on fixed pre-generated tensors, batched=True (as with the dataloader)
- "epoch":    trainingEpoch end to end (agent + env + data collection), seeded globally

No noise, no dropout. The only randomness is the seeded weight init and (for
"epoch") the seeded random agent.

GPU notes
---------
- The correctness runs enable torch deterministic algorithms (and the cuBLAS
  workspace setting that requires), so GPU runs are bit-reproducible on the same
  GPU model. The reference records the GPU name; comparing across GPU models
  (e.g. reference on an a40, test on an l40s) can differ at the ~1e-6 level.
- GPU results are compared against the GPU reference, CPU against CPU.
- The benchmark does NOT force determinism, so it times what real training runs.
- If the speedup deliberately changes precision (TF32, AMP/bf16), the reference
  comparison will fail by design: then the question becomes whether the learned
  network is equivalent, not identical.
"""

import os

# Must be set before the first cuBLAS call for deterministic GPU matmuls.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import contextlib
import copy
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from prnn.utils.agent import create_agent
from prnn.utils.env import make_env
from prnn.utils.predictiveNet import PredictiveNet

REPO_ROOT = Path(__file__).parent.parent
REFERENCE_PATH = REPO_ROOT / "tests" / "data" / "training_regression_reference.pt"

# ----------------------------------------------------------------------------
# Config: keep this identical between the reference run and the test run
# ----------------------------------------------------------------------------
SEED = 8
ENV_KEY = "LRoom-18x18-v0"
ENV_PACKAGE = "farama-minigrid"
ACT_ENC = "SpeedHD"
AGENT_KEY = "RandomActionAgent"

# Correctness run: small, so it's fast and deterministic
N_TRAJ = 6  # training trajectories
SEQ_LEN = 100  # timesteps per training trajectory
EVAL_LEN = 200  # timesteps in the held-out sequence used to read out h
BATCH_SIZE = 2  # for "batched" mode

NET_KWARGS = dict(
    pRNNtype="lognRNN_rollout",
    hidden_size=64,
    learningRate=2e-3,
    weight_decay=3e-3,
    trainNoiseMeanStd=(0.0, 0.0),  # no noise
    trainBias=True,
    k=5,
    eg_lr=2e-3,
    eg_weight_decay=1e-8,
    bias_lr=0.1,
    f=0.05,
    dropp=0.0,  # no dropout
    bptttrunc=20,  # main chain is SEQ_LEN - k = 95 steps -> cuts at 20, 40, 60, 80
)

# Benchmark run: matches trainNet_gimbl.py defaults
BENCH = dict(hidden_size=256, seq_len=500, batch_size=8, n_steps=20, n_warmup=3)

# Tolerances for old-vs-new comparison. A speedup that reorders float ops
# (vectorizing, fusing matmuls) can legitimately differ at ~1e-7; anything
# beyond these is a real behavior change.
RTOL = 1e-5
ATOL = 1e-6

MODES = ["single", "batched", "epoch"]
IMPLS = ["loop", "diagonal"]  # thetaRNNLayer.diagonal False / True; reference is always "loop"

# Diagonal vs loop is checked in float64, where they agree to ~1e-15. In float32 they differ
# by rounding (~3e-7 relative per gradient), which training then amplifies over steps, so a
# float32 comparison can't tell rounding from a real bug.
F64_RTOL = 1e-9
F64_ATOL = 1e-11
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def set_deterministic(flag):
    torch.use_deterministic_algorithms(flag, warn_only=True)
    torch.backends.cudnn.deterministic = flag
    torch.backends.cudnn.benchmark = not flag


def seed_everything(seed):
    torch.manual_seed(seed)  # also seeds all CUDA devices
    np.random.seed(seed)
    random.seed(seed)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def make_env_and_agent():
    env = make_env(ENV_KEY, ENV_PACKAGE, ACT_ENC)
    agent = create_agent(ENV_KEY, env, AGENT_KEY)
    return env, agent


def make_net(env, **overrides):
    seed_everything(SEED)  # weight init (log-normal) depends on this
    return PredictiveNet(env, **{**NET_KWARGS, **overrides})


def generate_trajectories(env, agent, n, seq_len, seed0):
    out = []
    for i in range(n):
        obs, act, _, _ = env.collectObservationSequence(agent, seq_len, seed=seed0 + i)
        out.append((obs.clone(), act.clone()))
    return out


def generate_data():
    """Fixed trajectories, saved in the reference so both branches see identical inputs."""
    env, agent = make_env_and_agent()
    train = generate_trajectories(env, agent, N_TRAJ, SEQ_LEN, SEED + 1)
    (eval_seq,) = generate_trajectories(env, agent, 1, EVAL_LEN, SEED + 1000)
    return {"train": train, "eval": eval_seq}


def stack(chunk, device):
    obs = torch.stack([o for o, _ in chunk]).to(device)
    act = torch.stack([a for _, a in chunk]).to(device)
    return obs, act


def readout(pn, data):
    """State of the net after training: weights, h and predictions on the eval sequence (on CPU)."""
    pn.pRNN.to("cpu")
    obs, act = data["eval"]
    with torch.no_grad():
        obs_pred, _, h = pn.predict(obs, act, randInit=True)  # noise=(0,0) -> deterministic h0
    if isinstance(obs_pred, tuple):
        obs_pred = obs_pred[0]
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in pn.pRNN.state_dict().items()},
        "h": h.detach().cpu().clone(),
        "obs_pred": obs_pred.detach().cpu().clone(),
    }


@contextlib.contextmanager
def default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def to_dtype(data, dtype):
    cast = lambda pair: tuple(x.to(dtype) for x in pair)
    return {"train": [cast(p) for p in data["train"]], "eval": cast(data["eval"])}


def run_mode(mode, data, device="cpu", impl="loop", dtype=torch.float32):
    """Train from a fixed init in the given mode on the given device; return outputs + wall time."""
    with default_dtype(dtype):
        return _run_mode(mode, to_dtype(data, dtype), device, impl)


def _run_mode(mode, data, device, impl):
    set_deterministic(True)
    env, agent = make_env_and_agent()
    pn = make_net(env)
    pn.pRNN.rnn.diagonal = impl == "diagonal"
    pn.pRNN.to(device)

    losses = []
    sync(device)
    tic = time.perf_counter()
    if mode == "single":
        for obs, act in data["train"]:
            loss, _, _ = pn.trainStep(obs.to(device), act.to(device))
            losses.append(loss)
    elif mode == "batched":
        for i in range(0, N_TRAJ, BATCH_SIZE):
            obs, act = stack(data["train"][i : i + BATCH_SIZE], device)
            loss, _, _ = pn.trainStep(obs, act, batched=True)
            losses.append(loss)
    elif mode == "epoch":
        seed_everything(SEED + 2000)  # agent's actions during trainingEpoch
        pn.trainingEpoch(
            env, agent, sequence_duration=SEQ_LEN, num_trials=N_TRAJ, forceDevice=device
        )
        losses = list(pn.TrainingSaver["loss"].values)
    else:
        raise ValueError(mode)
    sync(device)
    elapsed = time.perf_counter() - tic

    out = readout(pn, data)
    out["losses"] = torch.tensor(losses, dtype=torch.float64)
    out["time"] = elapsed
    return out


def run_all(data):
    return {dev: {mode: run_mode(mode, data, dev) for mode in MODES} for dev in DEVICES}


def compare(new, ref, rtol=RTOL, atol=ATOL, exact=False):
    """Return a list of human-readable mismatches (empty if all match)."""
    problems = []

    def check(name, a, b):
        if a.shape != b.shape:
            problems.append(f"{name}: shape {tuple(a.shape)} vs ref {tuple(b.shape)}")
            return
        diff = (a.double() - b.double()).abs().max().item() if a.numel() else 0.0
        ok = torch.equal(a, b) if exact else torch.allclose(a, b, rtol=rtol, atol=atol)
        if not ok:
            problems.append(f"{name}: max |diff| = {diff:.3e}")

    if set(new["state_dict"]) != set(ref["state_dict"]):
        problems.append(
            f"state_dict keys differ: {sorted(new['state_dict'])} vs {sorted(ref['state_dict'])}"
        )
    for k in ref["state_dict"]:
        if k in new["state_dict"]:
            check(f"param {k}", new["state_dict"][k], ref["state_dict"][k])
    check("h (eval)", new["h"], ref["h"])
    check("obs_pred (eval)", new["obs_pred"], ref["obs_pred"])
    check("losses", new["losses"], ref["losses"])
    return problems


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_reference():
    return torch.load(REFERENCE_PATH, weights_only=False)


# ----------------------------------------------------------------------------
# Benchmark (realistic size; times training, not correctness)
# ----------------------------------------------------------------------------
def benchmark(device, impl="loop"):
    set_deterministic(False)  # time what real training would run
    env, agent = make_env_and_agent()
    pn = make_net(env, hidden_size=BENCH["hidden_size"])
    pn.pRNN.rnn.diagonal = impl == "diagonal"
    pn.pRNN.to(device)
    trajs = generate_trajectories(env, agent, BENCH["batch_size"], BENCH["seq_len"], SEED + 5000)
    obs, act = stack(trajs, device)

    for _ in range(BENCH["n_warmup"]):
        pn.trainStep(obs, act, batched=True)
    sync(device)
    times = []
    for _ in range(BENCH["n_steps"]):
        tic = time.perf_counter()
        pn.trainStep(obs, act, batched=True)
        sync(device)
        times.append(time.perf_counter() - tic)
    times = np.array(times)
    return np.median(times), times.min(), times.max()


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reference():
    if not REFERENCE_PATH.exists():
        pytest.skip(
            f"No reference at {REFERENCE_PATH}. Generate it on the pre-change code with "
            "`python tests/test_training_regression.py --make-reference`."
        )
    return load_reference()


def test_config_crosses_truncation():
    """The main chain must be longer than bptttrunc, or truncation is never exercised."""
    env, _ = make_env_and_agent()
    pn = make_net(env)
    main_steps = SEQ_LEN - NET_KWARGS["k"]
    assert pn.pRNN.rnn.trunc == NET_KWARGS["bptttrunc"]
    assert main_steps > 2 * pn.pRNN.rnn.trunc, (
        f"{main_steps} main steps with trunc={pn.pRNN.rnn.trunc}: fewer than 2 cuts per sequence"
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_deterministic(mode, device, impl):
    """Same code, same seed, run twice -> bit-identical. If this fails, nothing else is meaningful."""
    d = generate_data()
    a = run_mode(mode, d, device, impl)
    b = run_mode(mode, d, device, impl)
    problems = compare(a, b, exact=True)
    assert not problems, f"[{device}/{mode}/{impl}] not deterministic:\n  " + "\n  ".join(problems)


def test_data_generation_matches_reference(reference):
    """Trajectories generated now match those stored in the reference (catches env/agent changes)."""
    d = generate_data()
    ref = reference["data"]
    for i, ((o, a), (ro, ra)) in enumerate(zip(d["train"], ref["train"])):
        assert torch.equal(o, ro) and torch.equal(a, ra), f"training trajectory {i} differs"
    assert torch.equal(d["eval"][0], ref["eval"][0]) and torch.equal(
        d["eval"][1], ref["eval"][1]
    ), "eval trajectory differs"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_matches_reference(mode, device, reference, impl="loop"):
    """The original loop on this branch still matches the pre-change reference (float32)."""
    if device not in reference["results"]:
        pytest.skip(f"reference has no {device} results (made on a node without {device})")
    new = run_mode(mode, reference["data"], device, impl)
    ref = reference["results"][device][mode]
    where = f"{device}/{mode}/{impl}"
    if device == "cuda" and reference.get("gpu") != gpu_name():
        print(f"\nNOTE: reference GPU {reference.get('gpu')} != current {gpu_name()}")
    problems = compare(new, ref)
    assert not problems, (
        f"[{where}] differs from reference (commit {reference['commit']}):\n  "
        + "\n  ".join(problems)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["single", "batched"])
def test_diagonal_matches_loop_training(mode, device):
    """Full training (trainStep + optimizer + readout), diagonal vs loop, in float64.
    ("epoch" is left out: the env hands back float32 observations; it runs the same layer.)"""
    d = generate_data()
    a = run_mode(mode, d, device, "loop", torch.float64)
    b = run_mode(mode, d, device, "diagonal", torch.float64)
    problems = compare(b, a, rtol=F64_RTOL, atol=F64_ATOL)
    assert not problems, f"[{device}/{mode}] diagonal != loop in float64:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batched", [False, True])
def test_diagonal_matches_loop_layer(batched, device):
    """thetaRNNLayer alone: diagonal vs loop on random input, NONZERO noise, random h0 and a
    short trunc (several cuts). Compares outputs, final state and every gradient. This covers
    what the training test can't: noise remapping and the inputs' gradient. float64."""
    set_deterministic(True)
    env, _ = make_env_and_agent()
    rnn = make_net(env).pRNN.rnn.to(device=device, dtype=torch.float64)
    rnn.trunc = 7
    K, L, B, N, I = rnn.theta, 40, 3, rnn.cell.hidden_size, rnn.cell.input_size
    g = torch.Generator().manual_seed(SEED)
    rand = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64).to(device)
    if batched:
        x, z, h0 = rand(K + 1, L, I, B), 0.1 * rand(K + 1, L + 1, N, B), rand(B, 1, N).relu()
        w_out, w_last = rand(K + 1, L, N, B), rand(1, B, N)
    else:
        x, z, h0 = rand(K + 1, L, I), 0.1 * rand(K + 1, L + 1, N), rand(1, 1, N).relu()
        w_out, w_last = rand(K + 1, L, N), rand(1, 1, N)

    def run(diagonal):
        rnn.diagonal = diagonal
        xi = x.clone().requires_grad_(True)
        rnn.zero_grad()
        out, last = rnn(xi, internal=z, state=h0, theta=K, batched=batched)
        ((out * w_out).sum() + (last * w_last).sum()).backward()
        grads = {n: p.grad.detach().clone() for n, p in rnn.named_parameters()}
        return out.detach(), last.detach(), grads, xi.grad.detach()

    o1, l1, g1, x1 = run(False)
    o2, l2, g2, x2 = run(True)
    rnn.diagonal = False
    assert o1.shape == o2.shape and l1.shape == l2.shape
    tol = dict(rtol=F64_RTOL, atol=F64_ATOL)
    torch.testing.assert_close(o2, o1, **tol)
    torch.testing.assert_close(l2, l1, **tol)
    torch.testing.assert_close(x2, x1, **tol)
    for n in g1:
        torch.testing.assert_close(g2[n], g1[n], **tol, msg=f"grad {n}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--make-reference", action="store_true",
                   help="write the reference from the current code")
    g.add_argument("--benchmark", action="store_true",
                   help="time realistic-size batched trainSteps on each device")
    parser.add_argument("--force", action="store_true", help="overwrite an existing reference")
    args = parser.parse_args()

    print(f"commit {git_commit()} | devices {DEVICES} | gpu {gpu_name()} | torch {torch.__version__}")

    if args.benchmark:
        print(f"benchmark: {BENCH}")
        for dev in DEVICES:
            for impl in IMPLS:
                med, lo, hi = benchmark(dev, impl)
                print(f"  {dev:5s} {impl:9s} median {med * 1e3:8.1f} ms/step"
                      f"  (min {lo * 1e3:.1f}, max {hi * 1e3:.1f})")

    elif args.make_reference:
        if REFERENCE_PATH.exists() and not args.force:
            raise SystemExit(f"{REFERENCE_PATH} exists; pass --force to overwrite.")
        if "cuda" not in DEVICES:
            print("WARNING: no GPU visible; reference will have CPU results only.")
        data = generate_data()
        results = run_all(data)
        # Determinism check before saving, so a bad reference is never written
        for dev in DEVICES:
            for mode in MODES:
                problems = compare(run_mode(mode, data, dev), results[dev][mode], exact=True)
                if problems:
                    raise SystemExit(
                        f"[{dev}/{mode}] not deterministic, not saving:\n  " + "\n  ".join(problems)
                    )
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "data": data,
                "results": results,
                "commit": git_commit(),
                "gpu": gpu_name(),
                "torch_version": torch.__version__,
                "config": dict(
                    SEED=SEED, N_TRAJ=N_TRAJ, SEQ_LEN=SEQ_LEN, EVAL_LEN=EVAL_LEN,
                    BATCH_SIZE=BATCH_SIZE, NET_KWARGS=copy.deepcopy(NET_KWARGS),
                ),
            },
            REFERENCE_PATH,
        )
        print(f"Saved reference to {REFERENCE_PATH}")

    else:
        if not REFERENCE_PATH.exists():
            raise SystemExit("No reference; run with --make-reference on the pre-change code first.")
        ref = load_reference()
        print(f"reference: commit {ref['commit']} | gpu {ref.get('gpu')}")
        all_ok = True
        for dev in DEVICES:
            if dev not in ref["results"]:
                print(f"[SKIP] {dev}: not in reference")
                continue
            for mode in MODES:
                problems = compare(run_mode(mode, ref["data"], dev), ref["results"][dev][mode])
                checks = [(f"{dev}/{mode}/loop vs reference", problems)]
                if mode != "epoch":
                    a = run_mode(mode, ref["data"], dev, "loop", torch.float64)
                    b = run_mode(mode, ref["data"], dev, "diagonal", torch.float64)
                    checks.append((f"{dev}/{mode}/diagonal vs loop (f64)",
                                   compare(b, a, rtol=F64_RTOL, atol=F64_ATOL)))
                for name, probs in checks:
                    all_ok &= not probs
                    print(f"[{'OK  ' if not probs else 'FAIL'}] {name}")
                    for p in probs:
                        print(f"         {p}")
        raise SystemExit(0 if all_ok else 1)
