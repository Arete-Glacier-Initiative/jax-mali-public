"""The experiment as a declared configuration: unit, 0 solves, literal inputs.

`inversion.study.ExperimentConfig` holds every option a run reads, each field what the driver's flag
rule returns (the token after the first occurrence, else the default, a literal or a function of
argv; a switch the flag's presence). `--experiment <file>` supplies a JSON of sections under the
command line. A run stores the configuration and its `experiment_key` (the configuration's sha256,
the commit, its dirty paths, the content identity of every input it names) beside its meta. These
rows hold the reader, the file, the key and the call that writes them.
"""

import json
import pathlib

import pytest

from jaxmali.inversion.study import ExperimentConfig, experiment_key

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _flag(argv: list, name: str, default: str | None = None) -> str | None:
    """The driver's flag rule on an argv: the token after the first occurrence, else the default.

    Args:
        argv: The command line.
        name: The flag.
        default: The value when the flag is absent.

    Returns:
        The flag's value.
    """
    return argv[argv.index(name) + 1] if name in argv else default


def test_a_FIELD_is_what_the_DRIVERs_flag_read_returned_FIRST_occurrence_and_ARGV_defaults() -> (
    None
):
    """A field is what the driver's flag read returns: the first occurrence, and argv's defaults."""
    argv = ["examples/run_case.py", "/case", "--iters", "7", "--iters", "9", "--tangent"]
    argv += ["--dt-cfl", "record", "--bank-steps"]
    before = list(argv)
    c = ExperimentConfig.from_argv(argv, environ={})
    assert c.optimizer.iters == _flag(argv, "--iters", "40") == "7"  # the first occurrence wins
    assert c.optimizer.budget == _flag(argv, "--budget", "0") == "0"  # a literal default, a string
    assert c.step.dt_cfl == "record" and c.optimizer.max_cg is None
    assert c.case.out_dir == "/case/output" and c.case.template == "/case"  # argv's defaults
    assert c.backend.node_kind == "primitive"  # `--tangent` present
    assert ExperimentConfig.from_argv(argv[:2], environ={}).backend.node_kind == "custom_vjp"
    assert c.environment.bank_steps is True and c.environment.bank_layers is False
    assert argv == before, "argv was mutated"
    # every flag is declared once, in one section
    opts = ExperimentConfig.options()
    assert len(opts) == len(set(opts.values())) == 83, len(opts)


def test_an_EXPERIMENT_FILE_fills_what_the_command_line_leaves_and_the_command_line_WINS(
    tmp_path: pathlib.Path,
) -> None:
    """An experiment file fills what the command line leaves, and the command line wins.

    Args:
        tmp_path: The row's directory.
    """
    f = tmp_path / "exp.json"
    f.write_text(
        json.dumps({"optimizer": {"iters": "12", "max_cg": "20"}, "step": {"dt_hold": True}})
    )
    c = ExperimentConfig.from_argv(
        ["drv", "/case", "--experiment", str(f), "--iters", "3"], environ={}
    )
    assert c.optimizer.iters == "3" and c.optimizer.max_cg == "20" and c.step.dt_hold is True
    assert ExperimentConfig.from_file(str(f), ["drv", "/case"]).optimizer.iters == "12"


def test_the_RUN_KEY_moves_with_an_INPUTs_CONTENT_and_the_DIRTY_paths_and_not_with_the_OUTPUT(
    tmp_path: pathlib.Path,
) -> None:
    """The run key moves with an input's content and the dirty paths, not with the output.

    Args:
        tmp_path: The row's directory.
    """
    case = tmp_path / "case"
    case.mkdir()
    (case / "grid.nc").write_bytes(b"one")
    out = tmp_path / "out"
    out.mkdir()
    argv = [
        "drv",
        str(case),
        "--out-dir",
        str(out),
        "--tag",
        "t",
        "--resume",
        str(case / "grid.nc"),
    ]
    c = ExperimentConfig.from_argv(argv, environ={})
    k1 = experiment_key(c, commit="abc", dirty=["FROZEN_AT"])
    assert k1 == experiment_key(c, commit="abc", dirty=["FROZEN_AT"])  # deterministic
    assert set(k1["inputs"]) == {"case.template", "chain.resume"}  # the output is not an input
    (out / "meta.txt").write_text("written by the run")
    assert experiment_key(c, commit="abc", dirty=["FROZEN_AT"]) == k1
    assert experiment_key(c, commit="abc", dirty=[])["key_sha256"] != k1["key_sha256"]
    (case / "grid.nc").write_bytes(b"two")  # another input, the same configuration
    k2 = experiment_key(c, commit="abc", dirty=["FROZEN_AT"])
    assert k2["config_sha256"] == k1["config_sha256"] and k2["key_sha256"] != k1["key_sha256"]


def test_the_DRIVER_BANKS_each_runs_EXPERIMENT_beside_its_meta() -> None:
    # the writer is `inversion/study.py`'s, handed the driver's checkout reader; the call site and
    # its order after the meta are the driver's
    """The driver banks each run's experiment beside its meta."""
    src = "\n".join(
        (_REPO / p).read_text()
        for p in (
            "examples/run_case.py",
            "src/jaxmali/inversion/study.py",
            "src/jaxmali/inversion/run.py",
            "src/jaxmali/runtime/run.py",
        )
    )
    for needle in (
        'say(f"  EXPERIMENT {write_experiment(out_dir, tag, xcfg, git=_repo_git)}")',
        'commit = git("rev-parse", "HEAD")',
        "key = experiment_key(xcfg, commit=commit, dirty=dirty)",
        'path = os.path.join(out_dir, f"{tag}_experiment.json")',
        'json.dump({"config": xcfg.as_dict(), "key": key}, fh, indent=1, default=list)',
    ):
        assert needle in src, needle
    # the bank follows the meta, on rank 0
    meta = src.index('say(f"  META    {_arm_meta}")')
    assert 0 < src.index("write_experiment(out_dir, tag, xcfg, git=_repo_git)", meta) - meta < 200


def _an_arm(tmp_path: pathlib.Path) -> tuple[pathlib.Path, ExperimentConfig, dict]:
    """An arm with its meta, a case with one input, and the experiment that names both.

    Args:
        tmp_path: The row's directory.

    Returns:
        The arm's directory, the experiment, and the answers the run's git gives.
    """
    case = tmp_path / "case"
    case.mkdir()
    (case / "grid.nc").write_bytes(b"one")
    out = tmp_path / "arm"
    out.mkdir()
    (out / "meta.txt").write_text("commit abc\n")
    c = ExperimentConfig.from_argv(["drv", str(case), "--out-dir", str(out)], environ={})
    answers = {("rev-parse", "HEAD"): "abc", ("status", "--porcelain", "--untracked-files=all"): ""}
    return out, c, answers


def test_the_EXPERIMENT_KEY_is_hashed_BESIDE_the_run_and_its_record_is_whole_when_its_thread_ends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The experiment key is hashed beside the run, and its record is whole when its thread ends.

    The key's content hash (every input file through sha256) can take seconds on rank 0, so
    `write_experiment` returns the path at once and hashes on a non-daemon thread. The call must
    return while the key is still being computed: a spelling that computes it inline blocks here,
    and the row fails. When the thread ends, the JSON and the meta line are the record the inline
    call wrote. The negative control: a key that raises writes `experiment: FAILED` and interrupts
    the main thread, so a run that cannot key itself still stops.

    Args:
        tmp_path: The row's directory.
        monkeypatch: Pytest's patcher.
    """
    import threading

    from jaxmali.inversion import study

    release, entered = threading.Event(), threading.Event()
    real = study.experiment_key

    nice: list = []

    def slow_key(xcfg: ExperimentConfig, *, commit: str, dirty: list[str]) -> dict:
        import os

        nice.append(os.getpriority(os.PRIO_PROCESS, threading.get_native_id()))
        entered.set()
        assert release.wait(30), "the row never released the key"
        return real(xcfg, commit=commit, dirty=dirty)

    def join_key_threads() -> None:
        for t in threading.enumerate():
            if t.name == "experiment-key":
                t.join(30)

    out, c, answers = _an_arm(tmp_path)
    box: dict = {}

    def call() -> None:
        box["path"] = study.write_experiment(str(out), "t", c, git=lambda *a: answers[a])

    monkeypatch.setattr(study, "experiment_key", slow_key)
    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    caller.join(5.0)
    try:
        assert not caller.is_alive(), "the call waited for the key's hash: it is still inline"
        assert entered.wait(5.0), "the key was never computed"
        assert not (out / "t_experiment.json").exists(), "the record was written before its key"
    finally:
        release.set()
    join_key_threads()
    assert nice == [19], (
        f"the key's thread ran at nice {nice}: it competes with rank 0's own threads"
    )
    assert box["path"] == str(out / "t_experiment.json")
    rec = json.loads((out / "t_experiment.json").read_text())
    assert rec["key"] == real(c, commit="abc", dirty=[])
    assert rec["config"] == json.loads(json.dumps(c.as_dict(), default=list))
    assert (out / "meta.txt").read_text().splitlines()[-1] == (
        f"experiment: t_experiment.json key {rec['key']['key_sha256']} "
        f"config {rec['key']['config_sha256']}"
    )

    # the negative control: a key that cannot be computed stops the run
    interrupted: list = []
    monkeypatch.setattr("_thread.interrupt_main", lambda *a: interrupted.append(True))

    def bad_key(xcfg: ExperimentConfig, *, commit: str, dirty: list[str]) -> dict:
        raise OSError("an input vanished")

    monkeypatch.setattr(study, "experiment_key", bad_key)
    study.write_experiment(str(out), "u", c, git=lambda *a: answers[a])
    join_key_threads()
    assert interrupted == [True], "a key that failed did not interrupt the run"
    last = (out / "meta.txt").read_text().splitlines()[-1]
    assert last.startswith("experiment: FAILED OSError"), last
    assert not (out / "u_experiment.json").exists()
