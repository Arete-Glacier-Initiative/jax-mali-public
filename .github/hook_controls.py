"""The pre-commit hooks' negative controls: each hook must fail on a violation of its own.

    python .github/hook_controls.py

The repository's tracked files are copied into a fresh git repository in a temporary directory,
and the hooks first pass there on every file, so the copy alone fails none of them. Each control
then adds one module holding its violation, in each home of `HOMES` in turn, checks that the module
is staged, and runs its hook alone. The script fails unless every hook fails on its control in
every home. The hooks import the copy's own
`src`, as `tests/conftest.py` requires.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The directories a control is planted in: the model's package and the reference harness.
HOMES = ("src/jaxmali", "tools/mali_reference")

#: The type check's control: a call that passes a list where the signature declares a tuple.
MISTYPED_CALL = (
    '"""A control."""\n\n\ndef total(values: tuple[int, ...]) -> int:\n    return sum(values)\n\n\n'
    "VALUE = total([1, 2])\n"
)

#: Each hook's control: the module added under each home, and its text.
CONTROLS = {
    # a line the formatter rewrites
    "ruff-format": ("control_format.py", '"""A control."""\n\nVALUE = ( 1 )\n'),
    # an unused import
    "ruff-check": ("control_check.py", '"""A control."""\n\nimport os\n'),
    # a module of 3,001 lines, one over pylint's 3,000
    "pylint": (
        "control_pylint.py",
        '"""A control."""\n\n' + "".join(f"VALUE_{i} = {i}\n" for i in range(2999)),
    ),
    # an unused import kept with `noqa` outside an `__init__.py`
    "code-standards": ("control_standards.py", '"""A control."""\n\nimport os  # noqa: F401\n'),
    # a call that passes a list where the signature declares another type
    "mypy": ("control_mypy.py", MISTYPED_CALL),
    # the same in a conftest, which the type check reads alone
    "mypy-conftest": ("conftest.py", MISTYPED_CALL),
}


def _git(cwd: pathlib.Path, *args: str) -> str:
    """Run git in ``cwd``.

    Args:
        cwd: The repository.
        *args: Git's arguments.

    Returns:
        Its standard output.
    """
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout


def _copy_tree(dest: pathlib.Path) -> None:
    """Copy the tracked files into ``dest``, a fresh git repository with every file staged.

    Args:
        dest: The copy's root, which must not exist.
    """
    for rel in filter(None, _git(ROOT, "ls-files", "-z").split("\0")):
        source = ROOT / rel
        if source.is_file():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    _git(dest, "init", "-q")
    _git(dest, "add", "-A")


def main() -> int:
    """Run the hooks on the copy, then each hook on its control.

    Returns:
        0 when the copy passes and every control is red, 1 otherwise.
    """
    with tempfile.TemporaryDirectory() as tmp:
        dest = pathlib.Path(tmp) / "tree"
        _copy_tree(dest)
        env = {**os.environ, "PYTHONPATH": str(dest / "src")}
        hooks = [sys.executable, "-m", "pre_commit", "run", "--all-files"]
        if subprocess.run(hooks, cwd=dest, env=env, check=False).returncode != 0:
            print("the hooks fail on the copy itself, so no control could show its own violation")
            return 1
        passed = []
        for home in HOMES:
            for hook, (name, text) in CONTROLS.items():
                module = dest / home / name
                module.write_text(text)
                _git(dest, "add", str(module))
                if f"{home}/{name}" not in _git(dest, "ls-files").split("\n"):
                    print(f"{hook} in {home}: the control did not land")
                    return 1
                rc = subprocess.run([*hooks, hook], cwd=dest, env=env, check=False).returncode
                print(f"{hook} in {home}: control {'red' if rc else 'PASSED'} (exit {rc})")
                if rc == 0:
                    passed.append(f"{hook} in {home}")
                _git(dest, "rm", "-q", "--cached", str(module))
                module.unlink()
    if passed:
        print(f"hooks that passed their control: {passed}")
        return 1
    print(f"{len(CONTROLS) * len(HOMES)} controls, all red")
    return 0


if __name__ == "__main__":
    sys.exit(main())
