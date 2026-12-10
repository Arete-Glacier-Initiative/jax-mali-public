"""The composed Newton product, its log10 chain included, certified on the humboldt twin.

The Newton method's Hessian-vector product is ``jvp(grad J)`` through the primitive node, the log10
control's chain included (`inversion.problem.hessian_operator`). The instrument is
`inversion.hessian_taylor`: at the run's start and along CG's first direction and a smooth random
one, the gradient's Taylor remainder ``|| g(z0 + eps v) - g(z0) - eps H v ||`` falls at slope 2
when ``H v`` is the Hessian's product, and at slope 1 when a term of it is missing.

The fixture is the synthetic twin on `assemblytruth_humboldt3km`, MALI's humboldt-3km case staged
with Albany's own state, observing its own surface velocity at a friction 0.6 times the case's,
which `test_fo_inversion` inverts: from the case's prior the misfit's gradient is large, so the
chain's curvature ``ln10 g_I v`` is a material share of the product. The control is the defect
the instrument targets, the product with the chain term dropped, read from the same gradients.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
from fo_inversion_twins import BUNDLE, build_twin_case, run

from jaxmali.inversion import hessian_taylor


def test_the_newton_product_with_its_log10_chain_is_certified_on_the_twin(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check the Newton product's Taylor remainder is second order, and the dropped chain's first.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    case = str(tmp_path / "case")
    build_twin_case(suite_bundle(BUNDLE), case, mu_factor=0.6)
    out = str(tmp_path / "out")
    flags = ("--invert", "newton-cg", "--prior", "case", "--node-kind", "primitive")
    res = run(case, out, *flags, "--certify-hessian", bank=False)
    with np.load(os.path.join(out, "twin_certify.npz")) as z:
        rows = json.loads(str(z["rows"]))
        bank = {k: np.asarray(z[k]) for k in z.files if k != "rows"}
    for name, row in rows.items():
        print(
            f"\n{name}: slopes {np.round(row['slopes'], 3).tolist()}, the dropped chain's "
            f"{np.round(row['slopes_defect'], 3).tolist()}, chain share {row['chain_share']:.3g}"
        )
    assert sorted(rows) == ["pg", "smooth"], sorted(rows)
    assert "CERTIFY PASS" in res["stdout"], res["stdout"][-2000:]
    for name, row in rows.items():
        assert row["hc2"], f"{name}: the dropped chain's remainder is not first order"
        assert row["hc1"], f"{name}: the Newton product's remainder is not second order"
        assert row["chain_share"] > 1e-3, f"{name}: the chain term is not material"
        # the control, recomputed from the banked gradients: the product less its chain term
        grads = list(bank[f"grads_{name}"])
        eps = tuple(float(e) for e in bank["eps"])
        dropped = bank[f"hv_{name}"] - bank[f"chain_{name}"]
        red = hessian_taylor.verdict(bank["g0"], grads, eps, dropped, bank[f"chain_{name}"])
        assert not red["hc1"], f"{name}: the product without its chain term reads second order"
