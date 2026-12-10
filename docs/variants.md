# Configuration: MALI's, the declared variants, the performance options

jax-mali's configuration follows MALI's. A case is a MALI case directory, and its options fall into
three kinds. Each resolved case prints all three, under three headings
(`core.config.resolution_report`):

```
  RESOLUTION  1. MALI's configuration
  RESOLUTION  2. declared variants
  RESOLUTION  3. performance options
```

1. **MALI's configuration**: the case's `namelist.landice`, `streams.landice` and
   `albany_input.yaml`, read as MALI reads them, and the MALI version the case reproduces.
2. **Declared variants**: a departure from MALI's arithmetic or physics, selected in the case's
   `namelist.jaxmali`. Each names MALI's value, reduces to it where it does not act, and is gated
   against MALI.
3. **Performance options**: how a run is computed (stores, preconditioners, retention, placement),
   never what is computed beyond solver tolerance. They are explained one by one in
   `docs/performance.md`.

## MALI's configuration

`core/config.py` reads the namelist and the Albany deck, and `core/streams.py` the streams file, as
MALI does. Every option is supported, constrained, ignored with a stated reason, or refused
(`core/coverage.py`). None is silently defaulted. A
supported option is a claim about a set of operations: the config obligation table in
`core/config.py` names each operation MALI performs under the option, cites it to MALI's source,
and names the callable on our side that performs it.

A case derived from another case, for instance a regional case cut from a production one, declares
its parent in `derivation.jaxmali`. It must match the parent's namelist and deck on every model
option or declare each departure with a reason. `Model.from_case` refuses an undeclared departure
(`core.config.case_departures`, `refuse_undeclared_departures`).

**The MALI version is configuration.** A case reproduces one MALI build. A reference case's
marker (`core.config.REFERENCE_MARKER_FILENAME`) names the build its outputs were made at, and
`core.config.reference_build` reads it from a case's chain of declared parents.

## Declared variants

Each variant is an entry of `FO_MODES` in `core/variants.py` with `kind = "variant"`. The table
gives each one's values, MALI's value and what departs; the entry's own text is the authority.
The seven smoothings replace a hard switch with a smooth or exact-area form for differentiation.
They are marked **experimental**: not yet fully proven, and not yet used in an inversion.

| variant | values | MALI's | what departs |
|---|---|---|---|
| `glp_smoothing` † | `none`, `cut`, `area`, `area_ste`, `smooth`, `ste` | `none` | a cut element's basal friction is integrated over its grounded part |
| `dynamic_extent_smoothing` † | `none`, `inherit` | `none` | the marine margin's dynamic mask is a fraction across `config_dynamic_thickness` |
| `marine_extension_smoothing` † | `none`, `softmin` | `none` | the marine extension's source cell is chosen by a softmin |
| `bmb_flotation_smoothing` † | `none`, `inherit` | `none` | the basal melt's flotation and ocean-connectivity gates are fractions |
| `lateral_front_smoothing` † | `none`, `derived` | `none` | the calving-front sideset's membership is a weight on a fixed superset |
| `margin_membership_smoothing` † | `none`, `derived` | `none` | the edge dynamic-margin membership in the uphill factor is a fraction |
| `front_maintenance_smoothing` † | `none`, `derived` | `none` | berg and island removal are fractions of the masks |
| `fed_tip_rule` | `none`, `ceiling` | `none` | a fed floating margin cell's demotion reference is its thinnest dynamic neighbour |
| `free_component_rule` | `none`, `out_of_solve` | `none` | an unsupported FE component leaves the velocity solve with its mass kept |
| `velocity_cap_rule` | `limit_fast_ice`, `none` | `limit_fast_ice` | `none` leaves the velocity as the solve returns it |
| `negative_layer_rule` | `none`, `mali_loop` | `none` | MALI's mass-balance arithmetic on a layer the upwind step left non-positive |
| `dirichlet_thickness_rule` | `none`, `held` | `none` | a regional domain's lateral Dirichlet cells keep their step-start thickness |
| `smb_step_rule` | `read`, `window_mean` | `read` | a fixed step applies the mean of the SMB records over the step |
| `sat_step_rule` | `read`, `window_mean` | `read` | the same for the thermal solve's surface boundary `min(T_air, 0 °C)` |
| `runoff_step_rule` | `read`, `window_mean` | `read` | the same for the face melt's runoff factor |
| `rk_prev_rule` | `before_face_melt`, `after_face_melt` | `before_face_melt` | an SSP-RK step's stages combine with the face-melted column |
| `budget_closure_rule` | `mali`, `per_step` | `mali` | six added budget members per stream; output only |

† experimental.

**Defaults.** A variant's default is MALI's value, except at three smoothing sites whose default is
still the smooth form: `glp_smoothing = cut`, `bmb_flotation_smoothing = inherit` and
`front_maintenance_smoothing = derived`. `configs/mali.jaxmali` selects MALI's value at every site,
and every gate that compares with MALI loads it (`reference.pin_mali_modes`,
`reference.pin_mali_config`). The staged cases state every mode in their own `namelist.jaxmali`.

**Three variants are gated at MALI's value only.** `lateral_front_smoothing`,
`margin_membership_smoothing` and `dirichlet_thickness_rule` name as their MALI gate the
free-running MISMIP+ 8 km transient against MALI's own (`tests/petsc/test_fo_transient.py`). Its arms
run `configs/mali.jaxmali`, `configs/smooth.jaxmali` and a selection of the dynamic-extent and
marine-extension variants, none of which selects these three, so it holds each at MALI's value;
their reduction rows hold each bitwise MALI's where it does not act. Where each acts, no row measures it against MALI's output: the
lateral weight needs a caller's fixed superset that no case file reaches, no shipped file selects
the margin membership, and the Dirichlet hold acts only on a regional domain's inflow cells. A gate
of each selected needs a fixture where it acts and MALI's run of it.

**Selecting a variant.** A case's `namelist.jaxmali` sits beside its deck, in the namelist's
`key = value` syntax, and MALI never reads it. An unknown key or an unsupported value raises, and
an absent key takes the entry's default. The run prints each variant under heading 2, with MALI's
value beside any that departs:

```
  RESOLUTION  2. declared variants
    ...
    smb_step_rule = window_mean  departs; MALI's is read
```

## How a variant is declared

A departure from MALI that cannot be closed becomes a declared variant. It is never recorded and
left (`docs/fidelity.md`). Declaring one means each of the following exists:

1. **The entry**, in `FO_MODES` (`core/variants.py`):
   - `values`, and `default`, which is MALI's value;
   - `refines`, the MALI option or options it is a sub-option of;
   - `kind = "variant"`, and `mali`, MALI's value;
   - `departs`, what departs from MALI, and `reduces`, the limit in which it is MALI's;
   - `mali_gate` and `reduction_row`, each a tuple of `(file, row)` pairs;
   - `experimental = True` for a smoothing, and only for a smoothing.
2. **Its reading.** A process-side variant is projected onto a `Config` field
   (`config_with_fo_modes`). A solver-side one is applied by `solver/fo/assembly.apply_fo_modes`.
   The code that acts on it reads that field, and the default's program is the program before the
   variant existed.
3. **The register row** in `parameterizations/thresholds.py`: a `DeclaredVariant` (in `VARIANTS`)
   for a smoothing, a `DeclaredRule` (in `RULE_VARIANTS`) for a rule. Each states the kernel, the
   kernel it reduces to at the default, and the `Threshold` it varies. The register's default is
   MALI's value.
4. **The reduction row**: a test showing the variant is MALI's value bitwise where its feature does
   not act. For a smoothing, the default-identity row (`tests/unit/test_declared_variants.py`) also drives the kernel's
   hard limit.
5. **The MALI gate**: a test that runs the variant selected against MALI's own output, on a fixture
   where the mechanism acts, with a negative control. A gate run at the default cannot see the
   variant.

`tests/unit/test_registry_separation.py` holds the declaration: every entry complete and every
`(file, row)` pair naming a row that exists; `configs/mali.jaxmali` resolving to MALI's value at
every variant; and the register's defaults equal to the entries' MALI values. Each of its rows is
also run on a copy with one defect injected, to show it can fail.

## The threshold register's forms

`parameterizations/thresholds.py` declares every threshold that switches the model's arithmetic, with
its form. The form decides the instrument a threshold owes:
- a **consistency** defect is reproduced, then fixed;
- a **blindness** defect hides from finite differences, so it is held by a coherent finite step;
- an **unreachable** one is held by showing its effect cannot grow.

The table below is the register's second record of the open rows. Its first two columns are parsed
and compared with the code by `tests/unit/test_declared_variants.py`
(`test_every_threshold_declares_a_form_and_its_instrument`), so the two records cannot drift apart.

<!-- THRESHOLD-FORMS: parsed by tests/unit/test_declared_variants.py; edit alongside src/jaxmali/parameterizations/thresholds.py -->

| threshold | form | instrument it owes | gate |
|---|---|---|---|
| `marine_extension_source_argmin` | blindness | a coherent finite step above the flip scale, with the realised objective as the oracle, over a distribution of draws, not one | `test_fo_adjoint.py`, `test_fem_construction.py`: 15.1–20.3 % of the predicted change is lost; the weighted-source variant is not built |
| `lateral_front_traction_sideset` | blindness | a coherent finite step above the flip scale, with the realised objective as the oracle, over a distribution of draws, not one | `test_fo_mask_staircase.py`, `test_fem_construction.py`: the smooth weight (`lateral_front_smoothing`, default `none`) is built and gated bitwise. It needs a lateral superset, which `fo_static` does not supply, and it raises rather than degrade without one |
| `adaptive_dt_whole_second_floor` | blindness | a coherent finite step above the flip scale, with the realised objective as the oracle, over a distribution of draws, not one | none |
| `flotation_crossing_step_limit` | blindness | a coherent finite step above the flip scale, with the realised objective as the oracle, over a distribution of draws, not one | none as a blindness instrument. The limit (`dt_limit = flotation_crossing`) is a step control, MALI's step bitwise wherever no cell crosses. Under `dt_derivative = through`, `test_dt_derivative.py` reads the limited walk's gradient against central finite differences (2.7e-6). Trigger: a transient inversion under the limit whose step count or gradient norm jumps near flotation |
| `movingtop_fabricated_bathymetry` | consistency | MALI-side finite differences of MALI's own forward (never the cross gate, which is circular), then FO-side finite differences | `test_fo_cross_adjoint.py`, `test_fo_assembly.py` |
| `surface_height_unregistered` | unreachable | a window-length sweep, N in {1, 5, 10}, with monotone growth asserted gone and an N = 1 control | `test_fo_cross_adjoint.py` |
| `pressure_melting_point_basal_switch` | unclassified | none until classified: the instrument follows from the form, so classifying it (three reads, no solve) comes first | none. Trigger: a coherent basal-temperature step across the pressure-melting point on `enthalpybenchA_1000m_temp100k_warm` or `eismint2f_25km_thermaladv200y` |
| `paterson_budd_switch_temperature` | unclassified | none until classified. The law is C0, so the screen returns not-blindness, and the question becomes a forward-discretization one: is our branch point Albany's? | none. Trigger: the same fixtures, straddling 263.15 K |
| `crevasse_damage_threshold` | unclassified | none until classified. A whole-column staircase at damage ≥ 0.95, which the law reaches only through the calved set's boolean, so no derivative crosses it | none. Trigger: a derivative path through calving. The forward was measured MALI's, with the calved set bitwise, on a regional MALI run |
<!-- /THRESHOLD-FORMS -->

## The worked example: `smb_step_rule = window_mean`

**What departs.** MALI applies a monthly SMB stream on a schedule where every step ends on the
record grid: MALI's monthly-forced runs step one calendar month at a time
(`config_adaptive_timestep_force_interval`). A fixed step longer than a month cannot. Under `read`,
MALI's rule, each step applies the one record the clock reads for it (`model.forcing_read`). At a
step of 0.2 a that is January, March, May, August and October, and at 1/3 a it is January, May and
September; the other months never reach the ice. `window_mean` applies each record for its share
of the step. Over a year that is the month-weighted mean that MALI's month-long steps apply.

**The entry** (`core/variants.py`, row names shortened):

```python
"smb_step_rule": {
    "values": {"read", "window_mean"},
    "default": "read",
    "refines": ("config_smb_source",),
    "kind": "variant",
    "mali": "read",
    "departs": (
        "`window_mean` applies the mean of the SMB records over a fixed step, where MALI "
        "applies the record read at the step's end"
    ),
    "reduces": "`read`, bitwise, on MALI's schedule (no record boundary inside a step)",
    "mali_gate_owed": (
        "a public MALI fixture where the rule acts: its MALI rows compared on a case that "
        "is not public"
    ),
    "reduction_row": (
        ("tests/unit/test_forcing_streams.py", "test_the_SMB_STEP_RULE_default_READS_and_..."),
    ),
},
```

**Its reading.** `config_with_fo_modes` projects the mode onto `Config.smb_step_rule`. When the case
builds its forcing, `model.py` wraps the SMB field in `forcing.streams.StepMeanField` if the mode is
`window_mean`. That field reads the step's `dt` and averages the records over the window. The
default's field never reads `dt`.

**The register row.** `parameterizations/thresholds.py` declares it as a `DeclaredRule` with
selector `smb_step_rule` and default `read`, varying the `Threshold` `smb_step_window`. That
threshold names the jump the rule makes (5 of 12 records at 0.2 a) and the rows that close it.

**The reduction row** (`tests/unit/test_forcing_streams.py`, 0 solves), in three clauses:
1. the default's program is the program before the variant: `sources` traced with and without the
   step's `dt` gives the same jaxpr text;
2. the hard limit: on MALI's own schedule, and with each month split in two, the window mean is the
   read rule, and thickness is bitwise at every step;
3. it acts: at fixed steps of 0.2 a and 1/3 a the read rule applies the hand-computed months above,
   and the window mean applies the year's month-weighted mean to round-off.

**The MALI gate.** The rule was held to a MALI run at the Antarctic configuration on a 4 km
mesh, every step one calendar month, whose regional statistics book MALI's applied grounded SMB on
the 16 ISMIP6 regions at each monthly record. That case is not public, so its rows are not in this
tree, and the entry names the gate it owes (`mali_gate_owed`): a public MALI fixture where the rule
acts. A variant with no MALI row runnable on a public case declares what it owes in place of
`mali_gate`, and `tests/unit/test_gate_declarations.py` holds the one or the other.

The threshold register records what was measured: against that run's booking, at fixed steps of
1/5 a and 1/3 a, the default departed by up to 23.8 % in a region and the variant by 0.78 %.

**Selecting it.** A case with a fixed step longer than its forcing's interval writes
`smb_step_rule = window_mean` in its `namelist.jaxmali`. The run then prints it under heading 2
as a departure, with MALI's `read` beside it.

## Performance options

The third kind is configuration, not a MALI variant. Each option and what its values do is in
`docs/performance.md`, and `tests/unit/test_performance_doc.py` holds that document to the
registry.
