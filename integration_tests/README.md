# Integration tests

End-to-end tests: the real `PQ` binary is run on an input file and its output is compared with
stored reference data. This page says **what they cover, what they do not cover, and what they
cannot cover**, including the combinations of features that are *not independent* of each other.
It was written by reading the inputs of all tests and the code paths behind them; where a
statement is an inference from the code and not something a test proves, it says so.

Contents: [How the tests work](#how-the-tests-work) ·
[The tests](#the-tests) · [Coverage by feature](#coverage-by-feature) ·
[Feature coupling](#feature-coupling-which-coverage-carries-over-and-which-does-not) ·
[What the checks cannot see](#what-the-checks-cannot-see) ·
[What cannot be covered here](#what-cannot-be-covered-here) · [Suggested next tests](#suggested-next-tests) ·
[Adding a test](#adding-a-test)

Legend used below: **yes** = a test runs it and compares the result; **partly** = covered only in a
setting that leaves relevant variants open (the note says which); **no** = no integration test.
"Elsewhere" names the other place that exercises it: **unit** = `tests/src` (GoogleTest),
**regression** = `tests/regression` (ctest, runs in every build job), **example** = `examples/`
(documentation inputs; only `oh_mm_hessian` and `h2o_mm` are also run here).

## How the tests work

- `pytest integration_tests` from the repository root, with `build/apps/PQ` built (Release).
  Set `PQ_BUILD_DIR` (e.g. `PQ_BUILD_DIR=.build pytest integration_tests`) to use a different build
  directory than `build`; `os.path.join` makes an absolute path work too.
  CI runs them in the Release jobs on x86_64 and arm (`ci_build.yml`), in a conda environment with
  `dftbplus`, `xtb`, `pyscf==2.15.1`, `fennol`, `jax`, `ase` and `pqanalysis`.
- Test data lives in `<name>.zip` next to the test directory (extracted once into `.zip_cache/`);
  each test copies it into `tmpdir/`, runs `PQ`, and asserts that `stderr` is empty.
- `analysis.check_pq_output(prefix, folder, ref_folder="ref_data", force_atol=0.0, extra_outputs=EXTRA_OUTPUTS)`
  compares with the reference:
  the **trajectory** (`.xyz`), **velocities** (`.vel`), **forces** (`.force`), **charges**
  (`.chrg`) with `isclose`, and the **energy file** (`.en`, all columns except the last two, which
  are the momentum and the loop time as far as I can tell) plus its column description.
  It also compares the **restart** (`.rst`), **box** (`.box`), **stress** (`.stress`), **virial**
  (`.vir`) and **momentum** (`.mom`) files (`outputs.py`, unit tested in
  `scripts/tests/test_integration_outputs.py`); the tolerance is relative to the largest component
  of the tensor or vector. A missing reference file is an error: reference directories that have
  only the trajectories and the energy file are compared with `extra_outputs=()`.
  The reference files are named `ref_data*` inside each zip; a test variant uses its own
  `ref_data_<variant>` directory. Tests that use dftb+ pass `force_atol=DFTB_FORCE_ATOL`, an
  absolute tolerance for its noisy forces; all other tests compare forces with the relative one only.
- A failing test says what went wrong. If `PQ` exits with a non-zero status, `execute_pq` fails with
  the command, the exit status, the end of stdout (where PQ prints its error) and stderr. If a file
  differs from its reference, `check_pq_output` names the file and reports the worst value (frame,
  atom, column, both values), how many values are out of tolerance, and which frame headers (the
  box) differ. The messages are made in `diagnostics.py`, which has unit tests in
  `scripts/tests/test_integration_diagnostics.py`.
- `oh_mm_hessian` does not use reference data: it checks that the Hessian file is a finite
  6 x 6 matrix, the info file, and the error message of one invalid input (its Hessian is the zero
  matrix). `hessian_bond` checks the values against the analytic Hessian of a harmonic bond, `hessian_terms`
  against finite differences of the energy formulas of an angle, a dihedral, an improper dihedral and a
  non-bonded pair.
- Runs are **2 to 10 steps** long. These tests find "the output changed", not "the physics is right
  over a long run".

## The tests

| Test (directory) | Input | Job | System | What it combines |
|---|---|---|---|---|
| `cgo` `test_cgo` | `run-01.in` | `mm-md` | 1475 atoms, cubic box 27.4 Å, 10 steps | NVE, Buckingham + GUFF file, Wolf Coulomb, brute-force neighbours |
| `cgo` `test_cgo_cellList` | `run-01_celllist.in` | `mm-md` | same | same as above with `cell-list = on` |
| `cgo` `test_cgo_NPT` | `run-01_NPT.in` | `mm-md` | same | Berendsen thermostat + Berendsen manostat (isotropic), molecular virial, `output_freq = 2` |
| `cgo` `test_cgo_atomic_virial` | `run-01_atomic_virial.in` | `mm-md` | same | the NPT run with `virial = atomic` |
| `cgo` `test_cgo_temperature_ramp` | `run-01_temp_ramp.in` | `mm-md` | same | Berendsen thermostat with `start_temp`, `temp_ramp_steps`, `temp_ramp_frequency`; also checks the ramp lines of the log |
| `cgo` `test_cgo_nose_hoover_ramp` | `run-01_nose_hoover.in` | `mm-md` | same | Nose-Hoover chain (length 3, `coupling_frequency = 3000`) with a ramp from 900 to 998.15 K; deterministic, compared with `ref_data_nose_hoover`; fails on NaN (a chain driven far from the system temperature, e.g. a ramp start of 600 K, blows up) |
| `cgo` `test_cgo_stochastic_thermostat_follows_the_seed` (2 tests) | `run-01.in` with `velocity_rescaling` or `langevin` and `random_seed` | `mm-md` | same | no reference (stochastic): the same seed gives the same xyz/vel/force/energies bit for bit, another seed another run, and the thermostat changes the run compared with NVE |
| `cgo` `test_cgo_stochastic_thermostat_reaches_the_target_temperature` (2 tests) | `run-01.in` with `velocity_rescaling` or `langevin`, `nstep = 200` | `mm-md` | same | no reference (statistical): strong coupling cools the system from 1000 K to 500 K, the average temperature of the second half of the run is within 5 % of the target |
| `cgo` `test_cgo_berendsen_manostat_isotropy` (2 tests) | `run-01_NPT_anisotropic.in`, `run-01_NPT_xy.in` | `mm-md` | same | the NPT run with a manostat relaxation time of 0.1 ps and `isotropy = anisotropic` or `xy` (semi-isotropic); compared with `ref_data_NPT_anisotropic` / `ref_data_NPT_xy` (the box is in every frame header); fails on NaN |
| `cgo` `test_cgo_anisotropic_manostat_keeps_a_fixed_axis` | the anisotropic NPT run with `fixed_axis = z` | `mm-md` | same | z stays at 27.44205774 in every frame, x moves by more than 1e-3, and without the fixed axis z moves (no reference) |
| `cgo` `test_cgo_anisotropic_manostat_with_the_cell_list` (2 tests) | the anisotropic NPT run with `cell-list = on`, with the default and with `cell-number = 16` | `mm-md` | same | three different, differently moving box lengths; must equal the brute-force reference `ref_data_NPT_anisotropic` |
| `cgo` `test_cgo_stochastic_manostat_follows_the_seed` | NPT run with `manostat = stochastic_rescaling`, `random_seed` and a temperature ramp (900 to 998.15 K) | `mm-md` | same | no reference (stochastic): the same seed gives the same xyz/vel/force/box/energies bit for bit, another seed another box, and the ramp changes the run |
| `cgo` `test_cgo_stochastic_manostat_reaches_the_target_pressure` | NPT run with `manostat = stochastic_rescaling`, `pressure = 20000`, `nstep = 200` | `mm-md` | same | no reference (statistical): the average pressure of the second half is the target within 5000 bar (without a manostat it is negative), and the random part of every volume change has the mean and width of the equation |
| `cgo` `test_cgo_NPT_cellList` | `run-01_NPT.in` with `cell-list = on` | `mm-md` | same | the NPT run with the cell list against the brute-force NPT reference (`ref_data_NPT`); the box hardly moves (0.01 %) |
| `cgo` `test_cgo_NPT_cellList_follows_a_moving_box` (2 tests) | `run-01_NPT.in` with `cell-list = on; cell-number = 15`, `rcoulomb = 10.9`, a manostat relaxation time of 0.1 ps, and the Berendsen or the stochastic rescaling manostat | `mm-md` | same | the box moves between about 26.6 and 31.5 Angstrom in 10 steps and the neighbour cell count changes from 6 to 7; every frame (xyz, vel, force), the box and the energies must equal the same run without the cell list (no reference data) |
| `cgo` `test_cgo_restart_round_trip` (3 tests) | `run-01.in` (NVE), `run-01_NPT.in`, `run-01.in` with a Nose-Hoover chain | `mm-md` | same | a 10-step run against 5 steps plus 5 more from the `.rst` the first part wrote; the final `.rst` and the last frames of `.xyz`, `.vel` and `.force` must be **identical to the byte** (the restart file keeps every digit), and the step counter, the box and the chain levels are checked. Builds its three inputs from the existing ones, no reference data |
| `chig` `test_chig` | `run-01.in` | `mm-md` | chignolin in water, 7382 atoms, 10 steps of 0.5 fs | `force-field = on` (bonds, angles, dihedrals, impropers, LJ from the parameter file, topology with 191 linker `*` entries), intra-nonbonded file, SHAKE/RATTLE, Wolf |
| `chig` `test_chig_cell_list_equals_brute_force` (2 tests) | `run-01.in` with `rcoulomb = 10`, 5 steps, with and without `cell-list = on` (7 and 9 cells) | `mm-md` | same | force field, topology, intra non-bonded file, SHAKE and Wolf with the cell list; the runs must agree (no reference); the reference run's cutoff of 20 Å cannot be used because the cell list needs a box of at least twice the cutoff, the box is 40 to 43 Å |
| `mshake` `test_mshake_water` | `run-01.in` | `mm-md` | 2000 TIP3P waters (6000 atoms), box 39.4 Å, 10 steps, Berendsen thermostat, `output_freq = 5` | `shake = mshake` with `mshake_file` (the `h2o_mm-mshake` example, with a deterministic thermostat); compared with `ref_data`, and independently every water keeps its O-H and H-H distances (2e-8 Å off) and has no relative velocity along a bond (3e-7 of its size) in every frame |
| `mshake` `test_mshake_water_with_a_manostat` | `run-01.in` with `manostat = berendsen`, `p_relaxation = 0.01` | `mm-md` | same | the box changes between all written frames, and every water keeps its distances and has no relative velocity along a bond, with the tolerances of `test_mshake_water` (no reference) |
| `mshake_molecules` `test_mshake_with_several_molecule_types` | `run.in`, the other files are written by the test | `mm-md` | 27 molecules of 4 types (water, N2, ammonia, a diatomic with a harmonic bond), box 14 Å, 400 steps of 0.5 fs, `force-field = on` | M-SHAKE with several types, listed in another order than the moldescriptor, molecules across the boundary: distances and bond velocities of the constrained molecules, the free bond vibrates, total energy and momentum are conserved, the temperature counts one degree of freedom less per constraint (no reference) |
| `water_models` `test_the_energies_and_forces_of_a_water_model` (78 tests) | `run.in`, start file written by the test | `mm-md` | 2 waters, box 24 Å, 1 step | all 10 models with the same intra and inter model and three mixed pairs, brute force and cell list, in the middle of the box, with the periodic boundary between the waters and with the boundary through a water: the energies against the formulas, the forces against their numerical derivative (no reference) |
| `water_models` `test_a_rigid_water_model_keeps_its_geometry` (6 tests) | same, 50 steps of 1 fs | `mm-md` | same | the rigid models started with wrong O-H bonds: every frame has the O-H and H-H distances of the model |
| `enhanced_sampling` (30 tests) | `run.in`, start file and CV file written by the test | `mm-md` | 2 SPC/Fw waters, box 24 Å, 1 to 400 steps | harmonic biases on a distance, an angle and a dihedral, also across the periodic boundary: CV, energy, forces and atomic virial against the formulas, energy conservation, averages of the energy file, the columns of the CV file with two biases on one CV, CVs without a bias change nothing, and the error messages of wrong input; no reference data |
| `enhanced_sampling` `test_a_bias_acts_on_a_qm_run` | `pyscf/run-01.in`, 1 step | `qm-md` | 9 atoms | a bias on the O-O distance is added to the Hartree-Fock forces |
| `dftbplus` | `run-01.in` | `qm-md` | 9 atoms, 100 Å box, 2 steps | external DFTB+ runner with the periodic-stress script and a custom `dftb_file` |
| `dftbplus` `test_dftbplus_triclinic_box` | `run-01_triclinic.in` | `qm-md` | 9 atoms, triclinic box 9 x 10 x 11 Å with angles 75, 80, 70°, 2 steps | NVE; compared with `ref_data_triclinic`, and the lattice written for DFTB+ (`geom.gen`) must have exactly these lengths and angles; the box is small so that the periodic images interact |
| `dftbplus` `test_dftbplus_triclinic_box_full_anisotropic_manostat` | `run-01_triclinic_npt.in` | `qm-md` | same, 6 steps | Berendsen thermostat + Berendsen manostat with `isotropy = full_anisotropic` (DFTB+ stress): all three angles and lengths change; compared with `ref_data_triclinic_npt` |
| `dftbplus` `test_dftbplus_triclinic_box_anisotropic_manostat_keeps_the_angles` | the NPT input with `isotropy = anisotropic` | `qm-md` | same | the angles stay at 75, 80, 70° in every frame and the lengths move (no reference) |
| `dftbplus` `test_dftbplus_full_anisotropic_manostat_from_a_box_with_right_angles` | the NPT input with a start box without angles (`Box 9 10 11`) and `isotropy = full_anisotropic` | `qm-md` | same | the angles must change from 90° (issue #1297: the box used to stay orthorhombic and only the molecules were sheared) |
| `cgo` `test_mm_md_refuses_a_full_anisotropic_manostat` | `run-01_NPT_anisotropic.in` with `isotropy = full_anisotropic` | `mm-md` | cgo | PQ exits with "isotropy = full_anisotropic needs a triclinic box" (issue #1297; used to explode the box silently); to be replaced when MM-MD supports triclinic boxes (issue #910) |
| `cgo` `test_mm_md_refuses_a_triclinic_box` | `run-01.in` with a triclinic `Box` line in the start file | `mm-md` | cgo | PQ exits with "Triclinic box is only supported for QM-MD and RP-QM-MD" (issue #910); has to be replaced by a real test when MM-MD supports triclinic boxes |
| `ase-dftbplus` | `run-01.in` | `qm-md` | 9 atoms, 2 steps | ASE DFTB+ with the `3ob` Slater-Koster set |
| `ase-xtb` | `run-01.in` | `qm-md` | 9 atoms, 2 steps | ASE xTB, GFN2 |
| `pyscf` | `run-01.in` | `qm-md` | 9 atoms, 2 steps | PySCF runner with the Hartree-Fock script |
| `fennol` | `run-01.in` | `qm-md` | 9 atoms, 2 steps | FeNNol ANI-1x model on CPU (`gpu_preprocessing = false`) |
| `mace` (2 inputs) | `run-01.in`, `run-02.in` | `qm-md` | 9 atoms, 2 steps | MACE-OFF and MACE-MP, small model. **Skipped in CI** (needs `torch`, `mace` and a CUDA device) |
| `mace_ultrafast` (2 inputs) | the `mace` inputs with `mace_mode = ultrafast` | `qm-md` | 9 atoms, 2 steps | the same runs and reference on the CPU, `rtol = 1e-4` (Symmetrix splines); PQ converts the models with mace-torch. **Skipped in CI** (needs `mace`) |
| `qm-mm/*` (8 tests) | `run-01.in` in 8 directories | `qmmm-md` | one K ion + 2000 waters (6001 atoms), box 39 Å, 2 steps | DFTB+ as QM program, Berendsen thermostat; the 8 = smoothing `hotspot`/`exact` x `brute_force`/`cell_list` x (`force-field = bonded` with topology \| `force-field = off` with a water model) |
| `qm-mm` `test_qmmm_a_molecule_changes_its_zone` | the `exact`, `brute_force`, bonded input with `nstep = 8` | `qmmm-md` | same | a water moves from outside the layer radius into the smoothing zone (the number of smoothing molecules goes from 2 to 3; no reference) |
| `qm-mm` `test_qmmm_forced_lists_override_the_distance` | the same input with `core_radius = 3.0`, 1 step | `qmmm-md` | same | `forced_core_list` and `forced_layer_list` with a water outside the layer radius add 3 atoms to the number of QM atoms, `forced_outer_list` with a water inside the core radius removes 3 (no reference) |
| `oh_mm_hessian` (4 tests) | `run-01.in`, `run-02-no-opt.in` | `mm-hessian` | 2 atoms | optimisation then Hessian, Hessian alone, with and without `max-learning-rate`, and the error for a minimum learning rate not below the maximum |
| `oh_mm_hessian` `test_start_file_without_atoms` (13 tests) | `mm-md`, `mm-md` with the Nose-Hoover chain, `mm-opt` and `mm-hessian` with a start file that has a box only, is empty or has only a comment | `mm-md`, `mm-opt`, `mm-hessian` | no atoms | PQ exits with status 1 and `Start file "..." contains no atoms` (issue #1238; before: zeros, a segmentation fault in `mm-opt`, NaN in the restart file with the Nose-Hoover chain); and the example start file is still accepted |
| `mm_without_python` | `examples/h2o_mm/run-01.in`, 5 steps | `mm-md` | water | `PATH` without any Python: an MM run must not start the embedded Python, stderr stays empty (#1264) |
| `hessian_bond` `test_numerical_hessian_equals_the_analytic_one` (6 tests) | `run.in` with `hessian_builder` central, forward, five_point and a stretched or an equilibrium start file | `mm-hessian` | one tilted O-H bond (harmonic, k = 500, r0 = 1 Å), `force-field = bonded` | the Hessian equals the analytic `k (u u^T + (1 - r0/r)(1 - u u^T))` blocks within the error of each stencil (central 4e-5, forward 0.1, five point 6e-11 at a displacement of 0.001 Å; the stretched bond must also not be *more* accurate than its stencil allows); symmetric; shifting both atoms costs no energy (except forward) |
| `hessian_bond` `test_central_hessian_error_follows_the_displacement` | displacement 0.001 and 0.002 | `mm-hessian` | same | the central error grows as the displacement squared (ratio 3 to 5) |
| `hessian_bond` `test_hessian_info_file_describes_the_run` | five_point | `mm-hessian` | same | builder, displacement, definition (-dF_i/dx_j) and unit (kcal/mol/Å²) of the info file |
| `hessian_bond` `test_analytic_builder_is_refused_for_the_mm_evaluator` | `hessian_builder = analytic` | `mm-hessian` | same | "The selected evaluator does not support analytic Hessians" |
| `hessian_terms` `test_hessian_of_a_harmonic_angle` (2 tests) | `run.in`, the files are written by the test; a 104° and a 160° angle | `mm-hessian` | 3 atoms, harmonic angle (k = 80 kcal/mol/rad², a0 = 104.5°), `force-field = bonded` | every element of the five point Hessian equals the Hessian of the energy formula, which is differentiated twice by fourth order finite differences in the test (within 1e-5); symmetric; a shift of the system costs no energy |
| `hessian_terms` `test_hessian_of_a_dihedral_and_an_improper_dihedral` (12 tests) | dihedrals and improper dihedrals with periodicity 1, 2 and 3 and phases 0°, 40° and 200°, two geometries | `mm-hessian` | 4 atoms, `E = k (1 + cos(n phi - phase))` with the IUPAC angle of the atoms in topology order (an improper dihedral is the same function) | same; the sign of the phase, the periodicity, the order of the atoms and a 0.1 % error of k are each detected |
| `hessian_terms` `test_hessian_of_a_non_bonded_pair` (4 tests) | an argon and a neon atom in two molecules, at 3.2 Å, 7.1 Å, 8.9 Å (inside) and 9.8 Å (beyond the cutoff 9 Å) | `mm-hessian` | `force-field = on`, Lennard-Jones (c6 = -800, c12 = 40000) plus the shifted Coulomb potential of the charges +0.5 and -0.5 | the Hessian of the pair with the energy and force shift of both potentials (the Hessian is 0 beyond the cutoff); a missing shift or a swapped c6/c12 is detected |
| `hessian_terms` `test_hessian_is_built_at_the_optimized_geometry` | `optimize_before_hessian = true`, steepest descent | `mm-hessian` | the 104° angle | the angle of the written restart file is the equilibrium angle (within 1e-6°) and the Hessian equals the reference Hessian at that geometry, not at the input geometry |
| `hessian_terms` `test_no_hessian_is_written_if_the_optimization_does_not_converge` | `nstep = 5` | `mm-hessian` | same | PQ exits with status 1 and "Optimizer did not converge after 5 epochs"; no Hessian file |
| `optimizer` `test_steepest_descent_with_a_constant_learning_rate` | `opt.in` (template in the test): `mm-opt`, steepest descent, `initial-learning-rate = 5e-4` | `mm-opt` | the `hessian_bond` O-H bond stretched to 1.65 Å (harmonic, k = 500, r0 = 1 Å) | every written frame and every row of the `.opt` file (energy change, relative change, largest force component, RMS force) equals a Python model of the optimiser; the distance error halves with every update; the run converges (RMS force below 5) at the epoch of the model |
| `optimizer` `test_steepest_descent_with_an_exponential_decay` | `learning-rate-strategy = exponential-decay`, `learning-rate-decay = 2` | `mm-opt` | same | the same comparison with `lr0 * exp(-decay * step / nstep)` |
| `optimizer` `test_steepest_descent_with_a_constant_decay` (2 tests) | `constant-decay`, `learning-rate-decay = 3e-5`, `learning-rate-update-freq` 1 and 2 | `mm-opt` | same | the same with `lr - decay` after every `update-freq` steps |
| `optimizer` `test_the_minimum_learning_rate_stops_a_decay` | `constant-decay` with `min-learning-rate = 2e-4` | `mm-opt` | same | the learning rate stays at the minimum, with the warning in the log |
| `optimizer` `test_adam` | `optimizer = adam`, `initial-learning-rate = 0.01`, `nstep = 40` | `mm-opt` | same | 23 updates of Adam (beta 0.9 and 0.999, epsilon 1e-8, first step 1) equal the Python model; the first update moves every coordinate by the learning rate |
| `optimizer` `test_an_optimisation_that_does_not_converge_fails_with_the_epochs` | `nstep = 3`, a threshold that is not reached | `mm-opt` | same | exit status 1 and "Optimizer did not converge after 3 epochs" |
| `optimizer` `test_the_energy_convergence_strategies` | `energy-conv-strategy` rigorous, loose, absolute, relative with `abs-energy-conv` 1.0 or 1e-6 and `rel-energy-conv` 1.0 or 0.5 (16 runs) | `mm-opt` | same | the energy change of the Python model decides: it is 0.75 of the energy in every update, so a relative threshold of 1.0 is met by the first update and 0.5 never; the run converges at the epoch of the model or ends with "did not converge after 20 epochs" |
| `optimizer` `test_the_force_criteria_converge_together` | `max-force-conv` and `rms-force-conv` of 5/1e10, 1/50, 50/1 and 1/1 | `mm-opt` | same | converged at the first update with both forces below their thresholds |
| `optimizer` `test_only_the_criteria_set_by_the_input_are_used` | only one of `max-force-conv`, `rms-force-conv`, `abs-energy-conv`, `rel-energy-conv` | `mm-opt` | same | converged by that criterion alone; the defaults of the others would never be met |
| `optimizer` `test_a_criterion_can_be_switched_off` | `use-rms-force-conv = false` next to an `rms-force-conv` that is never met | `mm-opt` | same | converges by the max force; without the switch the run does not converge |

In the `qm-mm` tests each of four water models appears in exactly one test, so it is always combined with one particular
smoothing method and neighbour search: `spc_fw` (exact, brute force), `spc-mtr` (exact, cell
list), `tip3p` (hotspot, brute force), `spc_e` (hotspot, cell list). In every
`qm-mm` test intra- and intermolecular model are the same.

## Coverage by feature

### Job types

| Feature | Status |
|---|---|
| `mm-md` | yes (`cgo`, `chig`) |
| `qm-md` | yes, DFTB+, ASE DFTB+, ASE xTB, PySCF, FeNNol (MACE skipped) |
| `qmmm-md` | partly: DFTB+ only, at most 8 steps, one zone change (see coupling section) |
| `mm-opt` | yes for a harmonic bond (`optimizer`: steepest descent and Adam against a Python model, 7 to 23 updates). Not: more than 2 atoms, other force field terms, periodic images. Elsewhere: unit (`tests/src/opt`) |
| `mm-hessian` | yes for a harmonic bond (`hessian_bond`: values against the analytic Hessian), an angle, a dihedral, an improper dihedral and a Lennard-Jones plus Coulomb pair (`hessian_terms`: values against finite differences of the energy formula); `oh_mm_hessian` only checks the shape (its two atoms do not interact, the Hessian is the zero matrix). Not: periodic images, several terms at once, more than 4 atoms |
| `qm-rpmd` (ring polymer) | no. Elsewhere: regression (`qm-rpmd-mpi-smoke`, MPI build, one smoke step), example |

### Integrator, thermostat, ramp, manostat, kinetics

| Feature | Status |
|---|---|
| Velocity Verlet (the only integrator) | yes |
| Thermostat Berendsen | yes (`cgo` NPT/ramp, all `qm-mm`) |
| Thermostat Nose-Hoover chain | yes (`cgo`, with a ramp, against a reference; also the restart test) |
| Thermostat velocity rescaling, Langevin | yes: reproducibility with `random_seed` and an effect on the run (no reference values, as for any stochastic feature), plus a statistical check that both cool the system from 1000 K to the target of 500 K (average within 5 %). Elsewhere: unit, perf benchmarks |
| Temperature ramp (`start_temp`, `temp_ramp_steps`, `temp_ramp_frequency`) | yes, with Berendsen and with the Nose-Hoover chain (see coupling section for the others) |
| `end_temp` as synonym of `temp` | no. Elsewhere: unit |
| Manostat Berendsen, isotropic | yes (`cgo` NPT) |
| Manostat stochastic rescaling | yes: reproducibility with `random_seed`, with a temperature ramp, and an effect on the box (no reference values), plus a statistical check of the average pressure and of the size of the random part, isotropic only. Elsewhere: unit |
| `isotropy` semi/anisotropic/full, `fixed_axis`, `compressibility` | Berendsen: yes. `isotropic`, `anisotropic`, `xy`, `xz` and `yz` with the factors of the box checked against the equations (`cgo`, `test_cgo_manostat_axes`: the scaling of every step follows the scalar pressure, with `compressibility`, `p_relaxation` and `pressure` in it), also `anisotropic` and `xy` against references, the anisotropic box with the cell list, every `fixed_axis` (one or two axes, with `isotropic`, `anisotropic` and the allowed semi-isotropic combinations: the fixed axes keep their length) and the refused combinations (a fixed axis inside the plane of a semi-isotropic coupling, all axes fixed). `full_anisotropic` in QM-MD (also from a box with 90° angles, see the triclinic row below) and its refusal in MM-MD. Not: the semi-isotropic and anisotropic stochastic manostat, and the scaling with fixed axes against the equations (it needs the pressure of the free axes, which is not written). Elsewhere: unit |
| Virial `molecular` / `atomic` | yes, both, only inside the NPT run (the pressure column of `.en` is compared) |
| `init_velocities`, `random_seed`, `density` | yes (`cgo`): `true` draws velocities only for a start file without any (exactly the target temperature) and keeps those of the file otherwise, `force` always draws, no `init_velocities` starts at 0 K with the warning; the same seed gives the same run bit for bit, another seed or none another run; `density` gives the cubic box of the total mass and is ignored with a box in the start file. Not: the distribution of the drawn velocities |
| `floating_point_type` | no. Elsewhere: unit |
| Reset kinetics (`nscale`, `fscale`, `nreset`, `freset`, `nreset_angular`, `freset_angular`) | yes (`cgo`): the temperature is the target temperature and the total or angular momentum is zero in exactly the steps that the keys select (a drifting start file makes the momentum reset visible; the temperature reset also resets the momentum). `freset_forces`: no, the `cgo` forces have no net force to remove. Elsewhere: unit |
| `remove_net_force`, `dispersion`, `qm_force_dist` | no. Elsewhere: unit |

### Interactions

| Feature | Status |
|---|---|
| Wolf long range | yes (`cgo`, `chig`) |
| Default Coulomb treatment (no `long_range`) | yes, in the QM/MM and QM tests |
| Reaction field, shifted long range | yes (`pair_potentials`): energy and force of a charge pair against the formulas, with the shifted potential (`long_range = none`), the reaction field (`rf_epsilon` 80 and 5) and the Wolf summation (`wolf_param` 0.25 and 0.4), at two cutoffs and beyond them. Not: the cell list, a system with more than a pair. Elsewhere: unit, perf benchmark |
| Non-Coulomb Buckingham via GUFF file | yes (`cgo`) |
| Non-Coulomb LJ from the parameter file | yes (`chig`, through `force-field = on`) |
| Non-Coulomb Morse (parameter file), LJ 9-12, other GUFF mixtures | Morse of the parameter file: yes (`pair_potentials`, with `LJ` and `BUCKINGHAM`: energy and force of a pair against the formulas, shifted at the global cutoff and at the cutoff of the pair). The GUFF formula: yes (`guff`): every kind of term (power laws, Fermi terms, stretched exponentials) alone and all together against the general formula, and the coefficients of the Lennard-Jones, Lennard-Jones 9-12, Buckingham and Morse potentials against their closed forms, at two cutoffs and beyond them. Not: GUFF between more than two atoms, intramolecular GUFF pairs, a negative cutoff (the default). Elsewhere: unit |
| Force field bonded terms: bonds, angles, dihedrals, impropers | yes (`chig`; bonds and angles also `qm-mm`) |
| Linker `*` entries | yes (`chig`, 191 entries; none in `qm-mm`) |
| J-coupling terms | no, and the term is not part of the force calculation yet (issue #904) |
| Intra-nonbonded file | yes (`chig`) |
| Cell list | yes in NVE (`cgo`), with a Berendsen and a stochastic rescaling manostat that move the box (`cgo`), with the water models and the hybrid code (`qm-mm`); with the force field, topology and SHAKE (`chig`, against brute force at a 10 Å cutoff) |
| Enhanced sampling (harmonic bias on distance, angle, dihedral) | yes: `mm-md` and `qm-md` with PySCF. Not: `qmmm-md`, together with a manostat, constraints or the molecular virial, and a restart |
| Brute force neighbours | yes |
| Water models | yes in MM (`water_models`): all 10 models against their formulas, three mixed intra/inter pairs. In QM/MM only `spc_fw`, `spc-mtr`, `tip3p`, `spc_e`. Not: the parameters against the publications (the tests use the same numbers as PQ), a bulk water run |

### Constraints

| Feature | Status |
|---|---|
| SHAKE / RATTLE (topology `SHAKE` section) | yes (`chig`), with tolerances `1e-3` / `1e9` that are loose on purpose |
| Rigid water through the water models (`shake-iter`, `rattle-iter`) | yes (`water_models` for all six rigid models, `qm-mm` hotspot tests) |
| M-SHAKE (`mshake_file`, `shake = mshake`) | yes (`mshake`: reference, bond lengths and bond velocities; with a Berendsen manostat the bond lengths and velocities only). With other molecules (diatomic, pyramidal, several types at once) and the force field (`mshake_molecules`, NVE). Not: molecules of more than 4 atoms, with a thermostat or manostat for mixtures. Elsewhere: regression (SHAKE vs M-SHAKE give the same trajectory), unit, example |
| Distance constraints (`DIST_CONSTRAINTS`) | yes (`distance_constraints`): flat-bottom restraints on one O-H pair, every written frame and both restraint energies against a model of the run (from outside either bound, constant and growing force constants), nothing happens between the bounds, off by default, invalid lines refused. Not: several constraints, constraints across molecules, with a thermostat or manostat, in QM-MD; in mm-opt they are refused |

### QM programs and hybrid QM/MM

| Feature | Status |
|---|---|
| DFTB+ external runner | yes, with the periodic-stress script (the only DFTB+ script shipped) and a custom `dftb_file` |
| ASE DFTB+ (`3ob`) | yes. `matsci`, custom Slater-Koster sets, `third_order`, `hubbard_derivs`: no |
| ASE xTB | partly: GFN2 only (GFN1, IPEA1: no) |
| PySCF | partly: the HF script only (`pyscf_mp2.py`: no; `pyscf_pbc_dft.py`: no, CI pins PySCF 2.9.0 and the periodic stress needs 2.11. Elsewhere: unit) |
| FeNNol | yes, one model, CPU only |
| MACE | skipped in CI |
| Turbomole | no (commercial, see below). Elsewhere: unit (command construction), example |
| `qm_loop_time_limit` | no. Elsewhere: unit |
| Hybrid zones `hotspot` / `exact` smoothing | partly: both with references for 2 steps and `core_radius = 0`; a zone change and `core_radius = 3` with `exact` only, checked by the number of molecules and atoms, not by the forces |
| `forced_core_list`, `forced_layer_list`, `forced_outer_list` | yes (`qm-mm`): one molecule each, against its distance, by the number of QM atoms. Elsewhere: unit |
| `inner_region_center` | partly: the first atom only. Elsewhere: unit |
| `qm_charges` (QM or MM charges), point-charge shells | partly: default only |
| QM/MM with a QM program other than DFTB+ | no |

### Optimiser and Hessian

| Feature | Status |
|---|---|
| Steepest descent, constant learning rate | yes (7 updates against the model; also `nstep = 1` in `oh_mm_hessian`) |
| Adam, exponential decay and constant decay (with frequency and `min-learning-rate`) | yes (against the model). Line search: no. Elsewhere: unit |
| Convergence strategies and thresholds | yes (`optimizer`): the four energy strategies with an absolute and a relative threshold that is met or never met, the max force and RMS force thresholds alone and together, only the criteria set by the input being used, and `use-rms-force-conv = false`; the run ends at the epoch of the model or does not converge. Not covered: the default thresholds, an optimisation of more than 2 atoms. Elsewhere: unit |
| `max-learning-rate` | yes, with and without, plus the error message |
| Hessian builder `central` | yes (values against the analytic Hessian, error order checked) |
| Hessian builders forward, five-point | yes (same). Analytic: refused for the MM evaluator (tested). Elsewhere: unit |
| `optimize_before_hessian = false` | yes |
| `optimize_before_hessian = true` | yes (`hessian_terms`: the Hessian belongs to the optimised geometry; no Hessian if the optimisation does not converge). Elsewhere: `oh_mm_hessian` |

### Input, output and restart

| Feature | Status |
|---|---|
| Start file, moldescriptor, GUFF, topology, parameter, intra-nonbonded files | yes (by use) |
| `output_freq` | yes (`cgo`): 1, 2, 3, 4, 7 against a run that writes every step (frames, rows and the interval averages of the energy and momentum files), and 0 (a dry run: only the log is written). A restart file is the state of the last step that was written |
| Output files compared: `.xyz .vel .force .chrg .en` | yes |
| Output files compared: `.rst .box .stress .vir .mom` | partly: in all tests whose reference directory has them. Not: `cgo` with the temperature ramp, Nose-Hoover and the anisotropic and `xy` manostats, `mshake`, the triclinic `dftbplus` runs. The stress is 0 in MM and QM/MM runs and with PySCF, so only the DFTB+, xTB and FeNNol runs check its values |
| Output files written but **not compared**: `.instant_en .info` (content), `.log`, `.timings`, `.ref` | see "What the checks cannot see" |
| `overwrite_output`, `include_output_metadata`, `async_output`, custom file names | yes (`cgo`): a second run is refused and leaves the files as they are, `overwrite_output = on` replaces them; the metadata lines in the energy file and the frames; synchronous output gives the same files; renamed output files and the `default.*` names without `file_prefix`. Not: the ring polymer and the other output file keys |
| Restart from a file that PQ wrote | yes, exactly (byte for byte): MM state, box and Nose-Hoover chain state (NVE, Berendsen NPT, Nose-Hoover chain on `cgo`). No: a restart in the middle of a temperature ramp, with the Langevin thermostat or with the cell list, and QM or QM/MM restarts |
| Triclinic boxes | yes for QM-MD with DFTB+ (NVE, and a manostat with `full_anisotropic` that changes the angles, `anisotropic` that keeps them). A cubic start box with `full_anisotropic` becomes a box that can change its angles (QM-MD). MM-MD does not support triclinic boxes yet (issue #910); the refusal, also for `full_anisotropic`, is tested. No: ring polymer QM-MD, ASE and the other QM programs, the cell list and `fixed_axis` with a triclinic box |
| Input errors and validation messages | two (`oh_mm_hessian`: invalid learning rates; a start file without atoms). Elsewhere: unit (`inputFileParser`, `inputValidation`) |
| Command line (arguments, `--version`, missing file) | no. Elsewhere: unit (`testPQCli`) |

## Feature coupling: which coverage carries over and which does not

Features share code in some places and not in others. "A works and B works" implies "A with B
works" only where the shared code is the *only* interaction. The cases below come from reading the
code.

**Temperature ramp (carries over for the thermostats, partly for the rest).** The ramp lives in
`Thermostat::applyTemperatureRamping`, which every MD engine calls once per step. It changes one
value, the thermostat's target temperature (through the virtual `setTargetTemperature`, so the
Langevin sigma follows), and a second one, the global `ThermostatSettings::actualTargetTemperature`.
The thermostats read the first; the **stochastic rescaling manostat, reset kinetics and the
Maxwell-Boltzmann velocities read the second**. So Berendsen covers the writer and one reader of
the first value. A ramp test per thermostat is not needed for the ramp itself, but Nose-Hoover
(chain state) and Langevin (noise) have internal state that the Berendsen test cannot reveal; they
need their *own* integration test, with or without a ramp. Nose-Hoover now has one (with a ramp);
Langevin and velocity rescaling only the seed test. The readers of the global value are
exercised by none.

**Neighbour search x manostat (covered).** A manostat changes the box
every step, so the cells have to be rebuilt. `test_cgo_NPT_cellList_follows_a_moving_box` runs a
box that moves by 15 % and crosses the point where the number of neighbouring cells changes, and
compares with brute force, with the Berendsen and the stochastic rescaling manostat. The number of
cells and the cutoff are chosen so that a stale list of neighbouring cells misses pairs: with the
default 7 cells the number of neighbours never changes in this run, and with a cutoff of 10 Å the
crystal has no pairs at the distances that would be missed. The anisotropic Berendsen manostat
(three different box lengths) is covered with the cell list too.

**Neighbour search x everything that builds pair lists.** The cell list is covered for `cgo`
(Buckingham/GUFF/Wolf), for the water models and hybrid code in `qm-mm`, and for `chig` (force
field, topology, intra non-bonded file, SHAKE, Wolf, at a 10 Å cutoff), but **not with linker
entries**, and the 20 Å cutoff of the `chig` reference run cannot use the cell list at all (it needs
a box of at least twice the cutoff).

**QM x MM (does not carry over).** QM-only runs cover every QM program; MM-only runs cover the
force field. A QM/MM run adds code that neither exercises: zone assignment and smoothing factors,
activation/deactivation of molecules, point charges written for the QM program, the QM force
redistribution, and removal of the net force. The forces are covered only by 8 runs of 2 steps
with DFTB+, a core radius of 0 and no molecule changing its zone. One more run has a water that moves
into the smoothing zone, and others force molecules into a zone; they check the **number** of
molecules and atoms in the zones, not the forces after a zone change. The other QM programs are never run in QM/MM.

**Water model x smoothing x neighbour search (confounded).** In QM/MM four of the ten water models
are covered, each in one fixed combination, and always with identical intra/inter model. A fault
that depends on the pair (model, smoothing) would not show. Pure MM (`water_models`) covers every
model with both neighbour searches.

**Force field x shake x long range (one combination).** `chig` is the only run with the force
field and SHAKE together, and with Wolf (compared with a reference and, at a 10 Å cutoff, with the
cell list); the bonded-only QM/MM runs use no SHAKE.

**Thermostat x manostat x virial.** One thermostat with one manostat and both virial types. The
stochastic manostat additionally reads the thermostat target (see ramp): it now runs with a ramp
(seed test), and a statistical run checks the average pressure; the anisotropic variants are run
with the Berendsen thermostat only.

**Job type x output.** The trajectory writers are shared by MD and optimisation, but the optimiser
and Hessian engines write different files (`.opt`, `.hessian`). The Hessian of a harmonic bond is
checked against the analytic one, those of an angle, a dihedral, an improper dihedral and a
non-bonded pair against finite differences of their energy formulas (`hessian_terms`);
`oh_mm_hessian` only checks shape and finiteness.

## What the checks cannot see

- **Length.** At most 10 steps. History-dependent state (Verlet half steps, Berendsen/NH chain
  history, ramp end, neighbour-list ageing, drift of constraints) is barely exercised, and
  anything that needs hundreds of steps (equilibration, conserved quantities, thermostat
  statistics) is not.
- **Unchecked outputs.** The instant-energy and info files and the log/timings files are written but
  not compared, so an error only in one of them passes. The reference directories without `.rst`,
  `.box`, `.stress`, `.vir` and `.mom` (see the output table) do not check these files.
- **Tolerance.** `isclose` defaults hide differences below its tolerances, and the last two energy
  columns are skipped on purpose.
- **Only the final state of a short run.** Intermediate frames are compared only when
  `output_freq` writes them.

## What cannot be covered here

- **Turbomole.** Commercial software; it cannot be installed in CI. Only the command/file
  handling is tested (unit).
- **MACE.** The test exists but needs `torch`, `mace` and a CUDA device; it is skipped in CI.
  `mace_ultrafast` runs the same inputs with `mace_mode = ultrafast` on the CPU; it needs `mace` and is
  skipped in CI too.
- **Ring polymer MD with several MPI ranks.** The integration tests run a non-MPI Release
  binary. This needs a `BUILD_WITH_MPI` build and `mpirun`; today only a one-step smoke test runs
  (regression, `mpi-build` job). It could become an integration test if the MPI job ran pytest.
- **Interrupts (Ctrl-C), QM time limits and process kills.** Needs signals at a controlled moment;
  the result depends on timing and would be flaky. Covered by unit tests of the runners and the
  interrupt handling.
- **Stochastic features** (Langevin, stochastic rescaling manostat, random initial velocities).
  They can be made reproducible with `random_seed`, but the reference would depend on the random
  number generator of the standard library, so it is fragile across toolchains. Better covered by
  *statistical* tests (average temperature within a tolerance over a longer run), which do not fit
  a 10-step reference test. What is covered: Langevin and velocity rescaling are run with a fixed
  `random_seed` and must reproduce themselves exactly (and differ for another seed), and a 200-step
  statistical run checks their average temperature against the target. The stochastic rescaling
  manostat has the same two tests, with the average pressure and the size of the random part.
- **Long-run physics** (RDF, diffusion, energy conservation over thousands of steps) and
  performance. These belong in a nightly job and in the perf gate, not here.
- **Other platforms and build types** (Windows, macOS, Debug, static/LTO builds, Singularity
  containers, Python bindings): separate CI jobs build them but no pytest run uses them.

## Suggested next tests

In rough order of value for the cost; each is a **new variant** of an existing cheap test (the
`cgo` pattern below), so existing references stay untouched.

1. A triclinic box with the ring polymer or the ASE runner.
2. QM/MM with a zone change: the forces after the change, `hotspot` smoothing, and a molecule that
   leaves the QM region.
3. The remaining **water models** in QM/MM, and different intra/inter pairs there.
4. The Hessian of several terms at once, of the Coulomb long-range variants (reaction field, Wolf)
   and of periodic images.
5. The default convergence thresholds, an optimisation of more than 2 atoms, and the written converged geometry (issue #1323: it is not written yet).

## Adding a test

Follow the pattern of `cgo`: add an input `run-01_<feature>.in` and a directory
`ref_data_<feature>/` to the zip (`python3 -c "import zipfile; ..."` in append mode is enough),
write a `test_<name>_<feature>` that runs the input, asserts an empty `stderr`, and calls
`check_pq_output("<prefix>", "<folder>", "ref_data_<feature>")`. Generate the reference with a
Release build with `-DBUILD_WITH_NATIVE=Off` (as CI does), run it twice to check that the files
are identical apart from the timing columns, and store only the files the comparison reads
(`.xyz .vel .force .chrg .en .info .rst .box .stress .vir .mom`). Prove that the test can fail: change the feature in the
extracted input and see the test go red. Keep the system small; the CI budget for these tests is
the time of the slowest Release job.
