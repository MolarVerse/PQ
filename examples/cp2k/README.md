# CP2K DFT with PQ

Requires Python >= 3.9 and CP2K (tested with 2026.2). Load CP2K before starting
PQ, for example `module load cp2k`. The driver looks for `cp2k.psmp`,
`cp2k.ssmp` and `cp2k` on the `PATH`; `CP2K_EXE` overrides this with a full
path. For an MPI build, set `CP2K_EXE` to a small wrapper script that calls
`mpirun cp2k.psmp "$@"`, and do not launch PQ itself with `mpirun`.

`run.in` and `water.rst` are a complete two-step example (periodic PBE water
in a 20 Å box): `PQ run.in`.

`cp2k.template` is a normal CP2K input with four placeholders that the driver
`cp2k_dft.py` fills in at every step:

| Placeholder | Replaced by |
| --- | --- |
| `__CHARGE__` | total charge of the QM region |
| `__CELL__` | the `&CELL` block, from the simulation box |
| `__COORD__` | the `&COORD` block, from the current positions |
| `__POISSON__` | the `&POISSON` block that matches the cell (required for an isolated system, unless the template has its own non-periodic `&POISSON`) |

The template must use `RUN_TYPE ENERGY_FORCE`, print the forces and the
Mulliken charges, and, in periodic runs, request the analytical stress tensor
(`STRESS_TENSOR ANALYTICAL` and `&PRINT/&STRESS_TENSOR`). The driver reports a
missing section by name. `SCF_GUESS RESTART` reuses the wave function of the
previous step, which saves most of the SCF cycles in an MD run.

The CP2K output of the latest step is kept in `cp2k_pq.out`, the input in
`cp2k_pq.inp`. Basis sets, potentials, cutoffs and the functional are chosen in
the template; the shipped values are a quick PBE / DZVP-MOLOPT-SR-GTH setup and
are not converged for production work.

Limitations: QM/MM (point-charge embedding) is not supported yet, and only
Mulliken charges are returned.
