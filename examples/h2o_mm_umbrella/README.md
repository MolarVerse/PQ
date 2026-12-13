# Umbrella sampling: one window of a water dimer

## Description

Two flexible SPC/Fw water molecules in an otherwise empty box (NVT, 298.15 K,
50 ps). Three collective variables describe the hydrogen bond between them:

| Label    | Type     | Atoms     | Bias                                             |
|----------|----------|-----------|--------------------------------------------------|
| `d_OO`   | distance | O1, O4    | target 3.5 Å, k = 20 kcal/mol/Å²                 |
| `a_OHO`  | angle    | H2, O1, O4 (vertex H2) | target 180°, k = 5 kcal/mol/rad²    |
| `t_HOOH` | dihedral | H3, O1, O4, H5 | none, only written to the output |

## Input files

- [`start.rst`](start.rst): Start structure.
- [`moldescriptor.dat`](moldescriptor.dat): Molecule descriptor with the SPC/Fw charges.
- [`guff.dat`](guff.dat): Without entries, as the water model has all interactions.
- [`bias.dat`](bias.dat): Collective variables and biases.
- [`run-01.in`](run-01.in): PQ input file.

## Running

```bash
PQ run-01.in
```

The run takes a few seconds. The collective variables and the bias energies are
in `h2o-umbrella-01.enhanced-sampling`, the mean bias energy is the column
`TOTAL-BIAS` of `h2o-umbrella-01.en`.

## Expected results

Averages after the first 5 ps (the random numbers differ between runs):

| Quantity                     | Value           |
|------------------------------|-----------------|
| mean of `d_OO`               | 3.35 ± 0.02 Å   |
| standard deviation of `d_OO` | 0.15 to 0.25 Å  |

The mean is below the target because the waters attract each other: the mean
force of the dimer at this distance is about k (target - mean) = 3 kcal/mol/Å.

## A free energy profile

Copy the folder once per window, change `target` of `d_OO` in `bias.dat` (for
example 2.6 to 6.0 Å in steps of 0.2 Å), run all windows and combine the
`d_OO` columns with WHAM or MBAR. For these programs the bias energy is
`k/2 (d - target)²` with the `k` of `bias.dat`; some of them expect `k/2`.
