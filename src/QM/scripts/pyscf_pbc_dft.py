"""Periodic PySCF DFT for PQ with pyscf_periodic = true.

Reads coords.xyz (cell in the comment line) and writes qm_forces,
qm_charges and stress_tensor. The stress needs PySCF 2.11 or newer.
"""

import sys
import warnings

import numpy as np
from pyscf.pbc import dft, gto

xc = 'pbe'
basis = 'gth-dzvp'
pseudo = 'gth-pbe'
charge = 0
spin = 0  # number of unpaired electrons; > 0 runs KUKS
kmesh = [1, 1, 1]  # k-point mesh; [1, 1, 1] is the Gamma point only
ke_cutoff = None  # Hartree; None lets PySCF choose from its precision

####### DO NOT CHANGE ANYTHING BELOW THIS LINE ########

warnings.filterwarnings("ignore", category=UserWarning)


def read_coords(file_name):
    with open(file_name) as coords_file:
        lines = coords_file.read().splitlines()

    n_atoms = int(lines[0])
    comment = lines[1]
    if 'Lattice="' not in comment:
        sys.exit(f"{file_name} has no cell: set pyscf_periodic = true in PQ")

    lattice = comment.split('Lattice="')[1].split('"')[0].split()
    lattice = np.array(lattice, dtype=float).reshape(3, 3)
    atoms = [line.split()[:4] for line in lines[2:2 + n_atoms]]

    return lattice, [(name, tuple(map(float, xyz))) for name, *xyz in atoms]


def mulliken_charges(mf):
    """Mulliken charges, k-point averaged; PySCF has none for periodic SCF."""
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 4:
        dm = dm[0] + dm[1]
    overlap = np.asarray(mf.get_ovlp())
    population = np.einsum('kij,kji->i', dm, overlap).real / len(mf.kpts)

    cell = mf.cell
    charges = cell.atom_charges().astype(float)
    for atom, (*_, ao_start, ao_stop) in enumerate(cell.aoslice_by_atom()):
        charges[atom] -= population[ao_start:ao_stop].sum()

    return charges


lattice, atoms = read_coords("coords.xyz")

cell = gto.Cell()
cell.unit = 'Angstrom'
cell.a = lattice
cell.atom = atoms
cell.basis = basis
cell.pseudo = pseudo
cell.charge = charge
cell.spin = spin
if ke_cutoff is not None:
    cell.ke_cutoff = ke_cutoff
cell.build()

kpts = cell.make_kpts(kmesh)
scf_class = dft.KUKS if spin > 0 else dft.KRKS
mf = scf_class(cell, kpts=kpts, xc=xc)
e_tot = mf.kernel()
if not mf.converged:
    sys.exit("PySCF SCF did not converge")

charges = mulliken_charges(mf)

mf_grad = mf.Gradients()
if not hasattr(mf_grad, 'get_stress'):
    sys.exit("The stress tensor needs PySCF 2.11 or newer")

grad = mf_grad.kernel()

# PySCF gives dE/de / V; PQ expects -dE/de / V like DFTB+, in Hartree/Bohr^3
sigma = mf_grad.get_stress()
stress = -0.5 * (sigma + sigma.T)

with open('qm_forces', 'w') as f:
    print(e_tot, file=f)
    for gradient in grad:
        print(gradient[0], gradient[1], gradient[2], file=f)

with open('qm_charges', 'w') as f:
    for atom_charge in charges:
        print(f"{atom_charge:13.10f}", file=f)

with open('stress_tensor', 'w') as f:
    for row in stress:
        print(f"{row[0]:27.18e}  {row[1]:27.18e}  {row[2]:27.18e}", file=f)
