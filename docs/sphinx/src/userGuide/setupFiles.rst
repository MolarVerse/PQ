.. _setupFiles: 

###########
Setup Files
###########

The following setup files can be given as additional input to **PQ**. The names of the used files need to be provided with the according 
:ref:`setupfilekeys` in the ``.in`` file if the name does not match the default name.

.. _moldescriptorFile:

**************
Moldescriptor
**************

**Default Name:** ``moldescriptor.dat``

The moldescriptor file is used to assign every atom in the system to a molecular unit, also called moltype. These molecular units can be as small 
as just a single atom or as big as a whole molecule. They are numbered consecutively starting from 1 and are given in the third column of 
the ``.rst`` file as described in the :ref:`restartFile` section.  The moldescriptor file is structured into groups for every moltype,
which have the following form:

    | **line 1:** name n_atoms charge
    | **line 2 to (n_atoms + 1):** atom_type_name atom_type_index point_charge global_vdW_index

The parameters name, n_atoms, and charge in the first line denote the name of the moltype, the number of atoms in the moltype, and the total
charge of the moltype in units of the elementary charge *e*. The following lines contain the name of the atom type, the index of the MM 
atom type, the MM point charge in units of *e* and the global van der Waals index for each atom in the moltype. The atom type name is 
irrelevant for internal calculations, but will be printed to various :ref:`outputFiles`. The index of the atom type is relevant for 
defining intra- and intermolecular non-bonded interactions in the :ref:`guffdatFile`. The point charge as well as the global van der Waals 
type are only relevant for MM atoms that are not treated *via* the :ref:`guffdatFile`. The global van der Waals index is used to assign 
identical elements exposed to a similar chemical environment from different moltypes to the same atom type.

.. Attention::

    Providing a moldescriptor file is optional for pure QM calculations, but becomes mandatory if there are MM atoms present in the 
    system and/or pressure coupling is enabled *via* the :ref:`pressureCouplingKeys` in the ``.in`` file. If no moldescriptor file is
    provided, the element symbol (as given by the :ref:`restartFile`) will be printed to the output files instead of the 
    atom type name. In case of a pure QM calculation the charge of the moltype, the atom_type_index as well as the point_charge can be 
    set to 0 and the global_vdW_type can be omitted. For MM calculations that utilize just the :ref:`guffdatFile`, the 
    point_charge can be set to 0 and the global_vdW_type can be omitted.
    QM atoms with moltype 0 in the :ref:`restartFile` have no moldescriptor entry and always count as neutral in the
    total QM charge. Give charged QM atoms their own moltype in the moldescriptor file.

.. Attention::

    If an :ref:`intra- <intraWaterModelKey>` or :ref:`intermolecular <interWaterModelKey>` water model has been selected *via* the 
    :ref:`Input File <inputFile>`, the water moltype must be specified using a single line in the moldescriptor file of the following form:

    | Water_Type moltype_number

    where the *moltype_number* integer denotes the moltype number corresponding to the water molecules. Additionally, the specified water moltype 
    must contain exactly three atoms, namely "O", "H" and "H", in this specific order. Furthermore, if an :ref:`intermolecular water model<interWaterModelKey>` has 
    been selected, the *charge* of each atom must coincide with the partial charge defined by the associate intermolecular water potential.

.. Note::

    For QM/MM calculations, each moltype may contain an optional line between its first line and its last atom line:

    | qm_reference_energy energy

    where *energy* is the QM energy of the isolated, geometry-optimized moltype in kcal/mol, computed with the same QM method. After every
    QM calculation, this energy is summed once for each moltype molecule in the QM region and subtracted from the total energy and the
    reported QM energy; the subtracted sum is printed as E(QM-REF) in the ``.info`` and ``.en`` files. Without it, the total energy
    jumps by the QM energy of a molecule whenever the molecule enters or leaves the QM region. With exact smoothing, the sum is formed for every configuration and weighted with its global smoothing factor.
    Once one moltype has this line, every moltype needs it, and QM-only molecules with moltype 0 are not allowed.

.. _guffdatFile:

**********
GUFF File
**********

**Default Name:** ``guff.dat``

The grand unified force field (GUFF) file can be used to define the non-bonding force field parameters for the MM atoms in the system. 
The GUFF file defines the Coulomb potential *V*:sub:`Coulomb` *via* equation :eq:`guffCoulombEquation` and the non-Coulombic potential *V*:sub:`non-Coulomb` 
*via* the generalized equation :eq:`guffNonCoulombEquation` for every atom type index in every moltype of the system in the following format:

    | moltype_1; atom_type_index_1; moltype_2; atom_type_index_2; *r*:sub:`cut`; *c*:sub:`0`; *c*:sub:`1`; *c*:sub:`2`; *c*:sub:`3`; *c*:sub:`4`; *c*:sub:`5`; *c*:sub:`6`; *c*:sub:`7`; *c*:sub:`8`; *c*:sub:`9`; *c*:sub:`10`; *c*:sub:`11`; *c*:sub:`12`; *c*:sub:`13`; *c*:sub:`14`; *c*:sub:`15`; *c*:sub:`16`; *c*:sub:`17`; *c*:sub:`18`; *c*:sub:`19`; *c*:sub:`20`; *c*:sub:`21`; *c*:sub:`22`

    .. math:: V_{\text{Coulomb}} = \frac{c_0}{r}
        :label: guffCoulombEquation

    .. math:: V_{\text{non-Coulomb}} = \frac{c_1}{r^{c_2}} + \frac{c_3}{r^{c_4}} + \frac{c_5}{r^{c_6}} + \frac{c_7}{r^{c_8}} + \frac{c_9}{1 + e^{c_{10} (r - c_{11})}} + \frac{c_{12}}{1 + e^{c_{13} (r - c_{14})}} + c_{15} e^{c_{16} (r - c_{17})^{c_{18}}} + c_{19} e^{c_{20} (r - c_{21})^{c_{22}}}
        :label: guffNonCoulombEquation
        
The moltype and atom_type_index are defined as in the :ref:`moldescriptorFile` file.
Utilizing equation :eq:`guffNonCoulombEquation`, Lennard-Jones, Buckingham and Morse potentials, as well as arbitrary combinations of them can be used 
for the description of the non-Coulombic interactions. The parameter *r*:sub:`cut` gives the cutoff radius for the non-bonded interactions. Distances 
are given in Å and energies in kcal/mol. The units of the parameters are chosen accordingly.

.. Attention::

    All entries in the GUFF file need to be separated *via* a semicolon ``;``. Furthermore, defining all possible interactions is mandatory. If a certain 
    potential is not needed, the corresponding coefficients are set to 0.

    Using the GUFF file requires the :ref:`moldescriptorFile` setup file to be provided as well.


.. Note::

    GUFF entries corresponding to interactions between water moltypes (as defined in the :ref:`moldescriptorFile` setup file) may be omitted. If such entries
    are provided nonetheless, they will be ignored. The cutoff radius for van der Waals interactions between water molecules can be adjusted *via* the
    :ref:`rnoncoulomb <noncoulombRadiusKey>` key in the :ref:`Input File <inputFile>`.

.. _dftbFile:

***************
DFTB Setup File
***************

**Default Name:** ``dftb_in.template``

The DFTB setup file is used by PQ to generate the dftb_in.hsd file, which is used as input for calculations by the `DFTB+ <https://dftbplus.org/index.html>`__ software.
As such, it has the same structure and keywords as the human-readable structured data (HSD) file for a single point calculation.
The documentation of which can be found `here <https://www.dftbplus.org/documentation.html>`__.
There is an additional keyword, named ``__GUESS__``, that can be used within the Hamiltonian of the DFTB setup file.
If the ``__GUESS__`` flag is included, the charges will be read for an initial guess in every step of the MD simulation except the first.

For QM/MM runs with point charges, add an ``ElectricField`` block to the Hamiltonian. PQ writes the file ``pointcharges`` in every QM step
and replaces ``__N_PC__`` by the number of point charges:

.. code-block:: text

    ElectricField = {
      PointCharges = {
        CoordsAndCharges [Angstrom] = DirectRead {
          Records = __N_PC__
          File = "pointcharges"
        }
      }
    }

PQ runs ``dftb+`` once per QM step. It takes the QM forces of that run and removes the Coulomb force between the QM charges and the point charges,
because PQ adds this interaction itself. PQ needs the forces in the DFTB+ output: if the ``Analysis`` block has no ``PrintForces`` entry, PQ adds ``PrintForces = Yes``.
The example ``examples/potassium_water_qmmm`` has a complete setup file.

.. Attention::

    Providing a DFTB setup file is mandatory if the :ref:`qm_prog <qmprogamKey>` keyword is set to ``dftbplus``.


.. _topologyFile:

*************
Topology File
*************

The topology file defines bonded force-field terms and distance constraints by
global atom index. It is a section-based file. A section starts with a section
keyword and ends with ``END``. Lines starting with ``#`` are ignored.

The accepted section keywords are ``SHAKE``, ``BONDS``, ``ANGLES``,
``DIHEDRALS``, ``IMPROPERS``, ``DIST_CONSTRAINTS`` and ``J_COUPLINGS``. Section
keywords are case-insensitive, and dashes in the keyword are treated like
underscores.

The topology line formats are:

    | ``SHAKE``: atom_1 atom_2 distance [unused_fourth_field]
    | ``BONDS``: atom_1 atom_2 bond_type [``*``]
    | ``ANGLES``: atom_1 atom_2 atom_3 angle_type [``*``]
    | ``DIHEDRALS``: atom_1 atom_2 atom_3 atom_4 dihedral_type [``*``]
    | ``IMPROPERS``: atom_1 atom_2 atom_3 atom_4 improper_type
    | ``DIST_CONSTRAINTS``: atom_1 atom_2 lower_distance upper_distance force_constant dforce_constant_dt
    | ``J_COUPLINGS``: atom_1 atom_2 atom_3 atom_4 j_coupling_type

Fields named ``atom_*`` are unitless global atom indices. Fields named
``*_type`` are unitless indices into the corresponding parameter-file section.
Distances in ``SHAKE`` and ``DIST_CONSTRAINTS`` are given in Å. The
``DIST_CONSTRAINTS`` force constant is given in
:math:`\frac{\text{kcal}}{\text{mol Å}^2}` and ``dforce_constant_dt`` in
:math:`\frac{\text{kcal}}{\text{mol Å}^2\text{ fs}}`.

The optional fourth field in ``SHAKE`` entries is accepted for legacy input
files but is not used by the reader.

Rules of the file
=================

    - **Atom indices start at 1** and count all atoms of the start file in the
      order of the molecules (the global atom index). An index of 0 or larger
      than the number of atoms is an error. The atoms of one line can belong to
      different molecules.
    - **The atoms of one line must differ**, otherwise the reader stops with an
      error. ``DIST_CONSTRAINTS`` additionally requires lower_distance not
      greater than upper_distance.
    - **Only the first word of a header line is read.** Further words are
      ignored, so headers with counts such as ``BONDS 220 330 50`` (written by
      some tools) are accepted, but the numbers are not checked against the
      number of lines.
    - **Every section ends with** ``END`` (case-insensitive). A missing ``END``
      is an error that names the line. Blank lines and ``#`` comments (also at
      the end of a line) are allowed everywhere.
    - **A section may appear more than once**; the entries are added in file
      order. The sections need not be in any particular order.
    - **The number of fields per line is fixed** (see the formats above). A
      different number is an error that names the line and the expected number.
    - **Types are resolved later.** A ``bond_type``, ``angle_type``,
      ``dihedral_type`` or ``improper_type`` that has no entry in the
      :ref:`parameterFile` is reported when the force field is set up, not while
      the topology is read.

The linker marker ``*``
=======================

The optional ``*`` at the end of a ``BONDS``, ``ANGLES`` or ``DIHEDRALS`` line
marks a linker term. For such a term the Coulomb and non-Coulomb energy and
forces of the pair of terminal atoms are corrected while the term is
evaluated, and only if the distance of that pair is within the Coulomb cutoff.
Use it for terms that connect two molecules (the amyloid example marks its
MM-MM linker bonds this way). Any other extra word at the end of the line is an
error.

.. code-block:: text

    # rigid water: the two O-H distances of a molecule (Å)
    SHAKE
    1 2 0.9572
    1 3 0.9572
    END

    BONDS
    1 2 1
    13 15 1 *      # linker bond between two molecules
    END

    ANGLES
    2 1 3 1
    END

    DIHEDRALS
    1 2 3 4 1
    END

    IMPROPERS
    1 2 3 4 1
    END

    DIST_CONSTRAINTS
    1 2 0.9 1.1 10.0 0.0
    END

.. Note::

    ``topology_file`` is mandatory when :ref:`force-field <forcefieldKey>`
    is set to ``on`` or ``bonded``, or when :ref:`shake <shakeKey>` is set to
    ``on`` or ``shake``.

.. _parameterFile:

**************
Parameter File
**************

The parameter file defines the parameters used by the force-field sections in
the :ref:`topologyFile`. Like the topology file, it is a section-based file and
every section is terminated with ``END``. Lines starting with ``#`` are ignored.

The accepted section keywords are ``TYPES``, ``BONDS``, ``ANGLES``,
``DIHEDRALS``, ``IMPROPERS``, ``J_COUPLINGS`` and ``NONCOULOMBICS``. Section
keywords are case-insensitive, and dashes in the keyword are treated like
underscores.

The parameter line formats are:

    | ``TYPES``: dummy dummy dummy dummy dummy dummy scale_14_coulomb scale_14_vdw
    | ``BONDS``: bond_type equilibrium_distance force_constant
    | ``ANGLES``: angle_type equilibrium_angle force_constant
    | ``DIHEDRALS``: dihedral_type force_constant periodicity phase
    | ``IMPROPERS``: improper_type force_constant periodicity phase
    | ``J_COUPLINGS``: j_coupling_type j_0 force_constant a b c phase [symmetry]

The ``NONCOULOMBICS`` header may be followed by ``LJ``, ``BUCKINGHAM`` or
``MORSE``. If no type is given, ``LJ`` is used.

    | ``NONCOULOMBICS LJ``: atom_type_1 atom_type_2 c6 c12 [cutoff]
    | ``NONCOULOMBICS BUCKINGHAM``: atom_type_1 atom_type_2 a d_rho c6 [cutoff]
    | ``NONCOULOMBICS MORSE``: atom_type_1 atom_type_2 dissociation_energy well_width equilibrium_distance [cutoff]

If the optional non-Coulombic cutoff is omitted or set to a negative value, the
global Coulomb cutoff is used.

.. _parameterFileUnits:

Units
=====

All values are plain numbers; the unit is fixed per column. Distances are in
Å, energies in kcal/mol, angles and phases in degrees. Force constants are per
squared length or squared angle, the angular one per radian (not per degree).

.. list-table::
    :header-rows: 1
    :widths: 22 30 48

    * - Section
      - Column
      - Unit and energy expression
    * - ``TYPES``
      - scale_14_coulomb, scale_14_vdw
      - unitless factors between 0 and 1 (the first six columns are not used)
    * - ``BONDS``
      - equilibrium_distance
      - Å
    * -
      - force_constant
      - kcal/mol/Å², :math:`E = \frac{1}{2} k (r - r_0)^2`
    * - ``ANGLES``
      - equilibrium_angle
      - degrees
    * -
      - force_constant
      - kcal/mol/rad², :math:`E = \frac{1}{2} k (\alpha - \alpha_0)^2`
    * - ``DIHEDRALS``, ``IMPROPERS``
      - force_constant
      - kcal/mol, :math:`E = k \, (1 + \cos(n \varphi + \delta))`
    * -
      - periodicity :math:`n`
      - unitless, not negative
    * -
      - phase :math:`\delta`
      - degrees
    * - ``J_COUPLINGS``
      - j_0, force_constant, a, b, c
      - read as plain numbers; the j-coupling term is not part of the force
        calculation yet
    * -
      - phase
      - degrees
    * - ``NONCOULOMBICS LJ``
      - c6, c12
      - kcal/mol Å\ :sup:`6` and kcal/mol Å\ :sup:`12`, :math:`E = c_{12}/r^{12} + c_6/r^6` (the sign of the attractive part is part of c6)
    * - ``NONCOULOMBICS BUCKINGHAM``
      - a, d_rho, c6
      - kcal/mol, 1/Å and kcal/mol Å\ :sup:`6`, :math:`E = a \, e^{d_\rho r} + c_6/r^6`
    * - ``NONCOULOMBICS MORSE``
      - dissociation_energy, well_width, equilibrium_distance
      - kcal/mol, 1/Å and Å, :math:`E = D \, (1 - e^{-w (r - r_0)})^2`
    * - ``NONCOULOMBICS``
      - cutoff
      - Å (negative or omitted: the global Coulomb cutoff)

.. code-block:: text

    BONDS
    1 1.2 1.3
    END

    NONCOULOMBICS LJ
    1 2 0.1 1.2 12.0
    END

.. Note::

    ``parameter_file`` is mandatory when :ref:`force-field <forcefieldKey>`
    is set to ``on`` or ``bonded``.

.. _mshakeFile:

************
M-SHAKE File
************

The M-SHAKE file defines one reference geometry per molecule type for the
``mshake`` constraint mode. It uses repeated extended-XYZ-like blocks:

.. code-block:: text

    3
    moltype = 1;
    H 0.0 0.0 0.0
    O 1.0 1.0 1.0
    H 2.0 2.0 2.0

The first line of each block is the number of atoms in the reference geometry.
The second line must contain ``moltype = <id>;`` and is parsed with the same
command syntax as the input file. The ``moltype`` value is the molecule type
defined in the :ref:`moldescriptorFile`. It is followed by one atom line per
reference atom: atom name and Cartesian coordinates. The atom names must match
the atom names of the referenced molecule type.

.. _cvFile:

************************
Collective Variable File
************************

The collective variable file defines the collective variables (CVs) and the
biases of a run with :ref:`enhanced-sampling <enhancedSamplingKey>`. It is a
section-based file; every section is terminated with ``END`` and can appear
once, in any order. Everything after a ``#`` is ignored.

.. code-block:: text

    CVS
        d_OO    distance  atoms=1,4
        a_OHO   angle     atoms=2,1,4
        t_HOOH  dihedral  atoms=3,1,4,5
        rg_all  gyrationradius  atoms=1-120  mass_weighted=true
        d_OH_1  distance  atoms=1,2
        d_OH_2  distance  atoms=1,3
        d_asym  DifferenceCV  cvs=d_OH_1,d_OH_2
    END

    BIAS
        harmonic  cv=d_OO   target=3.5    k=20.0
        harmonic  cv=a_OHO  target=180.0  k=5.0
    END

Section names, types and the names of the options (``atoms``, ``mass_weighted``,
``cvs``, ``cv``, ``target``, ``k``) are case-insensitive, labels are not. There must be no
blanks around ``=`` and ``,``. Unknown options are an error.

CVS
===

Every line defines one CV:

    label type atoms=i,j,... [mass_weighted=true|false]

    label DifferenceCV cvs=label_1,label_2

The label is a free name without blanks and has to be unique. It is the name of
a column of the :ref:`enhancedSamplingFile`, so ``step``, ``time`` and labels
starting with ``bias_`` are not allowed. The atoms are
numbered from 1 in the order of the start file, over all molecules; ranges
such as ``1-4`` and lists of ranges such as ``1,5,9-12`` are possible (a range
must not run backwards, ``10-5`` is an error). No atom can appear twice in a CV.

.. list-table::
    :header-rows: 1
    :widths: 16 12 72

    * - Type
      - Atoms
      - Value
    * - ``distance``
      - 2
      - distance of the two atoms
    * - ``angle``
      - 3
      - angle between 0° and 180°. The **first** atom is the vertex:
        ``atoms=2,1,4`` is the angle 1-2-4 at atom 2.
    * - ``dihedral``
      - 4
      - dihedral angle i-j-k-l about the axis j-k, between -180° and 180°,
        with the sign of the IUPAC convention
    * - ``gyrationradius``
      - at least 2
      - radius of gyration in Å of the group of atoms, see below
    * - ``DifferenceCV``
      - none, ``cvs=`` instead
      - difference of two other CVs, see below

All distances are taken to the nearest periodic image. The atoms of a CV have
to be closer to its first atom than half of the box length.

Radius of gyration
------------------

The CV ``gyrationradius`` measures how compact a group of atoms is, for
example a protein or a polymer chain:

.. math::

    R_g = \sqrt{\sum_i w_i \, |\mathbf{r}_i - \mathbf{R}|^2}, \qquad
    \mathbf{R} = \sum_i w_i \mathbf{r}_i

With ``mass_weighted=true`` the weights are :math:`w_i = m_i / \sum_j m_j` and
:math:`\mathbf{R}` is the center of mass of the group; with
``mass_weighted=false`` all atoms have the same weight :math:`w_i = 1/N` and
:math:`\mathbf{R}` is the geometrical center. The default is
``mass_weighted=false``. The key ``mass_weighted`` accepts ``true`` or ``false``
and is only allowed for ``gyrationradius``; any other value, or the key in a
CV of another type, is an error.

The atoms can be given as lists and ranges, for example
``atoms=1-120`` or ``atoms=1,5,9-12``, but at least two different atoms are
needed. Groups that cross the periodic boundary are handled: the positions are
taken relative to the first atom of the list with the nearest periodic image,
so the group must be smaller than half of the box length. The value does not
depend on the order of the atoms. The CV is a distance, so a bias on it has the
same ``target`` (in Å, not negative) and ``k`` (in kcal/mol/Å²) as a bias on a
``distance``. The force on atom :math:`i` is
:math:`-\partial E/\partial R_g \; w_i (\mathbf{r}_i - \mathbf{R}) / R_g`;
it vanishes if all atoms are at the same position, where :math:`R_g = 0`.

Difference of two CVs
---------------------

The CV ``DifferenceCV`` is the value of a first CV minus the value of a second
CV, for example the difference of two bond lengths as a coordinate of a proton
transfer:

.. code-block:: text

    d_OH_1  distance  atoms=1,2
    d_OH_2  distance  atoms=1,3
    d_asym  DifferenceCV  cvs=d_OH_1,d_OH_2

Here ``d_asym`` is ``d_OH_1`` minus ``d_OH_2``; the order of the two labels
matters, ``cvs=d_OH_2,d_OH_1`` changes the sign. The rules are:

* ``cvs`` takes exactly two labels of CVs of the section ``CVS``, separated by
  a comma. The key is mandatory for a ``DifferenceCV`` and not allowed for any
  other type. ``atoms`` and ``mass_weighted`` are not allowed for a
  ``DifferenceCV``, as the atoms are those of the two CVs.
* Both CVs have to be of the same kind: two distances (a distance and a radius
  of gyration is possible), or two angles or dihedrals. A distance and an angle
  can not be combined, and neither can an angle with a dihedral, as the
  dihedral is periodic.
* The two CVs can also be differences, so differences of differences are
  possible. A CV must not depend on itself, neither directly nor through other
  CVs; PQ stops with an error that names the cycle, for example
  ``delta -> delta``.
* The CVs can be defined in any order, a ``DifferenceCV`` can be written before
  the CVs it is made of.
* The two labels have to differ, a CV can not be subtracted from itself, and
  both have to exist in the section ``CVS``; a repeated or an unknown label is
  an error with the line number.

The value is written to the :ref:`enhancedSamplingFile` in Å for distances and
in degrees for angles and dihedrals, like any other CV. The difference of two
dihedrals is taken over the shorter way, so it is between -180° and 180°. As a
difference can be negative, a bias on a ``DifferenceCV`` of distances accepts a
negative ``target``, see the table of the section ``BIAS``. The force of a bias
on a ``DifferenceCV`` acts on the atoms of both CVs, with the opposite sign
for the second one, and also contributes to the virial. If an atom is part of
both CVs, its contributions add up.

BIAS
====

Every line defines one bias on a CV of the section ``CVS``:

    harmonic cv=label target=value k=value

.. list-table::
    :header-rows: 1
    :widths: 16 30 54

    * - Option
      - For a distance
      - For an angle or a dihedral
    * - ``target``
      - in Å, not negative; any value for a ``DifferenceCV``
      - in degrees; 0 to 180 for an angle, -180 to 360 for a dihedral; -180 to
        180 for a ``DifferenceCV`` of angles, -180 to 360 for one of dihedrals
    * - ``k``
      - in kcal/mol/Å², not negative
      - in kcal/mol/rad² (per radian, not per degree), not negative

The energy is :math:`E = \frac{1}{2} k (\xi - \xi_0)^2`, with the factor 1/2.
The difference of two dihedrals is taken over the shorter way, so a dihedral
of 175° is 10° away from a target of -175°. A CV can have more than one bias.

.. Note::

    All CVs are written to the :ref:`enhancedSamplingFile`, with or without a
    bias. The section ``BIAS`` can be left out: the run is then not biased, and
    the file is a simple way to follow distances, angles, dihedrals, radii of
    gyration and differences of CVs during a simulation.

.. Note::

    The force of an angle bias is not defined if the three atoms are on a
    line (nor that of a dihedral bias if three neighbouring atoms are), and is
    left out in such a step.

.. Note::

    ``cv_file`` is mandatory when
    :ref:`enhanced-sampling <enhancedSamplingKey>` is ``on``.
