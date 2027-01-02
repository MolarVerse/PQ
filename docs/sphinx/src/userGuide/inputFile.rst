.. _inputFile:

##############
The Input File
##############

.. .. toctree::
   :maxdepth: 4
   :caption: Contents:

*******
General
*******

The concept of the input file is based on the definition of so-called "commands". A command in the input file can have one of the two following forms and is always case-insensitive:

    1. key = value;
    2. key = [value1, value2, ...];

.. Note::
    The semicolon at the end of both command definitions is necessary, while the number of whitespaces can be arbitrary at any position of the command as long as key and value are not split in parts.
    Input keys and string options are case-insensitive. Dashes and underscores are treated equivalently where both spellings are supported.

Command definition 1. represents a single value command, whereas definition 2. can be considered as a list of input values which will always be represented with ``[]``.

Command Usage
=============

Due to the use of ``;`` one line of the input file can contain multiple commands and blank lines will be ignored.

Comments
========

Every character following a ``#`` will be ignored. The ``#`` as a comment flag can be used also in all setup files - with some exceptions when contiguous input blocks are necessary.

Types of Input Values
=====================

In the following sections the types of the input values will be denoted *via* ``{}``, where ``{[]}`` represents a list of types:

+-------------+-------------------------------+
|    Type     |          Description          |
+=============+===============================+
|   {int}     |            integer            |
+-------------+-------------------------------+
|  {uint+}    |       positive integers       |
+-------------+-------------------------------+
|   {uint}    | positive integers including 0 |
+-------------+-------------------------------+
|  {double}   |    floating point numbers     |
+-------------+-------------------------------+
|  {string}   |              \-               |
+-------------+-------------------------------+
|   {file}    |              \-               |
+-------------+-------------------------------+
|   {path}    |              \-               |
+-------------+-------------------------------+
| {pathFile}  |     equal to {path/file}      |
+-------------+-------------------------------+
|   {bool}    |          true/false           |
+-------------+-------------------------------+
| {selection} |          selection            |
+-------------+-------------------------------+

.. _selectionType:

.. Note::
    The ``{selection}`` type is used to select a specific atom or group of atoms. If the PQ software package was built with the ``python3.12`` dependencies, the user can apply the selection grammar defined in the `PQAnalysis package <https://molarverse.github.io/PQAnalysis/code/PQAnalysis.topology.selection.html>`__. However, if PQ was compiled without these dependencies it is possible to index *via* the atomic indices starting from 0. If more than one atom index should be selected, the user can give a list of indices like ``{0, 1, 2}``. If a range of atom indices should be selected the user can use the following syntax ``{0-5, 10-15}`` or ``{0..5, 10-15}`` or ``{0..5, 10..15}``, where all would be equivalent to ``{0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15}``.

Input Keys
==========

.. Note::
    Some of the following keys are necessary in the input file and are therefore marked with a ``*``. If there exists a default value for the possible options related to a key, they will be marked with ``->`` after the command. Units of the values are given after the ``{}``.

************
General Keys
************

.. _jobtype:

Jobtype
=======

.. admonition:: Key
    :class: tip

    jobtype* = {string} 

With the ``jobtype`` keyword the user can choose from different engines to perform (not only) MD simulations.

Possible options are:

   1. **mm-md** - Represents a full molecular mechanics molecular dynamics simulation performed *via* the :ref:`GUFF <guffdatFile>` formalism and/or the ``Amber force field``. Respective input file keys are found in the :ref:`mmKeys` section.

   2. **qm-md** - Represents a full quantum mechanics molecular dynamics simulation. For more information see the :ref:`qmKeys` section.

   3. **qm-rpmd** - Represents a full quantum mechanics ring polymer molecular dynamics simulation. For more information see the :ref:`ringpolymermdKeys` section

   4. **qmmm-md** - Represents a hybrid quantum mechanics - molecular mechanics molecular dynamics simulation.

   5. **mm-opt** - represents a geometry optimization calculation using molecular mechanics. If the optimizer has not converged after ``nstep`` epochs, PQ writes a warning and ends normally. With :ref:`shake <shakeKey>` = ``on`` or ``mshake`` the constrained bonds keep their length and the forces are projected onto the constraints, so convergence uses the constrained forces (see ``examples/h2o_mm_opt_shake`` and ``examples/h2o_mm_opt_mshake``). The SHAKE projection uses ``shake-iter``, ``rattle-iter`` and :ref:`opt-rattle-timestep <optrattletimestepKey>`; for rigid molecules M-SHAKE is the direct choice. :ref:`distance-constraints <distanceConstraintsKey>` add their penalty energy and forces with the static force constant; ``dforce_constant_dt`` is not used (see ``examples/ar3_mm_opt_distance``). See ``examples/ar3_mm_opt`` for a small input.

   6. **mm-hessian** - represents a molecular mechanics Hessian calculation. By default, the geometry is optimized first and the Hessian is built at the optimized structure. Set ``optimize_before_hessian = false`` to calculate the Hessian directly at the input geometry. The pre-optimization applies SHAKE, M-SHAKE and distance constraints like ``mm-opt``. The Hessian is then the one of the unconstrained MM energy at the constrained minimum: no projection onto the constraints and no distance-constraint penalty.

.. _timestepKey:

Timestep
========

.. admonition:: Key
    :class: tip

    timestep* = {double} fs

With the ``timestep`` keyword the time step in ``fs`` of one molecular dynamics loop is set.

.. _nstepKey:

NStep
=====

.. admonition:: Key
    :class: tip

    nstep* = {uint+}

The ``nstep`` keyword sets the total number of MD steps or optimization epochs to be performed within this simulation run. It is required for MD job types, optimization job types and ``mm-hessian`` runs with ``optimize_before_hessian = true``. It is not required for ``mm-hessian`` runs with ``optimize_before_hessian = false``.

.. _floatingpointtypeKey:

Floating Point Type
===================

.. admonition:: Key
    :class: tip

    floating_point_type = {string} -> "double"

With the ``floating_point_type`` keyword the user can choose the precision of the floating point numbers used in the QM calculations if enabled by the external QM program/model.

Possible options are:

   1. **double** (default) - double precision floating point numbers are used

   2. **float** - single precision floating point numbers are used

.. _integratorKey:

Integrator
==========

.. admonition:: Key
    :class: tip

    integrator = {string} -> "v-verlet"

With the ``integrator`` keyword the user can choose the integrator type which should be applied.

Possible options are:

   1. **v-verlet** (default) - represents the Velocity-Verlet integrator 

.. _randomSeedKey:

Random Seed
===========

.. admonition:: Key
    :class: tip

    random_seed = {uint}

With the ``random_seed`` keyword the user can provide a seed for all random events of the MD simulation.

.. Danger::
    This keyword should be used only for reproducibility purposes.

.. _ignoreRestartVersionMismatchKey:

Ignore Restart Version Mismatch
===============================

.. admonition:: Key
    :class: tip

    ignore_restart_version_mismatch = {bool} -> false

If the :ref:`restartFile` contains the version of PQ that wrote it (in its ``!META_DATA`` line), PQ compares it with its own version while reading the file:

   1. **restart file older than PQ** - PQ prints a warning (to the log file and to stdout) asking the user to read the changelog and to make sure the restart file is still compatible.

   2. **restart file newer than PQ** - the restart file was probably written by a newer version of PQ and PQ stops with an error.

   3. **same version** or **no version information in the restart file** - nothing happens.

Only ``major.minor.patch`` decides the order; the commit hash of a development build is ignored. With ``ignore_restart_version_mismatch = true`` neither the warning nor the error is raised. The version of the restart file is written to the setup section of the log file.

.. _virialKey:

Virial
======

.. admonition:: Key
    :class: tip

    virial = {string} -> "molecular"

With the ``virial`` keyword the user can control if an intramolecular virial correction should be applied based on the definition of molecular units in the :ref:`moldescriptorFile` setup file.

Possible options are:

   1. **molecular** (default) - an intramolecular correction will be applied to the resulting virial from the force contributions

   2. **atomic** - no intramolecular correction to the resulting virial will be applied

With :ref:`shake <shakeKey>` on, the virial includes the constraint forces of SHAKE/RATTLE and M-SHAKE/M-RATTLE. For the
atomic virial these are all constraints. For the molecular virial only constraints between two molecules count, because
forces inside a molecule do not move its center of mass. Rigid water therefore gives the same average pressure with both
settings.

.. _startfileKey:

Start File
==========

.. admonition:: Key
    :class: tip

    start_file* = {file}

The ``start_file`` keyword sets the name of the :ref:`restartFile` file for an MD simulation of any kind.

.. _rpmdstartfileKey:

RPMD Start File
===============

.. admonition:: Key
    :class: tip

    rpmd_start_file = {file}

The ``rpmd_start_file`` keyword is used to continue a ring polymer MD simulation containing positions, velocities and forces of all atoms of each bead of the ring polymer.

.. _generaloutputKeys:

General Output Keys
===================

.. Note::
    The **PQ** application has a special naming convention for output files. For every job type a certain set of :ref:`outputFiles` is written per default. If no output file names are given all prefixes of the output files will be named ``default.<ext>``. If at least one of the output file keys was given in the input file - the program will determine the most common prefix (*i.e.* string before the first ``.`` character) and set it for all unspecified output files.

    This feature enables easier post-processing of data and deletion of output files as **PQ** does not overwrite any existing output files.

.. _outputfreqKey:

Output Frequency
================

.. admonition:: Key
    :class: tip

    output_freq = {uint} -> 1

The ``output_freq`` keyword sets the frequency (*i.e.* every n-th step) of how often the application should write into the :ref:`outputFiles`. For a complete dry run without any output files the output frequency can be set to ``0``.

.. centered:: *default value* = 1

.. _overwriteoutputkey:

Overwrite Output Files
======================

.. admonition:: Key
    :class: tip

    overwrite_output = {bool} -> false

The ``overwrite_output`` keyword allows the user to overwrite any existing output files.

.. centered:: *default value* = false

.. _includeoutputmetadatakey:

Output Metadata
===============

.. admonition:: Key
    :class: tip

    include_output_metadata = {bool} -> false

When enabled, ``include_output_metadata`` adds a comment header containing the
simulation timestep to the averaged and instantaneous MD energy files. It also
adds the effective simulation step to the comment line of trajectory, velocity,
force, and charge frames, including their ring-polymer variants. It is disabled
by default to preserve the existing file formats.

.. centered:: *default value* = false

.. _asyncoutputkey:

Asynchronous Output
===================

.. admonition:: Key
    :class: tip

    async_output = {bool} -> true

MD runs write the trajectory files and the restart file on a separate thread,
so the simulation does not wait for them. The trajectory files are the
trajectory, velocity, force and charge files, or the one extxyz, H5MD, ASE or
Zarr file chosen with :ref:`trajformatkey`. If PQ crashes, the
last one or two frames may be missing from these files. Set ``async_output``
to false to write them before the next step instead. PQ also writes them
directly if there is not enough free memory to hold the queued frames.

.. centered:: *default value* = true

.. _fileprefixkey:

File Prefix
===========

.. admonition:: Key
    :class: tip

    file_prefix = {string}

The ``file_prefix`` keyword allows the user to set a common prefix name for all generated :ref:`outputFiles`.

.. _logfilekey:

Log File
===========

.. admonition:: Key
    :class: tip

    output_file = {file} -> "default.log"

The ``output_file`` keyword sets the name for the :ref:`logFile`, in which important information about the performed calculation can be found. 

.. centered:: *default value* = "default.log"

.. _mdoutputfilekeys:

*******************
MD Output File Keys
*******************

All of the following output files are written during calculations using MD related jobtypes.

.. _boxfilekey:

Box File
========

.. admonition:: Key
    :class: tip

    box_file = {file} -> "default.box"

The ``box_file`` keyword sets the name for the :ref:`boxFile`, which stores information about the simulation box throughout the simulation.

.. centered:: *default value* = "default.box"

.. _chargefilekey:

Charge File
===========

.. admonition:: Key
    :class: tip

    charge_file = {file} -> "default.chrg"

The ``charge_file`` keyword sets the name for the :ref:`chargeFile`, which stores the atomic partial charges throughout the MD simulation.

.. centered:: *default value* = "default.chrg"

.. _trajformatkey:

Trajectory Format
=================

.. admonition:: Key
    :class: tip

    traj_format = {string} -> "xyz"

The ``traj_format`` keyword sets how MD runs write positions, velocities, forces and charges:

    - **xyz** (default): the :ref:`trajectoryFile`, :ref:`velocityFile`, :ref:`forceFile` and :ref:`chargeFile`
    - **extxyz**: one :ref:`extxyzFile` instead of these four files
    - **h5md**: one :ref:`h5mdFile` instead of these four files (needs PQ built with ``-DBUILD_WITH_HDF5=ON``)
    - **ase**: one :ref:`aseTrajFile` in ASE units instead of these four files
    - **zarr**: one :ref:`zarrTrajFile` (a directory) instead of these four files

.. _extxyzfilekey:

Extended XYZ File
=================

.. admonition:: Key
    :class: tip

    extxyz_file = {file} -> "default.extxyz"

The ``extxyz_file`` keyword sets the name of the :ref:`extxyzFile`, which is written if ``traj_format = extxyz``. Like the other output files, it follows ``file_prefix``.

.. _h5mdfilekey:

H5MD File
=========

.. admonition:: Key
    :class: tip

    h5md_file = {file} -> "default.h5md"

The ``h5md_file`` keyword sets the name of the :ref:`h5mdFile`, which is written if ``traj_format = h5md``. Like the other output files, it follows ``file_prefix``.

.. _asetrajfilekey:

ASE Trajectory File
===================

.. admonition:: Key
    :class: tip

    ase_traj_file = {file} -> "default.ase.traj"

The ``ase_traj_file`` keyword sets the name of the :ref:`aseTrajFile`, which is written if ``traj_format = ase``. Like the other output files, it follows ``file_prefix``.

.. _zarrtrajfilekey:

Zarr Trajectory File
====================

.. admonition:: Key
    :class: tip

    zarr_traj_file = {file} -> "default.traj.zarr"

The ``zarr_traj_file`` keyword sets the directory of the :ref:`zarrTrajFile`, which is written if ``traj_format = zarr``. Like the other output files, it follows ``file_prefix``.

.. _energyfilekey:

Energy File
===========

.. admonition:: Key
    :class: tip

    energy_file = {file} -> "default.en"

The ``energy_file`` keyword sets the name for the :ref:`energyFile`, in which the most important physical properties of the full simulation can be found.

.. centered:: *default value* = "default.en"

.. _enhancedSamplingFileKey:

Enhanced Sampling File
======================

.. admonition:: Key
    :class: tip

    enhanced-sampling-output = {file} -> "default.enhanced-sampling"

The ``enhanced-sampling-output`` keyword sets the name for the :ref:`enhancedSamplingFile`, which stores the collective variables and the bias energies. It is only written if :ref:`enhanced-sampling <enhancedSamplingKey>` is ``on``.

.. centered:: *default value* = "default.enhanced-sampling"

.. _forcefilekey:

Force File
==========

.. admonition:: Key
    :class: tip

    force_file = {file} -> "default.force"

The ``force_file`` keyword sets the name for the :ref:`forceFile`, which stores the atomic forces throughout the MD simulation.

.. centered:: *default value* = "default.force"

.. _infofilekey:

Info File
=========

.. admonition:: Key
    :class: tip

    info_file = {file} -> "default.info"

The ``info_file`` keyword sets the name for the :ref:`infoFile`, in which the most important physical properties of the last written step can be found.

.. centered:: *default value* = "default.info"

.. _instantenergyfilekey:

Instant Energy File
===================

.. admonition:: Key
    :class: tip

    instant_energy_file = {file} -> "default.instant_en"

The ``instant_energy_file`` keyword sets the name for the :ref:`instantEnergyFile`, in which the most important physical properties of the full simulation can be found.

.. centered:: *default value* = "default.instant_en"

.. _momentumfilekey:

Momentum File
=============

.. admonition:: Key
   :class: tip

    momentum_file = {file} -> "default.mom"

The ``momentum_file`` keyword sets the name for the :ref:`momentumFile`, which stores information about the total linear and total angular momentum throughout the MD simulation.

.. centered:: *default value* = "default.mom"

.. _referencefilekey:

Reference File
===============

.. admonition:: Key
   :class: tip

    reference_file = {file} -> "default.ref"

The ``reference_file`` keyword sets the name for the :ref:`refFile`, which lists the sources to be cited when publishing data with the chosen settings.

.. centered:: *default value* = "default.ref"

.. _optfilekey:

Optimization File
=================

.. admonition:: Key
    :class: tip

    opt_file = {file} -> "default.opt"

The ``opt_file`` keyword sets the name of the file in which geometry optimization jobs record the convergence of every step. Each line holds the step, the absolute and relative energy difference, the maximum and the RMS force, one flag per criterion (1: converged, -1: not converged, 0: criterion not used) and the four thresholds in the same order.

.. centered:: *default value* = "default.opt"

.. _rstfilekey:

Restart File
============

.. admonition:: Key
    :class: tip

    restart_file = {file} -> "default.rst"

The ``restart_file`` keyword sets the name for the :ref:`restartFile`, which contains all necessary information to restart (*i.e.* continue) the calculation from its current timestamp.

.. centered:: *default value* = "default.rst"

.. _stressfilekey:

Stress File
===========

.. admonition:: Key
    :class: tip

    stress_file = {file} -> "default.stress"

The ``stress_file`` keyword sets the name for the :ref:`stressFile`, which stores information about the stress tensor throughout the MD simulation.

.. centered:: *default value* = "default.stress"

.. _timingsfilekey:

Timings File
============

.. admonition:: Key
    :class: tip

    timings_file = {file} -> "default.timings"

The ``timings_file`` keyword sets the name for the :ref:`timingFile`, which tracks the time **PQ** takes for executing individual parts of the simulation.

.. centered:: *default value* = "default.timings"

.. _trajectoryfilekey:

Trajectory File
===============

.. admonition:: Key
    :class: tip

    traj_file = {file} -> "default.xyz"

The ``traj_file`` keyword sets the name for the :ref:`trajectoryFile`, which stores the atomic positions throughout the MD simulation.

.. centered:: *default value* = "default.xyz"

.. _hybridcenterfilekey:

Hybrid Center File
==================

.. admonition:: Key
    :class: tip

    hybrid_center_file = {file} -> "default.center.xyz"

The ``hybrid_center_file`` keyword sets the name for the :ref:`hybridCenterFile`, which stores the position of the inner region center in a hybrid type MD simulation.

.. centered:: *default value* = "default.center.xyz"

.. Note::

    The ``hybrid_center_file`` keyword is ignored for non-hybrid-type calculations.

.. _velocityfilekey:

Velocity File
=============

.. admonition:: Key
    :class: tip

    vel_file = {file} -> "default.vel"

The ``vel_file`` keyword sets the name for the :ref:`velocityFile`, which stores the atomic velocities throughout the MD simulation.

.. centered:: *default value* = "default.vel"

.. _virialfilekey:

Virial File
===========

.. admonition:: Key
    :class: tip

    virial_file = {file} -> "default.vir"

The ``virial_file`` keyword sets the name for the :ref:`virialFile`, which stores information about the virial tensor throughout the MD simulation.

.. centered:: *default value* = "default.vir"

.. _rpmdoutputfilekeys:

*********************
RPMD Output File Keys
*********************

All of the following output files are written during calculations using ring polymer MD jobtype. The files represent the trajectories of all individual beads.

.. _rpmdchargefilekey:

RPMD Charge File
================

.. admonition:: Key
    :class: tip

    rpmd_charge_file = {file} -> "default.rpmd.chrg"

The ``rpmd_charge_file`` keyword sets the name for the file containing partial charges of all atoms of each bead of the ring polymer trajectory.

.. centered:: *default value* = "default.rpmd.chrg"

.. _rpmdenergyfilekey:

RPMD Energy File
================

.. admonition:: Key
    :class: tip

    rpmd_energy_file = {file} -> "default.rpmd.en"

The ``rpmd_energy_file`` keyword sets the name for the file containing relevant energy data for each ring polymer bead of the simulation.

.. centered:: *default value* = "default.rpmd.en"

.. _rpmdforcefilekey:

RPMD Force File
===============

.. admonition:: Key
    :class: tip

    rpmd_force_file = {file} -> "default.rpmd.force"

The ``rpmd_force_file`` keyword sets the name for the file containing forces of all atoms of each bead of the ring polymer trajectory.

.. centered:: *default value* = "default.rpmd.force"


.. _rpmdrestartfilekey:

RPMD Restart File
=================

.. admonition:: Key
    :class: tip

    rpmd_restart_file = {file} -> "default.rpmd.rst"

The ``rpmd_restart_file`` keyword sets the name for the ring polymer restart file, which contains all necessary information to restart (*i.e.* continue) the calculation from its current timestamp.

.. centered:: *default value* = "default.rpmd.rst"

.. _rpmdtrajectoryfilekey:

RPMD Trajectory File
====================

.. admonition:: Key
    :class: tip

    rpmd_traj_file = {file} -> "default.rpmd.xyz"

The ``rpmd_traj_file`` keyword sets the name for the file containing positions of all atoms of each bead of the ring polymer trajectory.

.. centered:: *default value* = "default.rpmd.xyz"

.. _rpmdvelocityfilekey:

RPMD Velocity File
==================

.. admonition:: Key
    :class: tip

    rpmd_vel_file = {file} -> "default.rpmd.vel"

The ``rpmd_vel_file`` keyword sets the name for the file containing velocities of all atoms of each bead of the ring polymer trajectory.

.. centered:: *default value* = "default.rpmd.vel"

.. _setupfilekeys:

****************
Setup File Keys
****************

In order to set up certain calculations additional input files have to be used. The names of these setup files have to be specified in the 
input file. Further information about the individual files can be found in the :ref:`setupFiles` section.

.. Note::

    ``topology_file`` becomes mandatory when :ref:`force-field <forcefieldKey>`
    is set to ``on`` or ``bonded``, or when :ref:`shake <shakeKey>` is set to
    ``on`` or ``shake``. ``parameter_file`` becomes mandatory when
    :ref:`force-field <forcefieldKey>` is set to ``on`` or ``bonded``.
    ``cv_file`` becomes mandatory when
    :ref:`enhanced-sampling <enhancedSamplingKey>` is ``on``.

.. _moldescriptorfileKey:

Moldescriptor File
==================

.. admonition:: Key
    :class: tip

    moldescriptor_file = {file} -> "moldescriptor.dat"

.. centered:: *default value* = "moldescriptor.dat"

.. _gufffileKey:

GUFF File
=========

.. admonition:: Key
    :class: tip

    guff_file = {file} -> "guff.dat"

The file is not needed if the non-bonded interactions come from the force field, or if all MM molecules are waters of a water model (``water_inter``).

.. centered:: *default value* = "guff.dat"

.. _dftbfileKey:

DFTB Setup File
===============

.. admonition:: Key
    :class: tip

    dftb_file = {file} -> "dftb_in.template"

.. centered:: *default value* = "dftb_in.template"

.. _turbomolefileKey:

TURBOMOLE Setup File
====================

.. admonition:: Key
    :class: tip

    turbomole_file = {file} -> "tm_define.template"

.. centered:: *default value* = "tm_define.template"

.. _orcafileKey:

ORCA Setup File
===============

.. admonition:: Key
    :class: tip

    orca_file = {file} -> "orca.template"

The external ``orca_rimp2.py``, ``orca_hf.py`` and ``orca_dft.py`` runners read
this shared template. An example
and the stage-placeholder contract are provided in ``examples/orca/``.
Load ORCA before running PQ, or set ``ORCA_EXE`` to its full executable path.

.. _topologyFileKey:

Topology File
=============

.. admonition:: Key
    :class: tip

    topology_file = {file}

.. _parameterFileKey:

Parameter File
==============

.. admonition:: Key
    :class: tip

    parameter_file = {file}

M-SHAKE File
============

.. admonition:: Key
    :class: tip

    mshake_file = {file}

.. _intraNonBondedFileKey:

Intra-NonBonded_File
====================

.. admonition:: Key
    :class: tip

    intra-nonbonded_file = {file}

.. _cvFileKey:

Collective Variable File
========================

.. admonition:: Key
    :class: tip

    cv_file = {file}

The :ref:`cvFile` defines the collective variables and the biases of a run with :ref:`enhanced-sampling <enhancedSamplingKey>`. It has to exist if the key is given, but its content is ignored if enhanced sampling is ``off``.

.. _simulationboxKeys:

*******************
Simulation Box Keys
*******************

.. _densityKey:

Density
=======

.. admonition:: Key
    :class: tip

    density = {double} kgL⁻¹

With the ``density`` keyword the box dimension of the system can be inferred from the total mass of the simulation box.

.. Note::
    This keyword implies that the simulation box has a cubic shape. Furthermore, the ``density`` keyword will be ignored if in the :ref:`restartFile` contains any box information.

.. _radialCoulombCutoffKey:

Radial Coulomb Cutoff
=====================

.. admonition:: Key
    :class: tip


    rcoulomb = {double} :math:`\mathrm{\mathring{A}}` -> 12.5 :math:`\mathrm{\mathring{A}}`

With the ``rcoulomb`` keyword the radial cut-off in :math:`\mathrm{\mathring{A}}` of Coulomb interactions for MM-MD type simulations can be set. If pure QM-MD type simulations are applied this keyword will be ignored and the value will be set to 0 :math:`\mathrm{\mathring{A}}`.

.. centered:: *default value* = 12.5 :math:`\mathrm{\mathring{A}}` (for MM-MD type simulations)

.. _initialvelocitiesKey:

Initial Velocities
==================

.. admonition:: Key
    :class: tip

    init_velocities = {string} -> false

To initialize the velocities of the system according to the target temperature with a Boltzmann distribution the user has to set the ``init_velocities`` to ``true`` or ``force``.

Possible options are:

   1. **false** (default) - velocities are taken from start file; if they are all zero, the MD starts at 0 K and PQ writes a warning unless the start temperature (``start_temp``, else ``temp``) is 0 K

   2. **true** - velocities are initialized according to a Boltzmann distribution at the target temperature, if all velocities in the start file are zero or not given

   3. **force** - velocities are initialized according to a Boltzmann distribution at the target temperature, regardless of the velocities in the start file

.. Danger::
    The option ``force`` should be used very carefully, since it neglects the velocities in the start file.

.. _temperatureCouplingKeys:

*************************
Temperature Coupling Keys
*************************

.. _temperatureKey:
 
Temperature
===========

.. admonition:: Key
    :class: tip

    temp = {double} K

With the ``temp`` keyword the target temperature in ``K`` of the system can be set. 

.. Note::
    This keyword is not restricted to the use of any temperature coupling method, as it is used *e.g.* also for the initialization of Boltzmann distributed velocities or the reset of the system temperature.

.. _startingTemperatureKey:

Starting Temperature
====================

.. admonition:: Key
    :class: tip

    start_temp = {double} K

With the ``start_temp`` keyword the initial temperature in ``K`` of the system can be set. If a value is given the PQ application will perform a temperature ramping from the ``start_temp`` to the ``temp`` value.

.. Note::
    ``start_temp`` only sets the start of the temperature ramp, it does not set the velocities. If all velocities in the start file are zero, set ``init_velocities = true``; otherwise the MD starts at 0 K and PQ writes a warning (none for a 0 K start).

.. _endTemperatureKey:

End Temperature
===============

.. admonition:: Key
    :class: tip

    end_temp = {double} K

The ``end_temp`` keyword is a synonym for the ``temp`` keyword and can be used to set the target temperature of the system. It cannot be used in combination with the ``temp`` keyword.

.. _temperaturerampstepsKey:

Temperature Ramp Steps
======================

.. admonition:: Key
    :class: tip

    temp_ramp_steps = {uint+}

With the ``temp_ramp_steps`` keyword the user can specify the number of steps for the temperature ramping from the ``start_temp`` to the ``temp`` value. If no starting temperature is given the keyword will be ignored. If a starting temperature is given and this keyword is omitted the temperature ramping will be performed over the full simulation time.

.. centered:: *default value* = full simulation time

.. _temperatureRampFrequencyKey:

Temperature Ramp Frequency
==========================

.. admonition:: Key
    :class: tip

    temp_ramp_frequency = {uint+} -> 1

With the ``temp_ramp_frequency`` keyword the user can specify the frequency of the temperature ramping from the ``start_temp`` to the ``temp`` value. If no starting temperature is given the keyword will be ignored. If a starting temperature is given and this keyword is omitted the temperature ramping will be performed, so that each step the temperature is increased by the same value.

If the ramp length is not divisible by this frequency, the temperature increments are scaled by the number of scheduled updates so that the final update reaches the requested target temperature exactly.

.. centered:: *default value* = 1 step

.. _thermostatKey:

Thermostat
==========

.. admonition:: Key
    :class: tip

    thermostat = {string} -> "none"

With the ``thermostat`` keyword the temperature coupling method can be chosen.

Possible options are:

   1. **none** (default) - no thermostat is set, hence {N/µ}{p/V}E settings are applied.

   2. **berendsen** - the `Berendsen <https://doi.org/10.1063/1.448118>`__ weak coupling thermostat. Based on the rescaling of velocities according to the scaling factor :math:`\zeta`, equation :eq:`BerendsenThermostatEquation`. Ideal for crude temperature adjustments. Not able to reproduce the correct canonical ensemble.

        .. math:: \zeta = \sqrt{1 + \frac{\Delta t}{\tau} \left( \frac{T_0}{T} - 1 \right)}
            :label: BerendsenThermostatEquation

   3. **velocity_rescaling** - the stochastic velocity rescaling thermostat also known as `Bussi-Donadio-Parrinello <https://doi.org/10.1063/1.2408420>`__ thermostat. Based on the rescaling of velocities according to the scaling factor :math:`\zeta`, equation :eq:`BussiDonadioParrinelloThermostatEquation`. Enforces a canonical kinetic energy distribution.

        .. math:: \zeta = \sqrt{1 + \frac{\Delta t}{\tau} \left( \frac{T_0}{T} - 1 +2 \sqrt{\frac{T_0}{T} \frac{\Delta t}{\tau} \frac{1}{df}} dW \right)}
            :label: BussiDonadioParrinelloThermostatEquation

   4. **langevin** - temperature coupling *via* stochastic Langevin dynamics. Based on modifying the force of each individual particle :math:`F_{\text i}` *via* a friction force :math:`\gamma \cdot p_{\text i}` and a random force :math:`\xi`, equation :eq:`LangevinThermostatEquation`. The friction coefficient :math:`\gamma` can be set with the :ref:`frictionKey` keyword. Enforces a canonical kinetic energy distribution. However, the Langevin thermostat is unable to conserve the total momentum of the system, which may lead to critical errors in the resulting dynamical data.

        .. math:: m_{\text i} \dot{v}_{\text i} = F_{\text i} - \gamma \cdot p_{\text i} + \xi
            :label: LangevinThermostatEquation

   5. **nh-chain** - temperature coupling *via* `Nose Hoover extended Lagrangian <https://doi.org/10.1063/1.463940>`__. Based on modifying the forces after each time step. The length of the Nose Hoover chain and the coupling frequency can be set with the :ref:`nhchainlenghtKey` and the :ref:`couplingFrequencyKey` keywords, respectively. Enforces a canonical kinetic energy distribution.

   6. **nh-chain-mtk** - the same Nose Hoover chain, integrated with the `Martyna-Tuckerman-Klein scheme <https://doi.org/10.1080/00268979600100761>`__: the chain is advanced in two half steps around each time step and scales the velocities instead of changing the forces. Use it for large time steps (for example 2 fs with constraints) or when the start temperature is far from the target, where **nh-chain** can blow up. It reads the same :ref:`nhchainlenghtKey` and :ref:`couplingFrequencyKey` keywords and restart files work with both.

        .. code-block:: text

            thermostat = nh-chain-mtk
            temp = 300
            nh-chain_length = 3
            coupling_frequency = 1000

.. _temperatureRelaxationTimeKey:

Temperature Relaxation Time
===========================

This keyword is used in combination with the Berendsen and velocity rescaling thermostat.

.. admonition:: Key
    :class: tip

    t_relaxation = {double} ps -> 0.1 ps

With the ``t_relaxation`` keyword the relaxation time in ``ps`` (*i.e.* :math:`\tau`) of the Berendsen or stochastic velocity rescaling thermostat is set, see equations :eq:`BerendsenThermostatEquation` and :eq:`BussiDonadioParrinelloThermostatEquation`.

.. centered:: *default value* = 1.0 ps

.. _frictionKey:

Friction
========

.. admonition:: Key
    :class: tip

    friction = {double} ps⁻¹ -> 0.1 ps⁻¹

With the ``friction`` keyword the friction coefficient :math:`\gamma` in ``ps⁻¹`` of the Langevin thermostat, equation :eq:`LangevinThermostatEquation`, can be set.

.. centered:: *default value* = 0.1 ps⁻¹

.. _nhchainlenghtKey:

NH-Chain Length
===============

.. admonition:: Key
    :class: tip

    nh-chain_length = {uint+} -> 3

With the ``nh-chain_length`` keyword the length of the chain for temperature control *via* an extended Nose-Hoover Lagrangian can be set.

.. centered:: *default value* = 3

.. _couplingFrequencyKey:

Coupling Frequency
==================

.. admonition:: Key
    :class: tip

    coupling_frequency = {double} cm⁻¹ -> 1000 cm⁻¹

With the ``coupling_frequency`` keyword the coupling frequency of the Nose-Hoover chain in ``cm⁻¹`` can be set.

.. centered:: *default value* = 1000 cm⁻¹

.. _pressureCouplingKeys:

**********************
Pressure Coupling Keys
**********************

.. _pressureKey:

Pressure
========

.. admonition:: Key
    :class: tip

    pressure = {double} bar

With the ``pressure`` keyword the target pressure in ``bar`` of the system can be set. 

.. Note::
    This keyword is only used if a manostat for controlling the pressure is explicitly defined.

.. _manostatKey:

Manostat
========

.. admonition:: Key
    :class: tip

    manostat = {string} -> "none"

With the ``manostat`` keyword the type of pressure coupling can be chosen.

Possible options are:

   1. **none** (default) - no pressure coupling is applied (*i.e.* constant volume)

   2. **berendsen** - Berendsen weak coupling manostat

   3. **stochastic_rescaling** - stochastic cell rescaling manostat

Berendsen and stochastic cell rescaling move molecular centers while preserving
internal molecular coordinates. Use ``virial = molecular`` for consistent
pressure coupling of multi-atom molecules. Selecting ``virial = atomic`` for
these systems prints a warning during setup and remains allowed for backward
compatibility. For monatomic systems, both pressure estimators coincide.
Atomic virial is also available when pressure coupling is disabled.

.. Note::
    In a QM MD run the manostat needs a periodic QM program: ``dftbplus``,
    ``ase-dftbplus``, ``ase-xtb``, ``mace``, ``fennol``, or ``pyscf`` with
    :ref:`pyscf_periodic <pyscfPeriodicKey>` = true. ``orca``, ``turbomole``
    and molecular ``pyscf`` run without a cell, so the box does not enter
    their energy and PQ stops with an error if a manostat is set. For them PQ
    takes the QM virial from positions and forces, as in QM/MM. QM/MM runs can
    use a manostat with any QM program.

.. _pressureRelaxationKey:

Pressure Relaxation
===================

This keyword is used in combination with the Berendsen and stochastic cell rescaling manostat.

.. admonition:: Key
    :class: tip

    p_relaxation = {double} ps -> 1.0 ps

With the ``p_relaxation`` keyword the relaxation time in ``ps`` (*i.e.* :math:`\tau`) of the Berendsen or stochastic cell rescaling manostat is set.

.. centered:: *default value* = 0.1 ps

.. _compressibilityKey:

Compressibility
===============

This keyword is used in combination with the Berendsen and stochastic cell rescaling manostat.

.. admonition:: Key
    :class: tip

    compressibility = {double} bar⁻¹ -> 4.591e-5 bar⁻¹

With the ``compressibility`` keyword the user can specify the compressibility of the target system in ``bar⁻¹`` for the Berendsen and stochastic cell rescaling manostat.

.. centered:: *default value* = 4.591e-5 bar⁻¹ (compressibility of water)

.. _isotropyKey:

Isotropy
========

.. admonition:: Key
    :class: tip

    isotropy = {string} -> "isotropic"

With the ``isotropy`` keyword the isotropy of the pressure coupling for all manostat types is controlled.

Possible options are:

   1. **isotropic** (default) - all axes are scaled with the same scaling factor

   2. **xy** - semi-isotropic settings, with axes ``x`` and ``y`` coupled isotropic

   3. **xz** - semi-isotropic settings, with axes ``x`` and ``z`` coupled isotropic

   4. **yz** - semi-isotropic settings, with axes ``y`` and ``z`` coupled isotropic

   5. **anisotropic** - all axes are coupled in an anisotropic way

   6. **full_anisotropic** - all axes are coupled in an anisotropic way and the box angles are also scaled

      This needs a box that can change its angles, so the box becomes a triclinic box also if the start file gives angles of 90°. Triclinic boxes are only supported for QM-MD and RP-QM-MD; in a classical MM-MD run ``full_anisotropic`` is refused with an error.

.. _fixedAxisKey:

Fixed Axis
==========

.. admonition:: Key
    :class: tip

    fixed_axis = {string} -> "none" (with manostat) / "all" (without manostat)

With the ``fixed_axis`` keyword, individual cell axes can be kept fixed (*i.e.* not scaled by the manostat) during the simulation.

Possible options are:

   1. **none** - no axis is fixed (all axes are coupled according to the chosen isotropy)

   2. **x** - fix the x-axis

   3. **y** - fix the y-axis

   4. **z** - fix the z-axis

   5. **xy** / **yx** - fix the x- and y-axes (1D scaling along z)

   6. **xz** / **zx** - fix the x- and z-axes (1D scaling along y)

   7. **yz** / **zy** - fix the y- and z-axes (1D scaling along x)

   8. **all** / **xyz** - fix all three axes

.. Note::
    **Default values:**

    * When **no manostat** is selected (``manostat = none``), the default is ``all`` (*i.e.* all three axes remain fixed and no volume scaling occurs).
    * When a **manostat is selected**, the default is ``none`` (*i.e.* all axes are free to scale unless explicitly specified otherwise).

For Berendsen coupling, the scalar compressibility controls volume relaxation
over the free axes. Length increments are normalized by the number of free
axes, so fixing an axis does not reduce the first-order hydrostatic volume
response of the remaining axes.

.. Note::
    **Target Pressure and Energy Output:**

    When one or more axes are fixed, the target pressure specified by :ref:`pressureKey` is applied exclusively to the remaining non-fixed (coupled) axes. In the :ref:`energyFile` (``.en``) and :ref:`infoFile` (``.info``), the instantaneous average pressure of the non-fixed axes is additionally reported as :math:`P_{\text{coupled}}` (or ``P(COUPLED)``), which is the quantity that approaches the target pressure. The total 3D scalar pressure :math:`P` continues to be reported as usual.

.. Warning::
    **Disallowed keyword combinations:**

    * **Manostat with all axes fixed:** Setting ``fixed_axis = all`` (or ``xyz``) while a manostat is active is disallowed and throws an error, as fixing all axes contradicts active pressure coupling.
    * **Semi-isotropic pressure coupling:** For semi-isotropic coupling (``isotropy = xy``, ``xz``, or ``yz``), the only allowed ``fixed_axis`` settings are ``none`` or the respective out-of-plane anisotropic axis. Fixing axes within the isotropically coupled 2D plane is disallowed.

.. _resetKineticsKeys:

*******************
Reset Kinetics Keys
*******************

.. _nscaleKey:

NScale
======

.. admonition:: Key
    :class: tip

    nscale = {uint} -> 0

With the ``nscale`` keyword the user can specify the first ``n`` steps in which the temperature is reset *via* a hard scaling approach to the target temperature.

.. Note::
    Resetting the temperature to the target temperature does imply also a subsequent reset of the total box momentum. Furthermore, resetting to the target temperature does not necessarily require a constant temperature ensemble setting.

.. centered:: *default value* = 0 (*i.e.* never)

.. _fscaleKey:

FScale
======

.. admonition:: Key
    :class: tip

    fscale = {uint} -> nstep + 1

With the ``fscale`` keyword the user can specify the frequency ``f`` at which the temperature is reset *via* a hard scaling approach to the target temperature.

.. Note:: 
    Resetting the temperature to the target temperature does imply also a subsequent reset of the total box momentum. Furthermore, resetting to the target temperature does not necessarily require a constant temperature ensemble setting.

.. centered:: *default value* = nstep + 1 (*i.e.* never)

.. centered:: *special case* = 0 -> nstep + 1 

.. _nresetKey:

NReset
======

.. admonition:: Key
    :class: tip

    nreset = {uint} -> 0

With the ``nreset`` keyword the user can specify the first ``n`` steps in which the total box momentum is reset.

.. centered:: *default value* = 0 (*i.e.* never)

.. _fresetKey:

FReset
======

.. admonition:: Key
    :class: tip

    freset = {uint} -> nstep + 1

With the ``freset`` keyword the user can specify the frequency ``f`` at which the total box momentum is reset.

.. centered:: *default value* = nstep + 1 (*i.e.* never)

.. centered:: *special case* = 0 -> nstep + 1

.. _nresetangularKey:

NReset Angular
==============

.. admonition:: Key
    :class: tip

    nreset_angular = {uint} -> 0

With the ``nreset_angular`` keyword the user can specify the first ``n`` steps in which the total angular box momentum is reset.

.. Danger::
    This setting should be used very carefully, since in periodic systems a reset of the angular momentum can result in severe unphysical behavior.

.. centered:: *default value* = 0 (*i.e.* never)

.. _freseangularKey:

FReset Angular
==============

.. admonition:: Key
    :class: tip

    freset_angular = {uint} -> nstep + 1

With the ``freset_angular`` keyword the user can specify the frequency ``f`` at which the total angular box momentum is reset.

.. Danger::
    This setting should be used very carefully, since in periodic systems a reset of the angular momentum can result in severe unphysical behavior.

.. centered:: *default value* = nstep + 1 (*i.e.* never)

.. centered:: *special case* = 0 -> nstep + 1 

.. _fresetforcesKey:

FReset Forces
=============

.. admonition:: Key
    :class: tip

    freset_forces = {uint} -> nstep + 1

With the ``freset_forces`` keyword the user can specify the frequency ``f`` at which the total force of the system is reset. At each reset step the average force vector is subtracted from every atom, so that the summed force over all atoms is zero.

.. centered:: *default value* = nstep + 1 (*i.e.* never)

.. centered:: *special case* = 0 -> nstep + 1

.. _momentumwarnthresholdKey:

Momentum Warn Threshold
=======================

.. admonition:: Key
    :class: tip

    momentum_warn_threshold = {double} -> 0.01

With the ``momentum_warn_threshold`` keyword the user can set when PQ warns about a drifting total momentum: once per run, if the centre-of-mass velocity exceeds this fraction of the thermal velocity :math:`\sqrt{k_B T / m}` (mean atomic mass :math:`m`). The warning names the reset setting to change: ``freset`` if there is no periodic momentum reset (also after ``nreset``/``nscale`` have ended), or a smaller ``freset`` if the drift builds up between periodic resets. A value of 0 disables the warning.

.. centered:: *default value* = 0.01

.. _constraintsKeys:

****************
Constraints Keys
****************

.. _shakeKey:

Shake
=====

.. admonition:: Key
    :class: tip

    shake = {string} -> "off"

With the ``shake`` keyword the SHAKE/RATTLE algorithm for bond constraints can be activated.

Possible options are:

   1. **off** (default) - no shake will be applied

   2. **on** or **shake** - SHAKE for bond constraints defined in the :ref:`topologyFile` will be applied.

   3. **mshake** - M-SHAKE for bond constraints defined in a special :ref:`mshakeFile` will be applied. As the M-SHAKE algorithm is designed for the treatment of rigid body molecular units the general shake algorithm will be activated automatically along with the M-SHAKE algorithm. The shake bonds can be defined as usual in the :ref:`topologyFile` and if no SHAKE bonds are defined only the M-SHAKE algorithm will be applied (without any overhead)

.. _shaketoleranceKey:

Shake Tolerance
===============

.. admonition:: Key
    :class: tip

    shake-tolerance = {double} -> 1e-8

With the ``shake-tolerance`` keyword the user can specify the tolerance, with which the bond length of the shaked bonds should converge.

.. centered:: *default value* = 1e-8

.. _shakeiterationKey:

Shake Iteration
===============

.. admonition:: Key
    :class: tip

    shake-iter = {uint+} -> 20

With the ``shake-iter`` keyword the user can specify the maximum number of iterations until the convergence of the bond lengths should be reached within the shake algorithm. In ``mm-opt`` and ``mm-hessian`` each optimization step moves the atoms much further than an MD step, so the default there is 1000.

.. centered:: *default value* = 20 (1000 in ``mm-opt`` and ``mm-hessian``)

.. _rattletoleranceKey:

Rattle Tolerance
================

.. admonition:: Key
    :class: tip


    rattle-tolerance = {double} s⁻¹kg⁻¹ -> 1e4 s⁻¹kg⁻¹ 


With the ``rattle-tolerance`` keyword the user can specify the tolerance in ``s⁻¹kg⁻¹``, with which the velocities of the shaked bonds should converge.

.. centered:: *default value* = 1e4 s⁻¹kg⁻¹

.. _rattleiterationKey:

Rattle Iteration
================

.. admonition:: Key
    :class: tip

    rattle-iter = {uint+} -> 20

With the ``rattle-iter`` keyword the user can specify the maximum number of iterations until the convergence of the velocities of the shaked bonds should be reached within the rattle algorithm. In ``mm-opt`` and ``mm-hessian`` RATTLE projects the full force in each optimization step, so the default there is 1000.

.. centered:: *default value* = 20 (1000 in ``mm-opt`` and ``mm-hessian``)

.. _optrattletimestepKey:

Optimization Rattle Time Step
=============================

.. admonition:: Key
    :class: tip

    opt-rattle-timestep = {double} fs -> 1.0 fs

``mm-opt`` has no time step, but RATTLE works on velocities. To remove the constraint components from the forces, ``mm-opt`` turns the forces into the velocities :math:`\Delta t \, F / m` with :math:`\Delta t` = ``opt-rattle-timestep``, applies RATTLE and turns them back into forces. RATTLE stops when these velocities meet ``rattle-tolerance``, so a larger ``opt-rattle-timestep`` projects the forces more tightly and needs more ``rattle-iter``. Only used in ``mm-opt`` and the ``mm-hessian`` pre-optimization with :ref:`shake <shakeKey>`.

.. centered:: *default value* = 1.0 fs

.. _mshaketoleranceKey:

MShake Tolerance
================

.. admonition:: Key
    :class: tip

    mshake-tolerance = {double} -> 1e-8

With the ``mshake-tolerance`` keyword the user can specify the tolerance, with which the bond length of the mshaked bonds should converge.

.. centered:: *default value* = 1e-8

.. _mshakeiterationKey:

MShake Iteration
================

.. admonition:: Key
    :class: tip

    mshake-iter = {uint+} -> 20

With the ``mshake-iter`` keyword the user can specify the maximum number of iterations until the convergence of the bond lengths should be reached within the mshake algorithm.

.. centered:: *default value* = 20

.. _distanceConstraintsKey:

Distance Constraints
====================

.. admonition:: Key
    :class: tip

    distance-constraints = {string} -> "off"

With the ``distance-constraints`` keyword it is possible to activate distance constraints for the simulation. The distance constraints are defined *via* the :ref:`topologyFile`.

.. centered:: *default value* = "off"

.. _enhancedSamplingKeys:

**********************
Enhanced Sampling Keys
**********************

.. _enhancedSamplingKey:

Enhanced Sampling
=================

.. admonition:: Key
    :class: tip

    enhanced-sampling = {bool} -> false

With ``enhanced-sampling = on`` PQ reads collective variables (CVs) and biases from the :ref:`cvFile` given by :ref:`cv_file <cvFileKey>`, and adds the forces of the biases in every step. A CV is a distance, an angle or a dihedral between atoms, the radius of gyration of a group of atoms, or the difference of two other CVs; a bias is an energy that depends on one CV. At the moment there is one type, the harmonic bias

.. math::

    E = \frac{1}{2} k (\xi - \xi_0)^2

with the CV :math:`\xi`, its target :math:`\xi_0` and the force constant :math:`k`. It can be used for umbrella sampling or as a restraint.

Possible options are:

   1. **off** (default) - no biases; a given ``cv_file`` is ignored

   2. **on** - the biases of the ``cv_file`` are applied. The key ``cv_file`` is then mandatory. Without biases in the file the run is not changed, and the CVs are only written.

The energy of the biases is part of the total energy, and the biases contribute to the virial and so to the pressure. All CVs and the energy of every bias are written to the :ref:`enhancedSamplingFile`, the sum of the bias energies is the column ``TOTAL-BIAS`` of the :ref:`energyFile`.

Enhanced sampling works with the job types ``mm-md``, ``qm-md`` and ``qmmm-md``. PQ stops with an error for ring polymer MD, optimizations and Hessian calculations.

.. code-block:: text

    jobtype           = mm-md;
    enhanced-sampling = on;
    cv_file           = bias.dat;

See ``examples/h2o_mm_umbrella`` for a complete input.

.. centered:: *default value* = false

.. _mmKeys:

*******
MM Keys
*******

.. _noncoulombKey:

NonCoulomb
==========

.. admonition:: Key
    :class: tip

    noncoulomb = {string} -> "guff"

With the ``noncoulomb`` keyword the user can specify which kind of GUFF formalism should be used for parsing the :ref:`guffdatFile`.

.. Note::

    This keyword is only considered if an MM-MD type simulation is requested and the :ref:`forcefieldKey` is turned off.

Possible options are:

   1. **guff** (default) - full GUFF formalism

   2. **lj** - Lennard Jones quick routine

   3. **buck** - Buckingham quick routine

   4. **morse** - Morse quick routine

.. _forcefieldKey:

Force Field
===========

.. admonition:: Key
    :class: tip

    force-field = {string} -> "off"

With the ``force-field`` keyword the user can switch from the GUFF formalism to a force field type simulation. Force field setup files are described in the :ref:`setupFiles` section.

Possible options are:

   1. **off** (default) - GUFF formalism is applied

   2. **on** - full force field definition is applied

   3. **bonded** - non bonded interaction are described *via* GUFF formalism and bonded interactions *via* force field approach

.. _waterModelKeys:

*****************
Water Model Keys
*****************

.. |H2O-DC| replace:: H\ :sub:`2`\ O-DC
.. _H2O-DC: https://pubs.acs.org/doi/10.1021/jp3002383


.. _intraWaterModelKey:

Intramolecular Water Model
==========================

.. admonition:: Key
    :class: tip

    water_intra = {string}

With the ``water_intra`` keyword the model for the intramolecular water potential can be chosen.

Possible options are:

   1. **SPC** - `SPC <https://doi.org/10.1007/978-94-015-7658-1_21>`__

   2. **SPC_E** - `SPC/E <https://pubs.acs.org/doi/10.1021/j100308a038>`__

   3. **SPC_Fw** - `SPC/Fw <https://pubs.aip.org/aip/jcp/article/124/2/024503/295556>`__

   4. **qSPC_Fw** - `qSPC/Fw <https://pubs.aip.org/aip/jcp/article/125/18/184507/187988>`__

   5. **SPC_DC** - `SPC/DC <https://pubs.acs.org/doi/10.1021/jp3002383>`__

   6. **H2O-DC** - |H2O-DC|_
   
   7. **TIP3P** - `TIP3P <https://pubs.aip.org/aip/jcp/article/79/2/926/776316>`__

   8. **OPC3** - `OPC3 <https://pubs.aip.org/aip/jcp/article/145/7/074501/810108>`__

   9. **SPC-mTR** - `SPC-mTR <https://www.sciencedirect.com/science/article/pii/S0378381297002719>`__

   10. **TIP3P-mTR** - `TIP3P-mTR <https://www.sciencedirect.com/science/article/pii/S0378381297002719>`__



.. _interWaterModelKey:

Intermolecular Water Model
==========================

.. admonition:: Key
    :class: tip

    water_inter = {string}

With the ``water_inter`` keyword the model for the intermolecular water potential can be chosen.

Possible options are:

   1. **SPC** - `SPC <https://doi.org/10.1007/978-94-015-7658-1_21>`__

   2. **SPC_E** - `SPC/E <https://pubs.acs.org/doi/10.1021/j100308a038>`__

   3. **SPC_Fw** - `SPC/Fw <https://pubs.aip.org/aip/jcp/article/124/2/024503/295556>`__

   4. **qSPC_Fw** - `qSPC/Fw <https://pubs.aip.org/aip/jcp/article/125/18/184507/187988>`__

   5. **SPC_DC** - `SPC/DC <https://pubs.acs.org/doi/10.1021/jp3002383>`__

   6. **H2O-DC** - |H2O-DC|_
   
   7. **TIP3P** - `TIP3P <https://pubs.aip.org/aip/jcp/article/79/2/926/776316>`__

   8. **OPC3** - `OPC3 <https://pubs.aip.org/aip/jcp/article/145/7/074501/810108>`__

   9. **SPC-mTR** - `SPC-mTR <https://www.sciencedirect.com/science/article/pii/S0378381297002719>`__

   10. **TIP3P-mTR** - `TIP3P-mTR <https://www.sciencedirect.com/science/article/pii/S0378381297002719>`__




.. _noncoulombRadiusKey:

NonCoulombRadiusCutoff
======================

.. admonition:: Key
    :class: tip

    rnoncoulomb = {double} :math:`\mathrm{\mathring{A}}` -> :ref:`rcoulomb <radialCoulombCutoffKey>`

With the ``rnoncoulomb`` keyword the user can specify the cutoff radius for non-coulomb interactions.

.. centered:: *default value* = the value of :ref:`rcoulomb <radialCoulombCutoffKey>`

.. _noncoulombRadiusWaterKey:

NonCoulombRadiusCutoffWater
===========================

.. admonition:: Key
    :class: tip

    rnoncoulomb_water = {double} :math:`\mathrm{\mathring{A}}` -> :ref:`rnoncoulomb <noncoulombRadiusKey>`

With the ``rnoncoulomb_water`` keyword the user can specify a dedicated cutoff radius for the non-coulomb interactions of the intermolecular :ref:`water models <waterModelKeys>` only. All other non-coulomb interactions keep using :ref:`rnoncoulomb <noncoulombRadiusKey>`.

.. centered:: *default value* = the value of :ref:`rnoncoulomb <noncoulombRadiusKey>`

.. _longrangecorrectionKeys:

*********************
Long Range Correction
*********************

.. _longrangeKey:

Long Range
==========

.. admonition:: Key
    :class: tip

    long_range = {string} -> "none"

With the ``long_range`` correction keyword the user can specify the type of Coulombic long range correction, which should be applied during the simulation.

Possible options are:

   1. **none** (default) - no long range correction

   2. **reaction-field** - reaction field

   3. **wolf** - Wolf summation

.. _reactionFieldEpsilonKey:

Reaction Field Epsilon
======================

.. admonition:: Key
    :class: tip

    rf_epsilon = {double}

With the ``rf_epsilon`` keyword the user can set the static relative permittivity :math:`\epsilon` used by the reaction field Coulomb correction. The value must be greater than 1.0.

.. Note::

    This keyword has no default value and is therefore mandatory if the :ref:`long_range <longrangeKey>` keyword is set to ``reaction-field``.

Wolf Parameter
==============

.. admonition:: Key
    :class: tip

    wolf_param = {double} Å⁻¹ -> 0.25 Å⁻¹

With the ``wolf_param`` keyword the user can set the damping parameter :math:`\kappa` used by the Wolf summation Coulomb correction. The value must be non-negative and is only used if ``long_range`` is set to ``wolf``.

.. centered:: *default value* = 0.25 Å⁻¹

.. _qmKeys:

*******
QM Keys
*******

.. _qmprogamKey:

QM Program
==========

.. admonition:: Key
    :class: tip

    qm_prog = {string}

With the ``qm_prog`` keyword the external QM engine for any kind of QM MD simulation is chosen.

.. Note::
    This keyword is required for any kind of QM MD simulation!

Possible options are:

   1. **dftbplus** - `DFTB+ <https://dftbplus.org/index.html>`__

   2. **pyscf** - `PySCF <https://pyscf.org/>`__

   3. **turbomole** - `Turbomole <https://www.turbomole.org/>`__

   4. **orca** - `ORCA <https://www.faccts.de/orca/>`__

   5. **mace**  - `MACE-MP <https://arxiv.org/abs/2401.00096>`__ same as using **mace_mp**

   6. **mace_off** - `MACE-OFF23 <https://arxiv.org/abs/2312.15211>`__

   7. **ase-dftbplus** - `DFTB+ <https://wiki.fysik.dtu.dk/ase/ase/calculators/dftb.html#module-ase.calculators.dftb>`__ called by `ASE <https://wiki.fysik.dtu.dk/ase/>`__ 
   
   8. **ase-xtb** - `xTB <https://xtb-docs.readthedocs.io/en/latest/>`__ called by `ASE <https://wiki.fysik.dtu.dk/ase/>`__ 

   9. **fennol**  - `FeNNol <https://doi.org/10.1063/5.0217688>`__

.. Note::
    ``orca``, ``turbomole`` and ``pyscf`` are not periodic, so a QM MD run
    with them cannot use a :ref:`manostat <manostatKey>`. ``pyscf`` becomes
    periodic with :ref:`pyscf_periodic <pyscfPeriodicKey>` = true.

.. _qmscriptKey:

QM Script
=========

.. admonition:: Key
    :class: tip

    qm_script = {file}

With the ``qm_script`` keyword the external executable to run the QM engine and to parse its output is chosen. All possible scripts can be found under `<https://github.com/MolarVerse/PQ/tree/main/src/QM/scripts>`__. The script name should match the selected QM engine and input format.

.. _qmscriptfullpathKey:

QM Script Full Path
===================

.. admonition:: Key
    :class: tip

    qm_script_full_path = {pathFile}

.. attention::
   This keyword can not be used in conjunction with the ``qm_script`` keyword! Furthermore, this keyword needs to be used in combination with any singularity or static build of PQ. For further details regarding the compilation/installation please refer to the :ref:`userG_installation` section.

With the ``qm_script_full_path`` keyword the user can specify the full path to the external executable to run the QM engine and to parse its output. All possible scripts can be found under `<https://github.com/MolarVerse/PQ/tree/main/src/QM/scripts>`__. The script name should match the selected QM engine and input format.

.. _qmlooptimelimitKey:

QM Loop Time Limit
==================

.. admonition:: Key
    :class: tip

    qm_loop_time_limit = {double} s -> 3600 s

With the ``qm_loop_time_limit`` keyword the user can specify the loop time limit in ``s`` of all QM type calculations. If the time limit is reached the calculation will be stopped. Default value is 3600 s (1 hour). Values smaller equal than zero are interpreted as no time limit and the calculation will continue until it is finished.

.. centered:: *default value* = 3600 s

.. _disperstoncorrectionKey:

Dispersion Correction
=====================

.. admonition:: Key
    :class: tip

    dispersion = {bool} -> false

With the ``dispersion`` keyword the user can activate the dispersion correction for the QM calculations - at the moment only enabled for ASE based QM engines.

.. centered:: *default value* = false

.. _removeNetForceKey:

Remove Net Force
=================

.. admonition:: Key
    :class: tip

    remove_net_force = {bool} -> false

With the ``remove_net_force`` keyword the user can request the removal of the net force after reading in forces from the QM program.
Removal is achieved by distributing the net force of the QM atoms evenly across the QM atoms. In QM/MM runs these are the atoms of the
active QM region; MM atoms are not touched.
This can increase momentum conservation when using a QM program with limited numerical precision.

.. centered:: *default value* = false

.. _pyscfPeriodicKey:

PySCF Periodic
==============

.. admonition:: Key
    :class: tip

    pyscf_periodic = {bool} -> false

With ``pyscf_periodic = true`` PySCF runs with the simulation box as its
cell. PQ then reads the stress tensor from PySCF, so a QM MD run can use a
:ref:`manostat <manostatKey>` (NPT). Use it with the bundled script
``pyscf_pbc_dft.py``. The shortest NPT input looks like this:

.. code-block:: text

    jobtype = qm-md; nstep = 10; timestep = 0.5;
    thermostat = berendsen; temp = 298.15;
    manostat = berendsen; pressure = 1.013;
    qm_prog = pyscf; qm_script = pyscf_pbc_dft.py; pyscf_periodic = true;
    start_file = water.rst;

Run it like any other PQ job, in a directory where ``python`` finds PySCF.
Each step writes ``coords.xyz`` with the cell in the comment line, runs the
script and reads ``qm_forces``, ``qm_charges`` and ``stress_tensor``. The
stress and the pressure appear in the usual ``.stress`` and energy output.

To change the method, edit the lines at the top of the script: ``xc``,
``basis``, ``pseudo``, ``charge``, ``spin``, ``kmesh`` and ``ke_cutoff``.
The default is PBE with GTH-DZVP and GTH pseudopotentials at the Gamma point.

Limits:

* PySCF 2.11 or newer is needed. Older versions have no periodic stress and
  the script stops with an error.
* Only GTH basis sets with GTH pseudopotentials and LDA or GGA functionals
  work: no meta-GGA, no hybrid functionals and no DFT+U.
* The cost grows quickly with the number of atoms and the box size. A box
  of a few water molecules takes minutes per step on a desktop CPU, so this
  suits small boxes and short runs.
* Small boxes need more k-points (``kmesh``) for a converged stress.
* The key needs ``qm_prog = pyscf``; QM/MM runs do not support PySCF.

.. centered:: *default value* = false

.. _maceModelKey:

MACE Model
==========

.. admonition:: Key
    :class: tip

    mace_model = {string} -> "medium"

With the ``mace_model`` keyword the user can specify the `MACE <https://github.com/ACEsuit/mace>`_ model for the QM calculations.

Possible options are:

   1.  **small** - small MACE model

   2.  **medium** (default) - medium MACE model

   3.  **large** - large MACE model

   4.  **small-0b** - small MACE-MP-0b model

   5.  **medium-0b** - medium MACE-MP-0b model

   6.  **small-0b2** - small MACE-MP-0b2 model

   7.  **medium-0b2** - medium MACE-MP-0b2 model

   8.  **large-0b2** - large MACE-MP-0b2 model

   9.  **medium-0b3** - medium MACE-MP-0b3 model

   10. **medium-mpa-0** - medium MACE-MPA-0 model

   11. **medium-omat-0** - medium MACE-OMAT-0 model

   12. **custom** - custom MACE model (to be set *via* the :ref:`mace_model_path <maceModelPathKey>` keyword)

.. Note::
    The :ref:`qm_prog <qmprogamKey>` option ``mace-off`` is only compatible with the first three models: "small", "medium" and "large"


.. _maceModelPathKey:

MACE Model Path
===============

.. admonition:: Key
    :class: tip

    mace_model_path = {string}

With the ``mace_model_path`` keyword the user can specify a custom URL corresponding to a `MACE <https://github.com/ACEsuit/mace-foundations?tab=readme-ov-file>`__ model for the QM calculations.

.. Note::
    The ``mace_model_path`` can only be specified if :ref:`mace_model <maceModelKey>` keyword is set to ``custom``.


.. _maceModeKey:

MACE Mode
===============

.. admonition:: Key
    :class: tip

    mace_mode = {string} -> "accurate"

With the ``mace_mode`` keyword the user can select the evaluation mode / kernel backend of the `MACE <https://github.com/ACEsuit/mace>`_ model for the QM calculations.

Possible options are:

   1. **accurate** (default) - the exact e3nn reference implementation

   2. **fast** - cuequivariance-accelerated kernels; substantially faster for MD, but the results are an approximation of (not bit-identical to) the e3nn reference

   3. **ultrafast** - the native `Symmetrix <https://github.com/wcwitt/symmetrix>`_ engine; no Python or ASE during the run, and the fastest mode for MD (see below)

.. Note::
    The ``fast`` mode requires ``cuequivariance``, ``cuequivariance-torch`` and the matching CUDA ops package ``cuequivariance-ops-torch-cuXX``, where ``XX`` is the CUDA major your ``torch`` was built against (e.g. ``cu13`` for a CUDA-13 ``torch`` build). The ops package is **not** pulled in automatically by ``cuequivariance-torch`` -- install it explicitly, e.g. ``pip install cuequivariance-ops-torch-cu13``. Use ``accurate`` for the exact e3nn reference.

.. centered:: *default value* = "accurate"

**Run MACE in ultrafast mode**

Add ``mace_mode = ultrafast`` to your MACE input and run PQ as usual, for example:

.. code-block:: text

    qm_prog             = mace_mp;
    mace_model          = medium-mpa-0;
    mace_mode           = ultrafast;
    floating_point_type = float;

Every PQ build with MACE support has this mode. It runs on the GPU if CUDA was installed when PQ was built, else on the CPU. On the first run, PQ converts the model for the elements of your system with the Python packages of ``mace_mode = accurate`` (``mace-torch``). This takes up to a minute and keeps 0.1-1 GB per model in ``~/.cache/pq/symmetrix``; later runs start at once. The log file shows ``Evaluation mode: ULTRAFAST``. Use :ref:`floating_point_type <floatingpointtypeKey>` ``= float``: on consumer GPUs (for example an RTX 3080 Ti) it is about 10 times faster than the default ``double``, and in our tests the forces were as close to the original MACE model as with ``double``.

A custom model works the same way (``mace_model = custom`` and the model file in ``mace_model_path``). A ``.json`` file from Symmetrix's ``symmetrix_extract_mace`` is used as it is.

.. Note::
    The ultrafast mode runs all :ref:`mace_model <maceModelKey>` models of MACE-MP and MACE-OFF, and MACE-ANI-CC as a custom model. A model you trained or fine-tuned runs if it has the size of one of these; otherwise PQ stops at the first step and lists the sizes Symmetrix supports. It does not support :ref:`dispersion <disperstoncorrectionKey>`. :ref:`qm_loop_time_limit <qmlooptimelimitKey>` is not applied, because PQ cannot stop a running native evaluation. The run stops with an error if two atoms come closer than 0.5 Å, the shortest distance the conversion covers.


.. _maceNeighborSkinKey:

MACE Neighbor Skin
==================

.. admonition:: Key
    :class: tip

    mace_neighbor_skin = {double} Å -> 1.0 Å

With the ``mace_neighbor_skin`` keyword the user can set the skin of the neighbor list for ``mace_mode = ultrafast``. Symmetrix builds the neighbor list again when an atom has moved by more than half of the skin. A larger skin means fewer rebuilds, but more neighbor pairs in every step. The results do not depend on the skin, only the speed.

.. Note::
    The ``mace_neighbor_skin`` keyword can only be used with ``mace_mode = ultrafast``.

.. centered:: *default value* = 1.0 Å


.. _xtbMethodKey:

ASE-xTB Method
===============

.. admonition:: Key
    :class: tip

    xtb-method = {string} -> "GFN2-xTB"

With the ``xtb-method`` keyword the user can specify the xTB method of the ``ase-xtb`` approach for the extended tight-binding calculation.

Possible options are:

    1. **GFN1-xTB** - GFN1-xTB parametrization

    2. **GFN2-xTB** (default) - GFN2-xTB parametrization

    3. **IPEA1-xTB** - IPEA-xTB parametrization

.. _slakosTypeKey:

ASE-DFTB+ Approach
==================

.. admonition:: Key
    :class: tip

    slakos = {string}

With the ``slakos`` keyword the user can specify the type of the ``ase-dftbplus`` approach for DFTB+ calculations.
It is required when ``qm_prog = ase-dftbplus``.

Possible options are:

    1. **3ob** - 3ob parameters

    2. **matsci** - matsci parameters

    3. **custom** - custom parameters (see :ref:`slakosPathKey`)

.. _slakosPathKey:

Slater-Koster Path
==================

.. admonition:: Key
    :class: tip

    slakos_path = {pathFile}

With the ``slakos_path`` keyword the user can specify the path to the Slater-Koster files for ASE DFTB+ calculations. Is only compatible, but mandatory if the ``slakos`` keyword is set to **custom**.

.. _thirdOrderKey:

Third-Order
===========

.. admonition:: Key
    :class: tip

    third_order = {bool} -> false

With the ``third_order`` keyword the user can activate the 3rd order DFTB expansion according to `Grimme et al. <https://pubs.acs.org/doi/10.1021/ct100684s>`__ for ASE DFTB+ calculations. Is automatically set to ``true`` if the ``slakos`` keyword is set to **3ob**.

.. centered:: *default value* = false

.. _hubbardDerivKey:

Hubbard Derivatives
===================

.. admonition:: Key
    :class: tip

    hubbard_derivs = {dict}

If the Slater-Koster parameters are of DFTB3 type, the Hubbard derivatives can be set with the ``hubbard_derivs`` keyword. The Hubbard derivatives are given as a dictionary with the chemical element as key and the Hubbard derivative as value. Standard Hubbard derivatives for ``slakos`` **3ob** are preset according to `dftb.org <https://github.com/dftbparams/3ob>`__ and can be overwritten by the user.

.. admonition:: Example
    :class: code

    hubbard_derivs = C: 0.1, H: 0.2, O: 0.3;

.. _fennolModelPathKey:

FeNNol Model Path
=================

.. admonition:: Key
    :class: tip

    fennol_model_path = {string}

With the ``fennol_model_path`` keyword the path to the FeNNol model to be used can be specified.

.. Note::
    The ``fennol_model_path`` keyword is mandatory when the :ref:`qm_prog <qmprogamKey>` keyword is set to ``fennol``.

.. _gpuPreprocessingKey:

GPU Pre-processing
==================

.. admonition:: Key
    :class: tip

    gpu_preprocessing = {bool} -> true

With the ``gpu_preprocessing`` keyword the user can activate/deactivate the GPU preprocessing step of the FeNNol QM runner.

.. centered:: *default value* = true

.. _ringpolymermdKeys:

********************
Ring Polymer MD Keys
********************

.. _rpmdnreplicaKey:

RPMD n replica
==============

.. admonition:: Key
    :class: tip

    rpmd_n_replica = {uint+}

With the ``rpmd_n_replica`` keyword the number of beads for a ring polymer MD simulation is controlled.

.. Note::
    This keyword is required for any kind of ring polymer MD simulation!

.. _HybridCalculationKeys:

************************
Hybrid Calculation Keys
************************

.. _innerRegionCenterKey:

Inner Region Center
====================

.. admonition:: Key
    :class: tip

    inner_region_center = {selection} -> 0

With the ``inner_region_center`` keyword the user can specify the center of the inner region.
The default selection is the first atom of the system (*i.e.* 0).
For more information about the selection grammar see the `selectionType`_ section.
The ``inner_region_center`` if more than one atom is selected will be by default the center of mass of the selected atoms.

.. centered:: *default value* = 0

.. _forcedCoreListKey:

Forced Core List
=================

.. admonition:: Key
    :class: tip

    forced_core_list = {molecule indices}

With the ``forced_core_list`` keyword the user can specify a list of molecules which will always be part of the ``CORE`` region of the hybrid system.
The molecules are given by their indices starting from 0, as a list and/or ranges, e.g. ``0, 2-4``. The selection grammar is not supported, because it selects atoms.
By default, no molecules are selected.

.. _forcedLayerListKey:

Forced Layer List
=================

.. admonition:: Key
    :class: tip

    forced_layer_list = {molecule indices}

With the ``forced_layer_list`` keyword the user can specify a list of molecules which will always be part of the ``LAYER`` region of the hybrid system.
The molecules are given by their indices starting from 0, as a list and/or ranges, e.g. ``0, 2-4``. The selection grammar is not supported, because it selects atoms.
By default, no molecules are selected.

.. _forcedOuterListKey:

Forced Outer List
==================

.. admonition:: Key
    :class: tip

    forced_outer_list = {molecule indices}

With the ``forced_outer_list`` keyword the user can specify a list of molecules which will always be treated with the method chosen for the outer region of the hybrid system.
The molecules are given by their indices starting from 0, as a list and/or ranges, e.g. ``0, 2-4``. The selection grammar is not supported, because it selects atoms.
By default, no molecules are selected.

.. _qmChargesKey:

QM Charges
==========

.. admonition:: Key
    :class: tip

    qm_charges = {string} -> "qm"

With the ``qm_charges`` keyword the user can specify the charge model for the QM atoms.

Possible options are:

   1. **qm** (default) - charges of the QM atoms are taken from the QM calculation

   2. **mm** - charges of the QM atoms are taken from the total charge of the associated moltype specified in the :ref:`moldescriptorFile` setup file

.. _smoothingMethodKey:

Smoothing Method
=================
.. admonition:: Key
    :class: tip

    smoothing_method = {string} -> "hotspot"

With the ``smoothing_method`` keyword the user can specify the smoothing method for the hybrid calculation.

Possible options are:

   1. **hotspot** (default) - all molecules in the smoothing region are treated as QM molecules and their contribution is weighted according to their position in the smoothing region

   2. **exact** - all possible combinations of QM and MM treatment of the molecules in the smoothing region are calculated and weighted according to a global smoothing factor --- Computational cost: O(2\ :sup:`n`) where n = number of smoothing molecules

.. _coreRadiusKey:

Core Radius
===========

.. admonition:: Key
    :class: tip

    core_radius = {double} Å -> 0.0 Å

With the ``core_radius`` keyword the user can specify the core radius in Å around the center of the inner region in hybrid type calculations.
The default value is 0.0 Å, which means that the core radius is not set and only :ref:`forced_core_list <forcedCoreListKey>` molecules are part of the ``CORE`` region.

.. centered:: *default value* = 0.0 Å

.. _layerRadiusKey:

Layer Radius
============

.. admonition:: Key
    :class: tip

    layer_radius = {double} Å -> 0.0 Å

With the ``layer_radius`` keyword the user can specify the layer radius in Å measured from the ``inner_region_center``.
The default value is 0.0 Å, which means that no special hybrid method treatment is applied.

.. centered:: *default value* = 0.0 Å

.. _smoothingRegionThicknessKey:

Smoothing Region Thickness
===========================

.. admonition:: Key
    :class: tip

    smoothing_region_thickness = {double} Å -> 0.0 Å

With the ``smoothing_region_thickness`` keyword the user can specify the thickness of the smoothing region in Å.
The default value is 0.0 Å, which means that no smoothing is applied.

.. centered:: *default value* = 0.0 Å

.. _pointChargeThicknessKey:

Point Charge Thickness
======================

.. admonition:: Key
    :class: tip

    point_charge_thickness = {double} Å -> 0.0 Å

With the ``point_charge_thickness`` keyword the user can specify the distance from the :ref:`layer_radius <layerRadiusKey>` up to which point charges are included in Å.
The default value is 0.0 Å, which means that no point charges are included.

.. centered:: *default value* = 0.0 Å


.. image:: hybrid_zones.png
    :width: 600
    :align: center
    :alt: graphical representation of the different hybrid zones and the associated keywords


.. _celllistKeys:

**************
Cell List Keys
**************

.. _celllistKey:

Cell List
=========

.. admonition:: Key
    :class: tip

    cell-list = {string} -> "off"

With the ``cell-list`` the user can activate a cell-list approach to calculate the pair-interactions in MM-MD simulations (no effect in pure QM-MD type simulations).

Possible options are:

   1. **off** (default) - brute force routine

   2. **on** - cell list approach is applied

.. _cellnumberKey:

Cell Number
===========

.. admonition:: Key
    :class: tip

    cell-number = {uint+} -> 7

With the ``cell-number`` keyword the user can set the number of cells in each direction in which the simulation box will be split up (*e.g.* cell-number = 7 -> total cells = 7x7x7)

.. centered:: *default value* = 7

.. _optimizationKeys:

*****************
Optimization Keys
*****************

In order to perform a geometry optimization one of the optimizer :ref:`Jobtypes <jobtype>` has to be chosen.

.. _optimizerKey:

Optimizer
=========

.. admonition:: Key
    :class: tip

    optimizer = {string}

This keyword is mandatory for any kind of geometry optimization. The user has to specify the optimizer which should be used for the optimization.

Possible options are:

   1. **steepest-descent** - steepest descent optimizer

   2. **ADAM** - ADAM optimizer

.. _learningratestrategyKey:

Learning Rate Strategy
======================

.. admonition:: Key
    :class: tip

    learning-rate-strategy = {string} -> "exponential-decay"

With the ``learning-rate-strategy`` keyword the user can specify the learning rate strategy for all kind of optimization jobs.

Possible options are:

   1. **exponential-decay** (default) - exponential decay of the learning rate

   2. **constant** - constant learning rate

   3. **constant-decay** - constant decay of the learning rate

.. _initiallearningrateKey:

Initial Learning Rate
=====================

.. admonition:: Key
    :class: tip

    initial-learning-rate = {double} -> 0.0001

With the ``initial-learning-rate`` keyword the user can specify the initial learning rate for all kind of optimization jobs.

.. centered:: *default value* = 0.0001

.. _learningratedecayKey:

Learning Rate Decay
===================

.. admonition:: Key
    :class: tip

    learning-rate-decay = {double} -> 1.0

With the ``learning-rate-decay`` keyword the user can specify the decay speed of the learning rate. Its meaning depends on the strategy. For ``exponential-decay`` the learning rate after step *n* is the initial learning rate times exp(-decay · *n* / ``nstep``), so the default of 1.0 lowers it by a factor of e over the run. For ``constant-decay`` the value is subtracted from the learning rate at every update; it has no default there and must be set.

.. _learningrateupdatefreqKey:

Learning Rate Update Frequency
==============================

.. admonition:: Key
    :class: tip

    learning-rate-update-freq = {uint+} -> 1

With the ``learning-rate-update-freq`` keyword the user can specify after how many optimization steps the learning rate is updated. It is used by the **constant-decay** strategy; the **exponential-decay** strategy recalculates the learning rate in every step and the **constant** strategy never changes it.

.. centered:: *default value* = 1

.. _minlearningrateKey:

Minimum Learning Rate
=====================

.. admonition:: Key
    :class: tip

    min-learning-rate = {double} -> 1e-15

With the ``min-learning-rate`` keyword the user can specify the lowest value the learning rate may take. If a strategy would go below it, the learning rate is set to this value and a warning is written. The value has to be greater than zero and smaller than :ref:`max-learning-rate <maxlearningrateKey>`, if that is set.

.. centered:: *default value* = 1e-15

.. _maxlearningrateKey:

Maximum Learning Rate
=====================

.. admonition:: Key
    :class: tip

    max-learning-rate = {double}

With the ``max-learning-rate`` keyword the user can specify the highest value the learning rate may take. If a strategy would go above it, the learning rate is set to this value and a warning is written. The value has to be greater than zero and greater than :ref:`min-learning-rate <minlearningrateKey>`. If the keyword is not set, the learning rate has no upper limit.

.. _convergenceKeys:

****************
Convergence Keys
****************

.. _energyconvergencestrategyKey:

Energy Convergence Strategy
===========================

In general the convergence of the geometry optimization is checked by assuring that the absolute **and** relative energy difference between two consecutive steps is smaller than a certain threshold. The user can choose between different strategies to change this behavior.

.. admonition:: Key
    :class: tip

    energy-conv-strategy = {string} -> "rigorous"

With the ``energy-conv-strategy`` keyword the user can specify the energy convergence strategy for all kind of optimization jobs.

Possible options are:

   1. **rigorous** (default) - both absolute and relative energy difference have to be smaller than the threshold

   2. **loose** - only one of the two energy differences has to be smaller than the threshold

   3. **relative** - only the relative energy difference has to be smaller than the threshold

   4. **absolute** - only the absolute energy difference has to be smaller than the threshold

.. _energyconvergencecheckKey:

Enable/Disable Energy Convergence Check
=======================================

.. admonition:: Key
    :class: tip

    use-energy-conv = {bool} -> true

With the ``use-energy-conv`` keyword the user can enable or disable the energy convergence check for all kind of optimization jobs.

.. centered:: *default value* = true

.. _maxforceconvergencecheckKey:

Enable/Disable MAX Force Convergence Check
==========================================

.. admonition:: Key
    :class: tip

    use-max-force-conv = {bool} -> true

With the ``use-max-force-conv`` keyword the user can enable or disable the maximum force convergence check for all kind of optimization jobs.

.. centered:: *default value* = true

.. _rmsforceconvergencecheckKey:

Enable/Disable RMS Force Convergence Check
==========================================

.. admonition:: Key
    :class: tip

    use-rms-force-conv = {bool} -> true

With the ``use-rms-force-conv`` keyword the user can enable or disable the root mean square force convergence check for all kind of optimization jobs.

.. centered:: *default value* = true

.. _relativeenergyconvergencethresholdKey:

Relative Energy Convergence Threshold
=====================================

.. admonition:: Key
    :class: tip

    rel-energy-conv = {double} -> 1e-6

With the ``rel-energy-conv`` keyword the user can specify the relative energy convergence threshold for all kind of optimization jobs. This keyword overrides the ``energy-conv`` keyword.

.. centered:: *default value* = 1e-6

.. _absoluteenergyconvergencethresholdKey:

Absolute Energy Convergence Threshold
=====================================

.. admonition:: Key
    :class: tip

    abs-energy-conv = {double} -> 1e-6

With the ``abs-energy-conv`` keyword the user can specify the absolute energy convergence threshold for all kind of optimization jobs. This keyword overrides the ``energy-conv`` keyword.

.. centered:: *default value* = 1e-6

.. _maxforceconvergencethresholdKey:

Maximum Force Convergence Threshold
===================================

.. admonition:: Key
    :class: tip

    max-force-conv = {double} -> 1e-6

With the ``max-force-conv`` keyword the user can specify the maximum force convergence threshold for all kind of optimization jobs. This keyword overrides the ``force-conv`` keyword.

.. centered:: *default value* = 1e-6

.. _rmsforceconvergencethresholdKey:

RMS Force Convergence Threshold
===============================

.. admonition:: Key
    :class: tip

    rms-force-conv = {double} -> 1e-6

With the ``rms-force-conv`` keyword the user can specify the root mean square force convergence threshold for all kind of optimization jobs. This keyword overrides the ``force-conv`` keyword.

.. centered:: *default value* = 1e-6

.. _hessianKeys:

************
Hessian Keys
************

The Hessian keys configure ``mm-hessian`` runs. The generated Hessian can be analyzed with the PQAnalysis ``vibrations`` input-file command.

.. _hessianfilekey:

Hessian File
============

.. admonition:: Key
    :class: tip

    hessian_file = {file} -> "default.hessian"

The ``hessian_file`` keyword sets the plain text matrix output file for the Cartesian Hessian.

.. centered:: *default value* = "default.hessian"

.. _hessianinfofilekey:

Hessian Info File
=================

.. admonition:: Key
    :class: tip

    hessian_info_file = {file} -> "default.hessian.info"

The ``hessian_info_file`` keyword sets the metadata output file for the Hessian run. The file records the Hessian builder, displacement, unit, sign convention, matrix dimensions and whether the geometry was optimized before the Hessian was calculated.

.. centered:: *default value* = "default.hessian.info"

.. _hessiandisplacementkey:

Hessian Displacement
====================

.. admonition:: Key
    :class: tip

    hessian_displacement = {double} -> 1.0e-3

The ``hessian_displacement`` keyword sets the Cartesian displacement used by finite-difference Hessian builders. The value must be greater than zero.

.. centered:: *default value* = 1.0e-3

.. _optimizebeforehessiankey:

Optimize Before Hessian
=======================

.. admonition:: Key
    :class: tip

    optimize_before_hessian = {bool} -> true

The ``optimize_before_hessian`` keyword controls whether ``mm-hessian`` first performs a geometry optimization using the normal :ref:`optimizationKeys` and :ref:`convergenceKeys`. The default is ``true`` because vibrational frequencies are meaningful at stationary points. Set it to ``false`` for a Hessian at the input geometry, for example when the geometry was optimized in a previous run or by an external program.

.. centered:: *default value* = true

.. _hessianbuilderkey:

Hessian Builder
===============

.. admonition:: Key
    :class: tip

    hessian_builder = {string} -> "central"

The ``hessian_builder`` keyword selects how the Hessian is generated.

Possible options are:

   1. **central** (default) - central finite differences of forces

   2. **forward** - forward finite differences of forces

   3. **five-point** - five-point finite differences of forces

   4. **analytic** - analytic Hessian evaluator hook, available only for evaluators that implement it

.. centered:: *default value* = "central"
