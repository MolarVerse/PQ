#include "unitSettings.hpp"

/**
 * @brief Get the output units for the simulation
 *
 * This function returns the output units for the simulation, taking into
 * account whether the user has explicitly set the units. If the user has
 * not set the units, the default PQ output units are returned.
 *
 * @return OutputUnits The output units to be used for the simulation
 */
OutputUnits UnitSettings::getPQOutputUnits() const
{
    return (_outputUnits.isSetByUser()) ? _outputUnits.get() : _pqOutputUnits;
}

/**
 * @brief Get the ASE output units for the simulation
 *
 * This function returns the ASE output units for the simulation, taking into
 * account whether the user has explicitly set the units. If the user has
 * not set the units, the default ASE output units are returned.
 *
 * @return OutputUnits The ASE output units to be used for the simulation
 */
OutputUnits UnitSettings::getAseOutputUnits() const
{
    return (_outputUnits.isSetByUser()) ? _outputUnits.get() : _aseOutputUnits;
}

/**
 * @brief Get the H5MD output units for the simulation
 *
 * This function returns the H5MD output units for the simulation, taking into
 * account whether the user has explicitly set the units. If the user has
 * not set the units, the default H5MD output units are returned.
 *
 * @return OutputUnits The H5MD output units to be used for the simulation
 */
OutputUnits UnitSettings::getH5MDOutputUnits() const
{
    return (_outputUnits.isSetByUser()) ? _outputUnits.get() : _h5MDOutputUnits;
}
