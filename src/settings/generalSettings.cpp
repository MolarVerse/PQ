/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#include "generalSettings.hpp"

#include <string>
#include <utility>

#include "enums/integrator.hpp"
#include "enums/jobType.hpp"
#include "exceptions.hpp"
#include "referenceSettings.hpp"

/**
 * @brief Finalize the general settings by validating and setting dependent
 * options
 *
 * @param referenceSettings Reference settings to update based on the integrator
 * type
 *
 * @throws exc::InputFileException if required settings are not properly
 * specified
 */
void GeneralSettings::finalize(ReferenceSettings &referenceSettings)
{
    if (!_jobType.isSetBySomeone())
        throw exc::InputFileException(
            "JobType must be specified in the input file."
        );

    const auto jobType = _jobType.get();
    const auto isMDJob = isMDJobType(jobType);

    if (!isMDJob)
    {
        if (_integrator.isSetByUser())
            throw exc::InputFileException(
                "Integrator type should not be specified for non-MD job types."
            );

        _integrator.setBySystem(IntegratorType::NONE);
    }
    else
    {
        switch (_integrator.get())
        {
            case IntegratorType::VELOCITY_VERLET:
                referenceSettings.addReferenceFile(
                    ReferenceFiles::VELOCITY_VERLET_FILE
                );
                break;
            case IntegratorType::NONE:
                throw exc::InputFileException(
                    "Integrator type 'NONE' is not allowed for MD job types."
                );
        }
    }

    if (_cvsActivated.get() && (!isMDJob || isRingPolymerMDActivated(jobType)))
    {
        throw exc::InputFileException(
            "Enhanced sampling can only be used with MD job types and not "
            "with ring polymer MD."
        );
    }
}

/**
 * @brief get the floating point string representation used in pybind11
 * bindings
 *
 */
std::string GeneralSettings::getFloatingPointPybindString() const
{
    switch (_floatingPointType.get())
    {
        case FPType::FLOAT: return "float32";
        case FPType::DOUBLE: return "float64";
    }

    std::unreachable();
}

/**
 * @brief Returns true if the cell list is activated
 *
 * @return true/false
 *
 */
bool GeneralSettings::isCellListActivated() const
{
    return _isCellListActivated.get();
}

/**
 * @brief Returns true if the intra non-bonded interactions are activated
 *
 * @return true/false
 *
 */
bool GeneralSettings::isIntraNonBondedActivated() const
{
    return _isIntraNonBondedActivated.get();
}

/*****************************
 *                           *
 * standard activate methods *
 *                           *
 *****************************/

/**
 * @brief activate cell list
 *
 */
void GeneralSettings::activateCellListByUser()
{
    _isCellListActivated.setByUser(true);
}

/**
 * @brief deactivate cell list
 *
 */
void GeneralSettings::deactivateCellListByUser()
{
    _isCellListActivated.setByUser(false);
}

/**
 * @brief activate intra non-bonded interactions
 *
 */
void GeneralSettings::activateIntraNonBondedByUser()
{
    _isIntraNonBondedActivated.setByUser(true);
}

/**
 * @brief deactivate intra non-bonded interactions
 *
 */
void GeneralSettings::deactivateIntraNonBondedByUser()
{
    _isIntraNonBondedActivated.setByUser(false);
}
