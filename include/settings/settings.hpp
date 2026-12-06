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

#ifndef SETTINGS__SETTINGS_HPP
#define SETTINGS__SETTINGS_HPP

#include "constraintSettings.hpp"
#include "convergenceSettings.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "hessianSettings.hpp"
#include "hybridSettings.hpp"
#include "manostatSettings.hpp"
#include "optimizerSettings.hpp"
#include "outputFileSettings.hpp"
#include "potentialSettings.hpp"
#include "qmSettings.hpp"
#include "referenceSettings.hpp"
#include "resetKineticsSettings.hpp"
#include "ringPolymerSettings.hpp"
#include "simulationBoxSettings.hpp"
#include "thermostatSettings.hpp"
#include "timingsSettings.hpp"
#include "unitSettings.hpp"
#include "waterModelSettings.hpp"

/**
 * @brief Settings class that holds various simulation settings
 */
struct Settings
{
    GeneralSettings generalSettings;
    TimingsSettings timings;

    ResetKineticsSettings resetKinetics;
    KineticsSettings      kinetics;
    ThermostatSettings    thermostatSettings;

    SimulationBoxSettings simulationBoxSettings;
    HessianSettings       hessianSettings;
    RingPolymerSettings   ringPolymerSettings;
    OptimizerSettings     optimizerSettings;
    ConstraintSettings    constraintSettings;
    ConvSettings          convSettings;
    WaterModelSettings    waterModelSettings;
    ForceFieldSettings    forceFieldSettings;
    ManostatSettings      manostatSettings;
    OutputFileSettings    outputFiles;
    FileSettings          fileSettings;
    ReferenceSettings     referenceSettings;
    QMSettings            qmSettings;
    MaceSettings          maceSettings;
    FennolSettings        fennolSettings;
    DftbSettings          dftbSettings;
    XtbSettings           xtbSettings;
    NoseHooverSettings    noseHooverSettings;
    ExternalQMSettings    externalQMSettings;
    HybridSettings        hybridSettings;

    PotentialSettings potentialSettings;

    UnitSettings unitSettings;

    void finalize();
    void validate() const;
};

#endif   // SETTINGS__SETTINGS_HPP
