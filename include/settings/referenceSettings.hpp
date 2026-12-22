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

#ifndef SETTINGS__REFERENCE_SETTINGS_HPP
#define SETTINGS__REFERENCE_SETTINGS_HPP

#include <mstd/utils.hpp>
#include <mstd/utils/members.hpp>
#include <string>
#include <unordered_set>

/**
 * @brief Class to manage reference and BibTeX file settings.
 */
class ReferenceSettings
{
   private:
    std::unordered_set<std::string> _referenceFileNames;
    std::unordered_set<std::string> _bibtexFileNames;

   public:
    void addReferenceFile(const std::string& referenceFileName);

    CONST_GETTER(_referenceFileNames)
    CONST_GETTER(_bibtexFileNames)
};

struct ReferenceFiles
{
    // PQ Software
    static constexpr auto* PQ_FILE = "pq.ref";

    // Time Integrators
    static constexpr auto* VELOCITY_VERLET_FILE = "velocity_verlet.ref";

    // Thermostats and Manostats
    static constexpr auto* BERENDSEN_FILE          = "berendsen.ref";
    static constexpr auto* VELOCITY_RESCALING_FILE = "velocity_rescaling.ref";
    static constexpr auto* NOSE_HOOVER_CHAIN_FILE  = "nose_hoover_chain.ref";
    static constexpr auto* LANGEVIN_FILE           = "langevin.ref";
    static constexpr auto* STOCHASTIC_RESCALING_FILE =
        "stochastic_rescaling.ref";

    // QM Programs
    static constexpr auto* DFTBPLUS_FILE  = "dftbplus.ref";
    static constexpr auto* THREEOB_FILE   = "3ob.ref";
    static constexpr auto* MATSCI_FILE    = "matsci.ref";
    static constexpr auto* GFN1_FILE      = "gfn1.ref";
    static constexpr auto* GFN2_FILE      = "gfn2.ref";
    static constexpr auto* IPEA1_FILE     = "ipea1.ref";
    static constexpr auto* PYSCF_FILE     = "pyscf.ref";
    static constexpr auto* ORCA_FILE      = "orca.ref";
    static constexpr auto* CP2K_FILE      = "cp2k.ref";
    static constexpr auto* TURBOMOLE_FILE = "turbomole.ref";
    static constexpr auto* MACEMP_FILE    = "macemp.ref";
    static constexpr auto* MACEOFF_FILE   = "maceoff.ref";
    static constexpr auto* FENNOL_FILE    = "fennol.ref";

    // Constraint Dynamics
    static constexpr auto* RATTLE_FILE = "rattle.ref";

    // Water Models
    static constexpr auto* SPC_FILE       = "water_model_spc.ref";
    static constexpr auto* SPC_E_FILE     = "water_model_spce.ref";
    static constexpr auto* SPC_FW_FILE    = "water_model_spcfw.ref";
    static constexpr auto* QSPC_FW_FILE   = "water_model_qspcfw.ref";
    static constexpr auto* SPC_DC_FILE    = "water_model_spcdc.ref";
    static constexpr auto* H2O_DC_FILE    = "water_model_h2odc.ref";
    static constexpr auto* TIP3P_FILE     = "water_model_tip3p.ref";
    static constexpr auto* OPC3_FILE      = "water_model_opc3.ref";
    static constexpr auto* SPC_MTR_FILE   = "water_model_spcmtr.ref";
    static constexpr auto* TIP3P_MTR_FILE = "water_model_tip3pmtr.ref";
};

#endif   // SETTINGS__REFERENCE_SETTINGS_HPP
