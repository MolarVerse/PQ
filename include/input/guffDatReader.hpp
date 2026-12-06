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

#ifndef INPUT__GUFF_DAT_READER_HPP
#define INPUT__GUFF_DAT_READER_HPP

#include <cstddef>
#include <mstd/utils/members.hpp>
#include <string>
#include <vector>

#include "defaults.hpp"
#include "enums/potential.hpp"
#include "strongTypes.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace pot
{
    class GuffNonCoulomb;   // forward declaration
}   // namespace pot

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

struct Settings;

namespace input::guffdat
{
    void readGuffDat(
        const Settings        &settings,
        molsys::SimulationBox &simulationBox,
        pot::GuffNonCoulomb   &guffNonCoulomb,
        out::LogOutput        &logOutput
    );
    [[nodiscard]] bool isNeeded(const Settings &settings);

    /**
     * @class GuffDatReader
     *
     * @brief reads the guff.dat file
     *
     */
    class GuffDatReader
    {
       private:
        size_t      _lineNumber = 1;
        std::string _fileName   = defaults::GUFF_FILE_DEFAULT;

        std::vector<std::vector<std::vector<std::vector<EnergyLengthPerMol>>>>
            _guffCoulombCoeffs;
        std::vector<std::vector<std::vector<std::vector<bool>>>> _isGuffPairSet;

       public:
        explicit GuffDatReader(std::string fileName);

        void setupGuffMaps(
            const molsys::SimulationBox &simulationBox,
            pot::GuffNonCoulomb         &guffNonCoulomb
        );
        void parseLine(
            const std::vector<std::string> &lineCommands,
            const molsys::SimulationBox    &simulationBox,
            const Distance                 &nonCoulombicCutoff,
            pot::GuffNonCoulomb            &guffNonCoulomb,
            NonCoulombType                  nonCoulombType,
            bool                            isInterWaterModelSet
        );
        void read(
            const molsys::SimulationBox &simulationBox,
            const Distance              &nonCoulombicCutoff,
            pot::GuffNonCoulomb         &guffNonCoulomb,
            NonCoulombType               nonCoulombType,
            bool                         isInterWaterModelSet
        );
        void postProcessSetup(
            molsys::SimulationBox &simulationBox,
            bool                   isInterWaterModelSet
        );
        void calculatePartialCharges(molsys::SimulationBox &simulationBox);
        void checkPartialCharges(
            const molsys::SimulationBox &simulationBox,
            bool                         isInterWaterModelSet
        );
        void checkNecessaryGuffPairs(
            const molsys::SimulationBox &simulationBox,
            bool                         isInterWaterModelSet
        );
        static bool bothMoltypesAreWaterType(
            MolType                      molType1,
            MolType                      molType2,
            const molsys::SimulationBox &simulationBox,
            bool                         isInterWaterModelSet
        );
        static void addNonCoulombPair(
            MolType                    molType1,
            MolType                    molType2,
            AtomType                   atomType1,
            AtomType                   atomType2,
            const std::vector<double> &coefficients,
            const Distance            &rncCutoff,
            pot::GuffNonCoulomb       &guffNonCoulomb,
            NonCoulombType             nonCoulombType
        );
        static void addLennardJonesPair(
            MolType                    molType1,
            MolType                    molType2,
            AtomType                   atomType1,
            AtomType                   atomType2,
            const std::vector<double> &coefficients,
            const Distance            &rncCutoff,
            pot::GuffNonCoulomb       &guffNonCoulomb
        );
        static void addBuckinghamPair(
            MolType                    molType1,
            MolType                    molType2,
            AtomType                   atomType1,
            AtomType                   atomType2,
            const std::vector<double> &coefficients,
            const Distance            &rncCutoff,
            pot::GuffNonCoulomb       &guffNonCoulomb
        );
        static void addMorsePair(
            MolType                    molType1,
            MolType                    molType2,
            AtomType                   atomType1,
            AtomType                   atomType2,
            const std::vector<double> &coefficients,
            const Distance            &rncCutoff,
            pot::GuffNonCoulomb       &guffNonCoulomb
        );
        static void addGuffPair(
            MolType  molType1,
            MolType  molType2,
            AtomType atomType1,
            AtomType atomType2,
            const std::array<double, defaults::NUM_GUFF_COEFFICIENTS>
                                &coefficients,
            const Distance      &rncCutoff,
            pot::GuffNonCoulomb &guffNonCoulomb
        );

        /********************
         * standard setters *
         ********************/

        void setGuffCoulombCoefficients(
            MolType                   molType1,
            MolType                   molType2,
            AtomType                  atomType1,
            AtomType                  atomType2,
            const EnergyLengthPerMol &coefficient
        );
        void setIsGuffPairSet(
            MolType  molType1,
            MolType  molType2,
            AtomType atomType1,
            AtomType atomType2,
            bool     isSet
        );

        /********************
         * standard getters *
         ********************/

        [[nodiscard]]
        std::vector<std::vector<std::vector<
            std::vector<EnergyLengthPerMol>>>> &getGuffCoulombCoefficients();
        [[nodiscard]]
        std::vector<
            std::vector<std::vector<std::vector<bool>>>> &getIsGuffPairSet();
    };

}   // namespace input::guffdat

#endif   // INPUT__GUFF_DAT_READER_HPP
