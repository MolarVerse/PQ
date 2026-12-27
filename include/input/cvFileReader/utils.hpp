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

#ifndef INPUT__CV_FILE_READER__UTILS_HPP
#define INPUT__CV_FILE_READER__UTILS_HPP

#include <mstd/enum.hpp>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "enums/cv.hpp"
#include "setting.hpp"
#include "strongTypes.hpp"

namespace input::cv
{

#define CV_SECTION_KEYS(X) X(Atoms) X(MassWeighted) X(CVS)

    MSTD_ENUM(CVSectionKey, std::uint8_t, CV_SECTION_KEYS);

    /**
     * @brief Raw specification for a collective variable (CV)
     *
     * This structure defines the properties of a CV before it is resolved
     * into a concrete type. It includes the CV label, the line number in the
     * input file, the atoms involved, whether it is mass-weighted, and any
     * dependent CVs.
     */
    struct RawCVSpec
    {
        CVLabel                                        label;
        CVType                                         type;
        size_t                                         lineNumber;
        Setting<std::vector<GlobalAtomIndex>, "atoms"> atoms;
        Setting<bool, "massWeighted">                  massWeighted;
        Setting<std::vector<CVLabel>, "dependentCVs">  dependentCVs;
    };

    /**
     * @brief Raw specification for a harmonic bias
     *
     * This structure defines the properties of a harmonic bias before it is
     * resolved into a concrete type. It includes the collective variable it
     * acts on, the target value, and the force constant.
     */
    struct RawHarmonicSpec
    {
        CVLabel cv;
        double  target;
        double  k;
        size_t  lineNumber;
    };

    using RawBiasSpec = std::variant<RawHarmonicSpec>;

    /**
     * @brief Manager for raw bias specifications
     *
     * This class provides functionality to store and retrieve raw bias
     * specifications before they are resolved into concrete types.
     */
    class RawBiasSpecManager
    {
       private:
        std::vector<RawBiasSpec> _specs;

       public:
        void add(const RawBiasSpec &spec);

        [[nodiscard]]
        const std::vector<RawBiasSpec> &getSpecs() const;
    };

    /**
     * @brief Manager for raw collective variable (CV) specifications
     *
     * This class provides functionality to store and retrieve raw CV
     * specifications before they are resolved into concrete types.
     */
    class RawCVSpecManager
    {
       private:
        std::vector<RawCVSpec> _cvs;

       public:
        void add(const RawCVSpec &cv);

        [[nodiscard]]
        const std::vector<RawCVSpec> &getCVs() const;

        [[nodiscard]]
        bool contains(const CVLabel &label) const;

        void checkCyclicDependencies(
            const RawCVSpec             &rawCV,
            std::unordered_set<CVLabel> &done,
            std::vector<CVLabel>        &path
        ) const;

       private:
        [[nodiscard]]
        const RawCVSpec *_find(const CVLabel &label) const;

        [[nodiscard]]
        static std::string _formatCycle(
            const std::vector<CVLabel> &path,
            const CVLabel              &label
        );
    };

    std::unordered_map<std::string, std::string> parseKeyValueLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    );
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__UTILS_HPP
