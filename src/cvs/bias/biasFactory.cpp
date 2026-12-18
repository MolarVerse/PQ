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

#include "cvs/bias/biasFactory.hpp"

#include <format>
#include <memory>
#include <mstd/types/ref.hpp>
#include <utility>
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvs/bias/harmonicBias.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "simulationBox.hpp"

namespace cv
{
    namespace
    {
        /**
         * @brief resolve global atom indices to atoms of the box
         *
         * @details SimulationBox keeps one flat atom list in global order
         * (the molecules hold consecutive slices of it), so this is a plain
         * indexed lookup. The range check mirrors the one in
         * SimulationBox::findMoleculeByGlobalAtomIndex but names the CV.
         */
        std::vector<molsys::Atom *> resolveAtoms(
            const CVSpec                &spec,
            const molsys::SimulationBox &simulationBox
        )
        {
            const auto &atoms = simulationBox.get_atoms();

            std::vector<molsys::Atom *> resolved;
            resolved.reserve(spec.atomIndices.size());

            for (const auto index : spec.atomIndices)
            {
                if (index.get() >= atoms.size())
                {
                    throw exc::UserInputException(
                        std::format(
                            "CV '{}': atom {} does not exist - the system has "
                            "{} atoms",
                            spec.label.get(),
                            index.get() + 1,
                            atoms.size()
                        )
                    );
                }

                resolved.emplace_back(atoms[index.get()].get());
            }

            return resolved;
        }

        /**
         * @brief check that the number of atoms matches the expected count for
         * CV
         *
         * @tparam CV The type of the collective variable
         * @param spec The specification of the collective variable
         * @param atoms The resolved atoms
         *
         * @throws exc::UserInputException if the number of atoms does not match
         * CV::nAtoms
         */
        template <typename CV>
        void checkAtomCount(
            const CVSpec                      &spec,
            const std::vector<molsys::Atom *> &atoms
        )
        {
            if (atoms.size() != CV::nAtoms)
            {
                throw exc::UserInputException(
                    std::format(
                        "CV '{}': expected {} atoms, got {}",
                        spec.label.get(),
                        CV::nAtoms,
                        atoms.size()
                    )
                );
            }
        }

        /**
         * @brief construct a CV of concrete type CV from resolved atoms
         *
         * @details CV::nAtoms is the number of constructor arguments, one
         * Atom* each
         */
        template <typename CV>
        std::unique_ptr<CV> makeCVOf(
            const CVSpec                      &spec,
            const std::vector<molsys::Atom *> &atoms
        )
        {
            // check if CV has nAtoms member and validate the atom count
            if constexpr (requires { CV::nAtoms; })
                checkAtomCount<CV>(spec, atoms);

            return std::make_unique<CV>(atoms, spec.label, spec.settings);
        }

    }   // namespace

    /**
     * @brief Factory function to create a CV of the appropriate type based on
     * the CVSpec
     *
     * @param spec The specification of the collective variable
     * @param simulationBox The simulation box containing the atoms
     * @return An instance of AnyCV representing the created collective variable
     */
    AnyCV makeCV(const CVSpec &spec, const molsys::SimulationBox &simulationBox)
    {
        const auto atoms = resolveAtoms(spec, simulationBox);

        // the only switch on CVType; no default so that -Wswitch flags a
        // new enumerator
        switch (spec.type)
        {
            case CVType::Distance:
                return CVPtr<Distance>(makeCVOf<DistanceCV>(spec, atoms));
            case CVType::Angle:
                return CVPtr<Angle>(makeCVOf<AngleCV>(spec, atoms));
            case CVType::Dihedral:
                return CVPtr<Angle>(makeCVOf<DihedralCV>(spec, atoms));
            case CVType::GyrationRadius:
                return CVPtr<Distance>(makeCVOf<GyrationRadiusCV>(spec, atoms));
        }

        std::unreachable();
    }

    /**
     * @brief Factory function to create multiple CVs based on their
     * specifications
     *
     * @param specs A span of CV specifications to be created
     * @param simulationBox The simulation box containing the atoms
     * @return A registry mapping CV labels to their corresponding AnyCV
     * instances
     */
    CVRegistry makeCVs(
        std::span<const CVSpec>      specs,
        const molsys::SimulationBox &simulationBox
    )
    {
        CVRegistry cvs;
        cvs.reserve(specs.size());

        for (const auto &spec : specs)
        {
            const auto inserted =
                cvs.emplace(spec.label, makeCV(spec, simulationBox));

            if (!inserted.second)
            {
                throw exc::UserInputException(
                    std::format(
                        "CV label '{}' is defined more than once",
                        spec.label.get()
                    )
                );
            }
        }

        return cvs;
    }

    /**
     * @brief Factory function to create a bias based on its specification
     *
     * @param spec The specification of the bias to be created
     * @param cvs The registry of collective variables available for the bias
     * @return A unique pointer to the created Bias instance
     */
    std::unique_ptr<Bias> makeBias(const BiasSpec &spec, const CVRegistry &cvs)
    {
        return std::visit(
            [&]<typename Q>(const HarmonicSpec<Q> &harmonicSpec)
                -> std::unique_ptr<Bias>
            {
                const auto it = cvs.find(harmonicSpec.cv);

                if (it == cvs.end())
                {
                    throw exc::UserInputException(
                        std::format(
                            "harmonic bias: unknown CV label '{}'",
                            harmonicSpec.cv.get()
                        )
                    );
                }

                const auto *cv = std::get_if<CVPtr<Q>>(&it->second);

                if (cv == nullptr)
                {
                    throw exc::InternalException(
                        std::format(
                            "harmonic bias on '{}': the CV has a different "
                            "value type than the bias",
                            harmonicSpec.cv.get()
                        )
                    );
                }

                return std::make_unique<HarmonicBias<Q>>(
                    **cv,
                    harmonicSpec.target,
                    harmonicSpec.k
                );
            },
            spec
        );
    }

}   // namespace cv
