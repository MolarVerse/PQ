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

#ifndef BENCHMARKS__PERF__PERF_CV_SETUP_HPP
#define BENCHMARKS__PERF__PERF_CV_SETUP_HPP

// Shared setup of the bias manager and CV output benchmarks: a box of
// molecules of four atoms with a distance, an angle and a dihedral in each of
// them. Only the distances and the angles have a bias; two biases act on each
// distance.

#include <cstddef>
#include <format>
#include <vector>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cvInfo/cvSpec.hpp"
#include "enums/cv.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace benchSetup
{
    inline void makeBiasManager(
        std::unique_ptr<cv::BiasManager> &biasManager,
        molsys::SimulationBox            &simulationBox,
        std::size_t                       nMolecules
    )
    {
        std::vector<cv::CVSpec>   cvSpecs;
        std::vector<cv::BiasSpec> biasSpecs;

        for (std::size_t mol = 0; mol < nMolecules; ++mol)
        {
            const GlobalAtomIndex atom1{4 * mol};
            const GlobalAtomIndex atom2{(4 * mol) + 1};
            const GlobalAtomIndex atom3{(4 * mol) + 2};
            const GlobalAtomIndex atom4{(4 * mol) + 3};

            const CVLabel distance{std::format("distance_{}", mol)};
            const CVLabel angle{std::format("angle_{}", mol)};

            cvSpecs.push_back(
                {.label        = distance,
                 .type         = CVType::Distance,
                 .dependencies = cv::AtomicCVDependency{{atom1, atom4}}}
            );
            cvSpecs.push_back(
                {.label        = angle,
                 .type         = CVType::Angle,
                 .dependencies = cv::AtomicCVDependency{{atom2, atom1, atom3}}}
            );
            cvSpecs.push_back(
                {.label = CVLabel{std::format("dihedral_{}", mol)},
                 .type  = CVType::Dihedral,
                 .dependencies =
                     cv::AtomicCVDependency{{atom1, atom2, atom3, atom4}}}
            );

            for (const auto target : {2.0, 3.5})
            {
                biasSpecs.emplace_back(
                    cv::HarmonicSpec<Distance>{
                        .cv     = distance,
                        .target = target * angstrom,
                        .k      = 20.0 * kcal_per_mol / (angstrom * angstrom)
                    }
                );
            }
            biasSpecs.emplace_back(
                cv::HarmonicSpec<Angle>{
                    .cv     = angle,
                    .target = 120.0 * deg,
                    .k      = 5.0 * kcal_per_mol / (rad * rad)
                }
            );
        }

        biasManager = std::make_unique<cv::BiasManager>(
            cv::BiasFactory::makeCVs(cvSpecs, simulationBox),
            cvSpecs
        );
        for (const auto &biasSpec : biasSpecs)
        {
            biasManager->addBiasEntry(
                cv::BiasFactory::makeBias(
                    biasSpec,
                    biasManager->get_cvRegistry()
                )
            );
        }
    }
}   // namespace benchSetup

#endif   // BENCHMARKS__PERF__PERF_CV_SETUP_HPP
