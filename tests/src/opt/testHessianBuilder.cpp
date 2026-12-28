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

#include <gtest/gtest.h>

#include <csignal>
#include <memory>
#include <vector>

#include "atom.hpp"
#include "celllist.hpp"
#include "enums/hessian.hpp"
#include "evaluator.hpp"
#include "exceptions.hpp"
#include "forceFieldClass.hpp"
#include "hessianBuilder.hpp"
#include "intraNonBonded.hpp"
#include "molecule.hpp"
#include "potentialBruteForce.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

#ifdef WITH_PYBIND11
#include <pybind11/embed.h>
#endif

namespace
{
    class HarmonicEvaluator : public opt::Evaluator
    {
       private:
        std::vector<ForceConstant> _forceConstants;
        bool                       _analyticSupported = false;

       public:
        explicit HarmonicEvaluator(
            const Settings                   &settings,
            const std::vector<ForceConstant> &forceConstants,
            bool                              analyticSupported
        );
        explicit HarmonicEvaluator(
            const Settings                   &settings,
            const std::vector<ForceConstant> &forceConstants
        );

        void evaluate(
            physicalData::PhysicalData & /*physicalData*/,
            molsys::SimulationBox & /*simulationBox*/,
            intraNonBonded::IntraNonBonded & /*intraNonBonded*/,
            const pot::Potential & /*potential*/,
            molsys::CellList & /*cellList*/,
            ff::ForceField & /*forceField*/
        ) override;

        [[nodiscard]] bool supportsAnalyticHessian() const override;

        [[nodiscard]] Hessian calculateAnalyticHessian() override;
    };

    HarmonicEvaluator::HarmonicEvaluator(
        const Settings                   &settings,
        const std::vector<ForceConstant> &forceConstants,
        bool                              analyticSupported
    )
        : opt::Evaluator(settings),
          _forceConstants(forceConstants),
          _analyticSupported(analyticSupported)
    {
    }

    HarmonicEvaluator::HarmonicEvaluator(
        const Settings                   &settings,
        const std::vector<ForceConstant> &forceConstants
    )
        : HarmonicEvaluator(settings, forceConstants, false)
    {
    }

    void HarmonicEvaluator::evaluate(
        physicalData::PhysicalData & /*physicalData*/,
        molsys::SimulationBox &simulationBox,
        intraNonBonded::IntraNonBonded & /*intraNonBonded*/,
        const pot::Potential & /*potential*/,
        molsys::CellList & /*cellList*/,
        ff::ForceField & /*forceField*/
    )
    {
        for (GlobalAtomIndex atomIndex{0};
             atomIndex < simulationBox.getNumberOfAtoms();
             ++atomIndex)
        {
            auto      &atom     = simulationBox.get_atoms(atomIndex);
            const auto position = atom.get_position();
            const auto offset   = 3 * atomIndex.get();
            atom.set_force(
                {-_forceConstants[offset] * position[0],
                 -_forceConstants[offset + 1] * position[1],
                 -_forceConstants[offset + 2] * position[2]}
            );
        }
    }

    bool HarmonicEvaluator::supportsAnalyticHessian() const
    {
        return _analyticSupported;
    }

    Hessian HarmonicEvaluator::calculateAnalyticHessian()
    {
        return {
            {2.0 * kcal_per_mol / angstrom / angstrom,
             4.0 * kcal_per_mol / angstrom / angstrom},
            {6.0 * kcal_per_mol / angstrom / angstrom,
             8.0 * kcal_per_mol / angstrom / angstrom}
        };
    }

    molsys::SimulationBox makeSimulationBox()
    {
        molsys::SimulationBox box;

        molsys::Atom atom0;
        atom0.set_position(linalg::Vec3D{1.0, -2.0, 3.0} * angstrom);

        molsys::Atom atom1;
        atom1.set_position(linalg::Vec3D{-4.0, 5.0, -6.0} * angstrom);

        box.addMolecule(
            {.molecule = molsys::Molecule{MolType{0}}, .atoms = {atom0, atom1}}
        );

        return box;
    }

    void expectDiagonalHessian(
        const Hessian                    &hessian,
        const std::vector<ForceConstant> &diagonal
    )
    {
        ASSERT_EQ(hessian.size(), diagonal.size());

        for (size_t row = 0; row < hessian.size(); ++row)
        {
            ASSERT_EQ(hessian[row].size(), diagonal.size());

            for (size_t col = 0; col < hessian[row].size(); ++col)
            {
                const auto expected =
                    row == col ? diagonal[row]
                               : 0.0 * kcal_per_mol / angstrom / angstrom;
                EXPECT_NEAR(
                    hessian[row][col].numerical_value_in(
                        kcal_per_mol / angstrom / angstrom
                    ),
                    expected.numerical_value_in(
                        kcal_per_mol / angstrom / angstrom
                    ),
                    1.0e-10
                );
            }
        }
    }

    void expectPositionsRestored(molsys::SimulationBox &simulationBox)
    {
        EXPECT_EQ(
            simulationBox.get_atoms(GlobalAtomIndex{0}).get_position(),
            linalg::Vec3D(1.0, -2.0, 3.0) * angstrom
        );
        EXPECT_EQ(
            simulationBox.get_atoms(GlobalAtomIndex{1}).get_position(),
            linalg::Vec3D(-4.0, 5.0, -6.0) * angstrom
        );
    }
}   // namespace

TEST(TestHessianBuilder, forceDifferenceBuildersRecoverHarmonicHessian)
{
    const auto diagonal = std::vector<ForceConstant>{
        1.0 * kcal_per_mol / angstrom / angstrom,
        2.0 * kcal_per_mol / angstrom / angstrom,
        3.0 * kcal_per_mol / angstrom / angstrom,
        4.0 * kcal_per_mol / angstrom / angstrom,
        5.0 * kcal_per_mol / angstrom / angstrom,
        6.0 * kcal_per_mol / angstrom / angstrom
    };

    const auto displacement = 1.0e-4 * angstrom;
    for (const auto &builder : {
             std::shared_ptr<opt::HessianBuilder>(
                 std::make_shared<opt::CentralForceDifferenceHessianBuilder>(
                     displacement
                 )
             ),
             std::shared_ptr<opt::HessianBuilder>(
                 std::make_shared<opt::ForwardForceDifferenceHessianBuilder>(
                     displacement
                 )
             ),
             std::shared_ptr<opt::HessianBuilder>(
                 std::make_shared<opt::FivePointForceDifferenceHessianBuilder>(
                     displacement
                 )
             ),
         })
    {
        auto                           box = makeSimulationBox();
        Settings                       settings;
        HarmonicEvaluator              evaluator(settings, diagonal);
        intraNonBonded::IntraNonBonded intraNonBonded;
        pot::PotentialBruteForce       potential{settings};
        molsys::CellList               cellList;
        ff::ForceField                 forceField{settings.hybridSettings};

        physicalData::PhysicalData physicalData;
        const auto                 hessian = builder->build(
            evaluator,
            box,
            physicalData,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );

        expectDiagonalHessian(hessian, diagonal);
        expectPositionsRestored(box);
        EXPECT_EQ(
            box.get_atoms(GlobalAtomIndex{0}).get_force(),
            linalg::Vec3D(-1.0, 4.0, -9.0) * kcal_per_mol / angstrom
        );
        EXPECT_EQ(
            box.get_atoms(GlobalAtomIndex{1}).get_force(),
            linalg::Vec3D(16.0, -25.0, 36.0) * kcal_per_mol / angstrom
        );
    }
}

#ifdef WITH_PYBIND11
TEST(TestHessianBuilder, pendingSigintStopsForceDifferenceBuilder)
{
    const pybind11::scoped_interpreter guard{};

    auto                           box = makeSimulationBox();
    Settings                       settings;
    physicalData::PhysicalData     physicalData;
    intraNonBonded::IntraNonBonded intraNonBonded;
    pot::PotentialBruteForce       potential{settings};

    molsys::CellList  cellList;
    ff::ForceField    forceField{settings.hybridSettings};
    HarmonicEvaluator evaluator(
        settings,
        {1.0 * kcal_per_mol / angstrom / angstrom,
         2.0 * kcal_per_mol / angstrom / angstrom,
         3.0 * kcal_per_mol / angstrom / angstrom,
         4.0 * kcal_per_mol / angstrom / angstrom,
         5.0 * kcal_per_mol / angstrom / angstrom,
         6.0 * kcal_per_mol / angstrom / angstrom}
    );

    const auto builder =
        opt::CentralForceDifferenceHessianBuilder(1.0e-4 * angstrom);

    ASSERT_EQ(std::raise(SIGINT), 0);

    try
    {
        static_cast<void>(builder.build(
            evaluator,
            box,
            physicalData,
            intraNonBonded,
            potential,
            cellList,
            forceField
        ));
        FAIL() << "pending SIGINT was not reported";
    }
    catch (const pybind11::error_already_set &error)
    {
        EXPECT_TRUE(error.matches(PyExc_KeyboardInterrupt));
    }

    expectPositionsRestored(box);
}
#endif

TEST(TestHessianBuilder, analyticBuilderRequiresEvaluatorSupport)
{
    auto                           box = makeSimulationBox();
    Settings                       settings;
    physicalData::PhysicalData     physicalData;
    intraNonBonded::IntraNonBonded intraNonBonded;
    HarmonicEvaluator              evaluator(
        settings,
        {1.0 * kcal_per_mol / angstrom / angstrom,
                      2.0 * kcal_per_mol / angstrom / angstrom,
                      3.0 * kcal_per_mol / angstrom / angstrom,
                      4.0 * kcal_per_mol / angstrom / angstrom,
                      5.0 * kcal_per_mol / angstrom / angstrom,
                      6.0 * kcal_per_mol / angstrom / angstrom}
    );
    opt::AnalyticHessianBuilder builder;
    pot::PotentialBruteForce    potential{settings};

    molsys::CellList cellList;
    ff::ForceField   forceField{settings.hybridSettings};

    EXPECT_THROW_MSG(
        (void) builder.build(
            evaluator,
            box,
            physicalData,
            intraNonBonded,
            potential,
            cellList,
            forceField
        ),
        exc::UserInputException,
        "The selected evaluator does not support analytic Hessians."
    );
}

TEST(TestHessianBuilder, analyticBuilderSymmetrizesEvaluatorHessian)
{
    auto                           box = makeSimulationBox();
    Settings                       settings;
    physicalData::PhysicalData     physicalData;
    intraNonBonded::IntraNonBonded intraNonBonded;
    HarmonicEvaluator              evaluator(
        settings,
        {1.0 * kcal_per_mol / angstrom / angstrom,
                      2.0 * kcal_per_mol / angstrom / angstrom,
                      3.0 * kcal_per_mol / angstrom / angstrom,
                      4.0 * kcal_per_mol / angstrom / angstrom,
                      5.0 * kcal_per_mol / angstrom / angstrom,
                      6.0 * kcal_per_mol / angstrom / angstrom},
        true
    );
    opt::AnalyticHessianBuilder builder;
    pot::PotentialBruteForce    potential{settings};
    molsys::CellList            cellList;
    ff::ForceField              forceField{settings.hybridSettings};

    const auto hessian = builder.build(
        evaluator,
        box,
        physicalData,
        intraNonBonded,
        potential,
        cellList,
        forceField
    );

    ASSERT_EQ(hessian.size(), 2U);
    ASSERT_EQ(hessian[0].size(), 2U);
    EXPECT_DOUBLE_EQ(
        hessian[0][0].numerical_value_in(kcal_per_mol / angstrom / angstrom),
        2.0
    );
    EXPECT_DOUBLE_EQ(
        hessian[0][1].numerical_value_in(kcal_per_mol / angstrom / angstrom),
        5.0
    );
    EXPECT_DOUBLE_EQ(
        hessian[1][0].numerical_value_in(kcal_per_mol / angstrom / angstrom),
        5.0
    );
    EXPECT_DOUBLE_EQ(
        hessian[1][1].numerical_value_in(kcal_per_mol / angstrom / angstrom),
        8.0
    );
}

TEST(TestHessianBuilder, makeHessianBuilderSelectsConcreteStrategies)
{
    EXPECT_NE(
        dynamic_cast<opt::CentralForceDifferenceHessianBuilder *>(
            opt::makeHessianBuilder(
                HessianBuilderType::CENTRAL,
                1.0e-3 * angstrom
            )
                .get()
        ),
        nullptr
    );
    EXPECT_NE(
        dynamic_cast<opt::ForwardForceDifferenceHessianBuilder *>(
            opt::makeHessianBuilder(
                HessianBuilderType::FORWARD,
                1.0e-3 * angstrom
            )
                .get()
        ),
        nullptr
    );
    EXPECT_NE(
        dynamic_cast<opt::FivePointForceDifferenceHessianBuilder *>(
            opt::makeHessianBuilder(
                HessianBuilderType::FIVE_POINT,
                1.0e-3 * angstrom
            )
                .get()
        ),
        nullptr
    );
    EXPECT_NE(
        dynamic_cast<opt::AnalyticHessianBuilder *>(
            opt::makeHessianBuilder(
                HessianBuilderType::ANALYTIC,
                1.0e-3 * angstrom
            )
                .get()
        ),
        nullptr
    );
}
