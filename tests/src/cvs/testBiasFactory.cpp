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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "cvs/cvInfo/cvAliases.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "cvs/cvInfo/cvSpec.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    /**
     * @brief an internal exception appends a hint to report the bug to its
     * message, so only the beginning of the message is compared
     */
    void expectInternalException(
        const std::function<void()> &callable,
        const std::string           &message
    )
    {
        try
        {
            callable();
            FAIL() << "Expected an InternalException, nothing was thrown";
        }
        catch (const exc::InternalException &exception)
        {
            EXPECT_THAT(
                std::string{exception.what()},
                ::testing::StartsWith(message)
            );
        }
    }
}   // namespace

class TestBiasFactory : public TestCV
{
   protected:
    void SetUp() override;

    [[nodiscard]]
    static cv::CVSpec _spec(
        const std::string                  &label,
        CVType                              cvType,
        const std::vector<GlobalAtomIndex> &indices
    );

    [[nodiscard]]
    static std::optional<cv::AnyCV> _makeCV(
        const cv::CVSpec            &spec,
        const molsys::SimulationBox &simulationBox,
        std::vector<cv::CVSpec>     &pendingSpecs
    );

    [[nodiscard]]
    static cv::AnyCV _makeAnyCV(
        const cv::CVSpec            &spec,
        const molsys::SimulationBox &simulationBox
    );

    [[nodiscard]]
    static cv::AnyCV _makePendingCV(
        const cv::CVSpec &spec,
        cv::CVRegistry   &registry
    );

    [[nodiscard]]
    static cv::CVSpec _differenceSpec(
        const std::string &label,
        const std::string &first,
        const std::string &second
    );
};

void TestBiasFactory::SetUp()
{
    TestCV::SetUp();

    // a bent chain of four atoms
    _addAtom("C1", {0.0, 0.0, 0.0});
    _addAtom("C2", {1.5, 0.0, 0.0});
    _addAtom("C3", {2.0, 1.4, 0.0});
    _addAtom("C4", {3.5, 1.4, 0.5});
}

cv::CVSpec TestBiasFactory::_spec(
    const std::string                  &label,
    CVType                              cvType,
    const std::vector<GlobalAtomIndex> &indices
)
{
    return cv::CVSpec{
        .label        = CVLabel(label),
        .type         = cvType,
        .dependencies = cv::AtomicCVDependency{indices}
    };
}

std::optional<cv::AnyCV> TestBiasFactory::_makeCV(
    const cv::CVSpec            &spec,
    const molsys::SimulationBox &simulationBox,
    std::vector<cv::CVSpec>     &pendingSpecs
)
{
    return cv::BiasFactory::_makeCV(spec, simulationBox, pendingSpecs);
}

cv::AnyCV TestBiasFactory::_makeAnyCV(
    const cv::CVSpec            &spec,
    const molsys::SimulationBox &simulationBox
)
{
    std::vector<cv::CVSpec> pendingSpecs;
    return _makeCV(spec, simulationBox, pendingSpecs).value();
}

cv::AnyCV TestBiasFactory::_makePendingCV(
    const cv::CVSpec &spec,
    cv::CVRegistry   &registry
)
{
    return cv::BiasFactory::_makePendingCV(spec, registry);
}

cv::CVSpec TestBiasFactory::_differenceSpec(
    const std::string &label,
    const std::string &first,
    const std::string &second
)
{
    return cv::CVSpec{
        .label        = CVLabel(label),
        .type         = CVType::DifferenceCV,
        .dependencies = cv::CVofCVDependency{{CVLabel(first), CVLabel(second)}}
    };
}

/**
 * @brief a gyration radius spec gives a CV over all listed atoms, with the
 * settings of the spec: the masses decide for the mass weighted radius
 */
TEST_F(TestBiasFactory, makeCVOfAGyrationRadius)
{
    const std::vector<double> masses = {1.0, 4.0, 2.0, 9.0};
    for (std::size_t atomIndex = 0; atomIndex < masses.size(); ++atomIndex)
    {
        _simulationBox.get_atoms()[atomIndex]->set_mass(
            masses[atomIndex] * g_per_mol
        );
    }

    const std::vector<GlobalAtomIndex> indices = {
        GlobalAtomIndex{0},
        GlobalAtomIndex{1},
        GlobalAtomIndex{2},
        GlobalAtomIndex{3}
    };

    auto weightedSpec     = _spec("rgMass", CVType::GyrationRadius, indices);
    weightedSpec.settings = cv::MassWeightedSettings{true};

    auto geometricalSpec     = _spec("rgGeo", CVType::GyrationRadius, indices);
    geometricalSpec.settings = cv::MassWeightedSettings{false};

    std::vector<cv::CVSpec> pendingSpecs;
    const auto weightedCV = _makeCV(weightedSpec, _simulationBox, pendingSpecs);
    const auto geometricalCV =
        _makeCV(geometricalSpec, _simulationBox, pendingSpecs);

    ASSERT_TRUE(
        std::holds_alternative<cv::CVPtr<Distance>>(weightedCV.value())
    );
    ASSERT_TRUE(
        std::holds_alternative<cv::CVPtr<Distance>>(geometricalCV.value())
    );

    auto &weighted = dynamic_cast<cv::GyrationRadiusCV &>(
        *std::get<cv::CVPtr<Distance>>(weightedCV.value())
    );
    auto &geometrical = dynamic_cast<cv::GyrationRadiusCV &>(
        *std::get<cv::CVPtr<Distance>>(geometricalCV.value())
    );

    ASSERT_EQ(weighted.get_atoms().size(), 4);
    for (std::size_t atomIndex = 0; atomIndex < 4; ++atomIndex)
    {
        EXPECT_EQ(
            weighted.get_atoms()[atomIndex],
            _simulationBox.get_atoms()[atomIndex].get()
        );
    }

    // reference values of the plain and of the mass weighted radius
    double                weightedSum    = 0.0;
    double                geometricalSum = 0.0;
    double                totalMass      = 0.0;
    std::array<double, 3> massCenter{};
    std::array<double, 3> geometricalCenter{};
    for (std::size_t atomIndex = 0; atomIndex < 4; ++atomIndex)
    {
        const auto position =
            _simulationBox.get_atoms()[atomIndex]->get_position();
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto coordinate = position[axis].numerical_value_in(angstrom);
            massCenter.at(axis)        += masses[atomIndex] * coordinate;
            geometricalCenter.at(axis) += coordinate / 4.0;
        }
        totalMass += masses[atomIndex];
    }
    for (auto &component : massCenter)
    {
        component /= totalMass;
    }
    for (std::size_t atomIndex = 0; atomIndex < 4; ++atomIndex)
    {
        const auto position =
            _simulationBox.get_atoms()[atomIndex]->get_position();
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const auto coordinate = position[axis].numerical_value_in(angstrom);
            weightedSum += masses[atomIndex] / totalMass *
                           std::pow(coordinate - massCenter.at(axis), 2);
            geometricalSum +=
                std::pow(coordinate - geometricalCenter.at(axis), 2) / 4.0;
        }
    }

    EXPECT_NEAR(
        weighted.calculate(_simulationBox).numerical_value_in(angstrom),
        std::sqrt(weightedSum),
        1e-12
    );
    EXPECT_NEAR(
        geometrical.calculate(_simulationBox).numerical_value_in(angstrom),
        std::sqrt(geometricalSum),
        1e-12
    );
    EXPECT_GT(std::abs(weightedSum - geometricalSum), 1e-3);
}

/**
 * @brief a distance spec gives a distance CV on the right atoms
 */
TEST_F(TestBiasFactory, makeCVOfADistance)
{
    const auto anyCV = _makeAnyCV(
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{1}, GlobalAtomIndex{3}}
        ),
        _simulationBox
    );

    ASSERT_TRUE(std::holds_alternative<cv::CVPtr<Distance>>(anyCV));
    const auto &distanceCV = dynamic_cast<const cv::DistanceCV &>(
        *std::get<cv::CVPtr<Distance>>(anyCV)
    );

    EXPECT_EQ(
        distanceCV.describe(),
        R"(bond, distance CV between atom "C2" and atom "C4")"
    );
    ASSERT_EQ(distanceCV.get_atoms().size(), 2);
    EXPECT_EQ(distanceCV.get_atoms()[0], _simulationBox.get_atoms()[1].get());
    EXPECT_EQ(distanceCV.get_atoms()[1], _simulationBox.get_atoms()[3].get());

    // (1.5, 0, 0) to (3.5, 1.4, 0.5)
    EXPECT_NEAR(
        distanceCV.calculate(_simulationBox).numerical_value_in(angstrom),
        std::sqrt(4.0 + 1.96 + 0.25),
        1e-12
    );
}

/**
 * @brief an angle spec gives an angle CV, its first atom is the vertex
 */
TEST_F(TestBiasFactory, makeCVOfAnAngle)
{
    const auto anyCV = _makeAnyCV(
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
        _simulationBox
    );

    ASSERT_TRUE(std::holds_alternative<cv::CVPtr<Angle>>(anyCV));
    const auto &angleCV =
        dynamic_cast<const cv::AngleCV &>(*std::get<cv::CVPtr<Angle>>(anyCV));

    EXPECT_EQ(
        angleCV.describe(),
        R"(bend, Angle CV between atoms, vertex atom "C2", arm atoms "C1" and "C3")"
    );
    ASSERT_EQ(angleCV.get_atoms().size(), 3);
    EXPECT_EQ(angleCV.get_atoms()[0], _simulationBox.get_atoms()[1].get());
}

/**
 * @brief a dihedral spec gives a dihedral CV, which has the value type of an
 * angle
 */
TEST_F(TestBiasFactory, makeCVOfADihedral)
{
    const auto anyCV = _makeAnyCV(
        _spec(
            "torsion",
            CVType::Dihedral,
            {GlobalAtomIndex{0},
             GlobalAtomIndex{1},
             GlobalAtomIndex{2},
             GlobalAtomIndex{3}}
        ),
        _simulationBox
    );

    ASSERT_TRUE(std::holds_alternative<cv::CVPtr<Angle>>(anyCV));
    const auto &dihedralCV =
        dynamic_cast<const cv::DihedralCV &>(*std::get<cv::CVPtr<Angle>>(anyCV)
        );

    EXPECT_EQ(
        dihedralCV.describe(),
        R"(torsion, dihedral CV between atoms "C1"-"C2"-"C3"-"C4")"
    );
    ASSERT_EQ(dihedralCV.get_atoms().size(), 4);
}

/**
 * @brief the last atom of the box can be used, the first one too
 */
TEST_F(TestBiasFactory, makeCVAtTheEndsOfTheAtomRange)
{
    EXPECT_NO_THROW(
        static_cast<void>(_makeAnyCV(
            _spec(
                "first",
                CVType::Distance,
                {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
            ),
            _simulationBox
        ))
    );
    EXPECT_NO_THROW(
        static_cast<void>(_makeAnyCV(
            _spec(
                "last",
                CVType::Distance,
                {GlobalAtomIndex{2}, GlobalAtomIndex{3}}
            ),
            _simulationBox
        ))
    );
}

/**
 * @brief an atom index beyond the atoms of the box is refused
 */
TEST_F(TestBiasFactory, makeCVWithAnIndexOutOfRange)
{
    EXPECT_THROW_MSG(
        static_cast<void>(_makeAnyCV(
            _spec(
                "bond",
                CVType::Distance,
                {GlobalAtomIndex{0}, GlobalAtomIndex{4}}
            ),
            _simulationBox
        )),
        exc::UserInputException,
        "CV 'bond': atom 5 does not exist - the system has 4 atoms"
    );
    EXPECT_THROW_MSG(
        static_cast<void>(_makeAnyCV(
            _spec(
                "bond",
                CVType::Distance,
                {GlobalAtomIndex{100}, GlobalAtomIndex{1}}
            ),
            _simulationBox
        )),
        exc::UserInputException,
        "CV 'bond': atom 101 does not exist - the system has 4 atoms"
    );
}

/**
 * @brief a spec for an empty box has no valid atom
 */
TEST_F(TestBiasFactory, makeCVInAnEmptyBox)
{
    molsys::SimulationBox emptyBox;

    EXPECT_THROW_MSG(
        static_cast<void>(_makeAnyCV(
            _spec(
                "bond",
                CVType::Distance,
                {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
            ),
            emptyBox
        )),
        exc::UserInputException,
        "CV 'bond': atom 1 does not exist - the system has 0 atoms"
    );
}

/**
 * @brief the number of atoms has to match the type of the CV, the CV file
 * reader checks it already, so a wrong number is an internal error here
 */
TEST_F(TestBiasFactory, makeCVWithAWrongNumberOfAtoms)
{
    const auto expectError = [this](
                                 const std::string                  &label,
                                 CVType                              type,
                                 const std::vector<GlobalAtomIndex> &indices,
                                 const std::string                  &message
                             )
    {
        const auto spec = _spec(label, type, indices);

        expectInternalException(
            [&]() { static_cast<void>(_makeAnyCV(spec, _simulationBox)); },
            message
        );
    };

    expectError(
        "bond",
        CVType::Distance,
        {GlobalAtomIndex{0}},
        "CV 'bond': expected 2 atoms, got 1"
    );
    expectError(
        "bond",
        CVType::Distance,
        {GlobalAtomIndex{0}, GlobalAtomIndex{1}, GlobalAtomIndex{2}},
        "CV 'bond': expected 2 atoms, got 3"
    );
    expectError(
        "bend",
        CVType::Angle,
        {GlobalAtomIndex{0}, GlobalAtomIndex{1}},
        "CV 'bend': expected 3 atoms, got 2"
    );
    expectError(
        "torsion",
        CVType::Dihedral,
        {GlobalAtomIndex{0}, GlobalAtomIndex{1}, GlobalAtomIndex{2}},
        "CV 'torsion': expected 4 atoms, got 3"
    );
    expectError(
        "torsion",
        CVType::Dihedral,
        {},
        "CV 'torsion': expected 4 atoms, got 0"
    );
    expectError(
        "rg",
        CVType::GyrationRadius,
        {GlobalAtomIndex{0}},
        "CV 'rg': expected at least 2 atoms, got 1"
    );
}

/**
 * @brief the registry holds one CV per label
 */
TEST_F(TestBiasFactory, makeCVs)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
        _spec(
            "torsion",
            CVType::Dihedral,
            {GlobalAtomIndex{0},
             GlobalAtomIndex{1},
             GlobalAtomIndex{2},
             GlobalAtomIndex{3}}
        ),
    };

    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    ASSERT_EQ(registry.size(), 3);
    ASSERT_TRUE(registry.contains(CVLabel("bond")));
    ASSERT_TRUE(registry.contains(CVLabel("bend")));
    ASSERT_TRUE(registry.contains(CVLabel("torsion")));
    EXPECT_TRUE(
        std::holds_alternative<cv::CVPtr<Distance>>(registry.at(CVLabel("bond"))
        )
    );
    EXPECT_TRUE(
        std::holds_alternative<cv::CVPtr<Angle>>(registry.at(CVLabel("bend")))
    );
    EXPECT_TRUE(
        std::holds_alternative<cv::CVPtr<Angle>>(registry.at(CVLabel("torsion"))
        )
    );
}

/**
 * @brief no specs give an empty registry
 */
TEST_F(TestBiasFactory, makeCVsOfNothing)
{
    const std::vector<cv::CVSpec> specs;

    EXPECT_TRUE(cv::BiasFactory::makeCVs(specs, _simulationBox).empty());
}

/**
 * @brief two specs with the same label are refused, also if they are equal
 */
TEST_F(TestBiasFactory, makeCVsWithADuplicateLabel)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{2}, GlobalAtomIndex{3}}
        ),
    };

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(specs, _simulationBox)),
        exc::UserInputException,
        "CV label 'bond' is defined more than once"
    );
}

/**
 * @brief the first invalid spec stops the creation of the registry
 */
TEST_F(TestBiasFactory, makeCVsWithAnInvalidSpec)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{9}}
        ),
    };

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(specs, _simulationBox)),
        exc::UserInputException,
        "CV 'bend': atom 10 does not exist - the system has 4 atoms"
    );
}

/**
 * @brief a harmonic bias on a distance applies the energy of the distance
 */
TEST_F(TestBiasFactory, makeBiasOnADistance)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
    };
    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    const auto bias = cv::BiasFactory::makeBias(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel("bond"),
            .target = 1.0 * angstrom,
            .k      = 4.0 * kcal_per_mol / (angstrom * angstrom)
        },
        registry
    );

    ASSERT_NE(bias, nullptr);
    // the atoms are 1.5 Angstrom apart: E = 0.5 * 4 * 0.25
    EXPECT_NEAR(
        bias->evaluate(_simulationBox).first.numerical_value_in(kcal_per_mol),
        0.5,
        1e-12
    );
    // the bias acts on the atoms of the box
    EXPECT_NEAR(_force(_simulationBox.get_atoms()[0].get(), 0), 2.0, 1e-12);
    EXPECT_NEAR(_force(_simulationBox.get_atoms()[1].get(), 0), -2.0, 1e-12);
}

/**
 * @brief a harmonic bias on an angle and one on a dihedral
 */
TEST_F(TestBiasFactory, makeBiasOnAnAngleAndOnADihedral)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
        _spec(
            "torsion",
            CVType::Dihedral,
            {GlobalAtomIndex{0},
             GlobalAtomIndex{1},
             GlobalAtomIndex{2},
             GlobalAtomIndex{3}}
        ),
    };
    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    const auto angleBias = cv::BiasFactory::makeBias(
        cv::HarmonicSpec<Angle>{
            .cv     = CVLabel("bend"),
            .target = 90.0 * deg,
            .k      = 2.0 * kcal_per_mol / (rad * rad)
        },
        registry
    );
    const auto dihedralBias = cv::BiasFactory::makeBias(
        cv::HarmonicSpec<Angle>{
            .cv     = CVLabel("torsion"),
            .target = 0.0 * deg,
            .k      = 2.0 * kcal_per_mol / (rad * rad)
        },
        registry
    );

    ASSERT_NE(angleBias, nullptr);
    ASSERT_NE(dihedralBias, nullptr);

    // the angle at C2 (C1 and C3 as arms) is 90 + atan(1.4 / 0.5) - 90
    // degrees; the energy has to be the one of the CV value
    auto &angleCV = *std::get<cv::CVPtr<Angle>>(registry.at(CVLabel("bend")));
    const auto angleValue =
        angleCV.calculate(_simulationBox).numerical_value_in(rad);
    EXPECT_NEAR(
        angleBias->evaluate(_simulationBox)
            .first.numerical_value_in(kcal_per_mol),
        0.5 * 2.0 * (angleValue - M_PI / 2.0) * (angleValue - M_PI / 2.0),
        1e-12
    );

    auto &dihedralCV =
        *std::get<cv::CVPtr<Angle>>(registry.at(CVLabel("torsion")));
    const auto dihedralValue =
        dihedralCV.calculate(_simulationBox).numerical_value_in(rad);
    EXPECT_NEAR(
        dihedralBias->evaluate(_simulationBox)
            .first.numerical_value_in(kcal_per_mol),
        0.5 * 2.0 * dihedralValue * dihedralValue,
        1e-12
    );
}

/**
 * @brief a bias on a CV that does not exist is refused
 */
TEST_F(TestBiasFactory, makeBiasOnAnUnknownCV)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
    };
    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeBias(
            cv::HarmonicSpec<Distance>{
                .cv     = CVLabel("missing"),
                .target = 1.0 * angstrom,
                .k      = 1.0 * kcal_per_mol / (angstrom * angstrom)
            },
            registry
        )),
        exc::UserInputException,
        "harmonic bias: unknown CV label 'missing'"
    );
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeBias(
            cv::HarmonicSpec<Angle>{
                .cv     = CVLabel("missing"),
                .target = 1.0 * deg,
                .k      = 1.0 * kcal_per_mol / (rad * rad)
            },
            cv::CVRegistry{}
        )),
        exc::UserInputException,
        "harmonic bias: unknown CV label 'missing'"
    );
}

/**
 * @brief a distance bias on an angle CV, and an angle bias on a distance CV,
 * is an internal error: the reader chooses the bias type from the CV type
 */
TEST_F(TestBiasFactory, makeBiasOnACVOfAnotherValueType)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
    };
    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeBias(
            cv::HarmonicSpec<Distance>{
                .cv     = CVLabel("bend"),
                .target = 1.0 * angstrom,
                .k      = 1.0 * kcal_per_mol / (angstrom * angstrom)
            },
            registry
        )),
        exc::UserInputException,
        "harmonic bias on 'bend': the CV has a different value type "
        "than the bias"
    );
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeBias(
            cv::HarmonicSpec<Angle>{
                .cv     = CVLabel("bond"),
                .target = 1.0 * deg,
                .k      = 1.0 * kcal_per_mol / (rad * rad)
            },
            registry
        )),
        exc::UserInputException,
        "harmonic bias on 'bond': the CV has a different value type "
        "than the bias"
    );
}

/**
 * @brief a difference CV is pending: it is not built but handed back
 */
TEST_F(TestBiasFactory, makeCVOfADifferenceIsPending)
{
    std::vector<cv::CVSpec> pendingSpecs;
    const auto              spec = _differenceSpec("delta", "bondA", "bondB");

    EXPECT_FALSE(_makeCV(spec, _simulationBox, pendingSpecs).has_value());
    ASSERT_EQ(pendingSpecs.size(), 1);
    EXPECT_EQ(pendingSpecs.front().label, CVLabel("delta"));

    // an atomic CV is never pending
    EXPECT_TRUE(_makeCV(
                    _spec(
                        "bond",
                        CVType::Distance,
                        {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
                    ),
                    _simulationBox,
                    pendingSpecs
    )
                    .has_value());
    EXPECT_EQ(pendingSpecs.size(), 1);
}

/**
 * @brief the difference of two distances is a distance CV, whatever the order
 * of the specs
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfDistances)
{
    const std::vector<cv::CVSpec> specs{
        _differenceSpec("delta", "bondA", "bondB"),
        _spec(
            "bondA",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bondB",
            CVType::Distance,
            {GlobalAtomIndex{1}, GlobalAtomIndex{2}}
        ),
    };

    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    ASSERT_EQ(registry.size(), 3);
    const auto *delta =
        std::get_if<cv::CVPtr<Distance>>(&registry.at(CVLabel("delta")));
    ASSERT_NE(delta, nullptr);

    const auto &bondA =
        *std::get<cv::CVPtr<Distance>>(registry.at(CVLabel("bondA")));
    const auto &bondB =
        *std::get<cv::CVPtr<Distance>>(registry.at(CVLabel("bondB")));

    EXPECT_NEAR(
        (*delta)->calculate(_simulationBox).numerical_value_in(angstrom),
        (bondA.calculate(_simulationBox) - bondB.calculate(_simulationBox))
            .numerical_value_in(angstrom),
        1e-12
    );
}

/**
 * @brief the difference of two angles is an angle CV
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfAngles)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bendA",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
        _spec(
            "torsion",
            CVType::Dihedral,
            {GlobalAtomIndex{0},
             GlobalAtomIndex{1},
             GlobalAtomIndex{2},
             GlobalAtomIndex{3}}
        ),
        _differenceSpec("delta", "bendA", "torsion"),
    };

    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    EXPECT_TRUE(
        std::holds_alternative<cv::CVPtr<Angle>>(registry.at(CVLabel("delta")))
    );
}

/**
 * @brief a difference of differences is resolved over several rounds
 */
TEST_F(TestBiasFactory, makeCVsWithAChainOfDifferences)
{
    const std::vector<cv::CVSpec> specs{
        _differenceSpec("outer", "inner", "bondC"),
        _differenceSpec("inner", "bondA", "bondB"),
        _spec(
            "bondA",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bondB",
            CVType::Distance,
            {GlobalAtomIndex{1}, GlobalAtomIndex{2}}
        ),
        _spec(
            "bondC",
            CVType::Distance,
            {GlobalAtomIndex{2}, GlobalAtomIndex{3}}
        ),
    };

    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    ASSERT_EQ(registry.size(), 5);
    EXPECT_TRUE(registry.contains(CVLabel("inner")));
    EXPECT_TRUE(registry.contains(CVLabel("outer")));
}

/**
 * @brief a difference of an unknown or of itself cannot be resolved
 */
TEST_F(TestBiasFactory, makeCVsWithAnUnresolvableDifference)
{
    const std::vector<cv::CVSpec> unknown{
        _spec(
            "bondA",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _differenceSpec("delta", "bondA", "missing"),
    };
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(unknown, _simulationBox)),
        exc::UserInputException,
        "CV dependencies cannot be resolved for: delta (a dependency is not "
        "defined or the dependencies are cyclic)"
    );

    const std::vector<cv::CVSpec> cycle{
        _differenceSpec("first", "second", "second"),
        _differenceSpec("second", "first", "first"),
    };
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(cycle, _simulationBox)),
        exc::UserInputException,
        "CV dependencies cannot be resolved for: first, second (a dependency "
        "is not defined or the dependencies are cyclic)"
    );
}

/**
 * @brief a difference may not reuse the label of another CV
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfADuplicateLabel)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bondA",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bondB",
            CVType::Distance,
            {GlobalAtomIndex{1}, GlobalAtomIndex{2}}
        ),
        _differenceSpec("bondA", "bondA", "bondB"),
    };

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(specs, _simulationBox)),
        exc::UserInputException,
        "CV label 'bondA' is defined more than once"
    );
}

/**
 * @brief the CVs of a difference must have the same value type
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfMixedTypes)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bond",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bend",
            CVType::Angle,
            {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
        ),
        _differenceSpec("delta", "bond", "bend"),
    };

    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(specs, _simulationBox)),
        exc::UserInputException,
        "CV 'delta': all dependent CVs must have the same value type"
    );
}

/**
 * @brief a pending CV whose dependency is not in the registry is refused, and
 * only a CV of CVs can be pending
 */
TEST_F(TestBiasFactory, makePendingCVWithoutItsDependenciesOrOfAnAtomicType)
{
    cv::CVRegistry registry;

    EXPECT_THROW_MSG(
        static_cast<void>(
            _makePendingCV(_differenceSpec("delta", "a", "b"), registry)
        ),
        exc::UserInputException,
        "CV 'delta': dependent CV 'a' does not exist in the registry"
    );

    expectInternalException(
        [&]()
        {
            static_cast<void>(_makePendingCV(
                _spec(
                    "bond",
                    CVType::Distance,
                    {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
                ),
                registry
            ));
        },
        "CV of type"
    );
}

/**
 * @brief a difference is made of exactly two CVs
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfTheWrongNumberOfCVs)
{
    const auto atomic = [](const std::string &label)
    {
        return _spec(
            label,
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        );
    };
    const auto difference = [](const std::vector<CVLabel> &labels)
    {
        return cv::CVSpec{
            .label        = CVLabel("delta"),
            .type         = CVType::DifferenceCV,
            .dependencies = cv::CVofCVDependency{labels}
        };
    };

    const std::vector<cv::CVSpec> three{
        atomic("a"),
        atomic("b"),
        atomic("c"),
        difference({CVLabel("a"), CVLabel("b"), CVLabel("c")}),
    };
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(three, _simulationBox)),
        exc::UserInputException,
        "CV 'delta': expected 2 dependent CVs, got 3"
    );

    const std::vector<cv::CVSpec> none{difference({})};
    EXPECT_THROW_MSG(
        static_cast<void>(cv::BiasFactory::makeCVs(none, _simulationBox)),
        exc::UserInputException,
        "CV 'delta': expected 2 dependent CVs, got 0"
    );
}

/**
 * @brief the dependencies of a difference have to name CVs
 */
TEST_F(TestBiasFactory, makeCVsWithADifferenceOfAtoms)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "delta",
            CVType::DifferenceCV,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
    };

    expectInternalException(
        [&]()
        { static_cast<void>(cv::BiasFactory::makeCVs(specs, _simulationBox)); },
        "CV 'delta': the dependencies do not name any CVs"
    );

    cv::CVRegistry registry;
    expectInternalException(
        [&]() { static_cast<void>(_makePendingCV(specs[0], registry)); },
        "CV 'delta': the dependencies do not name any CVs"
    );
}

/**
 * @brief a bias can act on a difference CV
 */
TEST_F(TestBiasFactory, makeBiasOnADifference)
{
    const std::vector<cv::CVSpec> specs{
        _spec(
            "bondA",
            CVType::Distance,
            {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
        ),
        _spec(
            "bondB",
            CVType::Distance,
            {GlobalAtomIndex{1}, GlobalAtomIndex{2}}
        ),
        _differenceSpec("delta", "bondA", "bondB"),
    };
    const auto registry = cv::BiasFactory::makeCVs(specs, _simulationBox);

    const auto bias = cv::BiasFactory::makeBias(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel("delta"),
            .target = 0.0 * angstrom,
            .k      = 1.0 * kcal_per_mol / (angstrom * angstrom)
        },
        registry
    );

    EXPECT_NE(bias, nullptr);
}
