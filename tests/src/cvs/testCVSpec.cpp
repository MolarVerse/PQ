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

#include <functional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "cvs/bias/biasSpec.hpp"
#include "cvs/cvInfo/cvRestrictions.hpp"
#include "cvs/cvInfo/cvSettings.hpp"
#include "cvs/cvInfo/cvSpec.hpp"
#include "cvs/cvInfo/cvSpecManager.hpp"
#include "cvs/cvInfo/cvValueInfo.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

/**
 * @brief the CV types are found by their name, in any case
 */
TEST(TestCVEnums, cvTypeFromString)
{
    EXPECT_EQ(
        CVTypeMeta::from_stringCaseInsensitive("distance"),
        CVType::Distance
    );
    EXPECT_EQ(
        CVTypeMeta::from_stringCaseInsensitive("DISTANCE"),
        CVType::Distance
    );
    EXPECT_EQ(CVTypeMeta::from_stringCaseInsensitive("Angle"), CVType::Angle);
    EXPECT_EQ(
        CVTypeMeta::from_stringCaseInsensitive("dIhEdRaL"),
        CVType::Dihedral
    );

    EXPECT_FALSE(CVTypeMeta::from_stringCaseInsensitive("").has_value());
    EXPECT_FALSE(CVTypeMeta::from_stringCaseInsensitive("dist").has_value());
    EXPECT_FALSE(
        CVTypeMeta::from_stringCaseInsensitive("distances").has_value()
    );
    EXPECT_FALSE(
        CVTypeMeta::from_stringCaseInsensitive("harmonic").has_value()
    );
}

/**
 * @brief the names of the CV types
 */
TEST(TestCVEnums, cvTypeToString)
{
    EXPECT_EQ(CVTypeMeta::toString(CVType::Distance), "Distance");
    EXPECT_EQ(CVTypeMeta::toString(CVType::Angle), "Angle");
    EXPECT_EQ(CVTypeMeta::toString(CVType::Dihedral), "Dihedral");
}

/**
 * @brief the bias types are found by their name, in any case
 */
TEST(TestCVEnums, biasTypeFromString)
{
    EXPECT_EQ(
        BiasTypeMeta::from_stringCaseInsensitive("harmonic"),
        BiasType::Harmonic
    );
    EXPECT_EQ(
        BiasTypeMeta::from_stringCaseInsensitive("HARMONIC"),
        BiasType::Harmonic
    );
    EXPECT_EQ(
        BiasTypeMeta::from_stringCaseInsensitive("Harmonic"),
        BiasType::Harmonic
    );

    EXPECT_FALSE(BiasTypeMeta::from_stringCaseInsensitive("").has_value());
    EXPECT_FALSE(
        BiasTypeMeta::from_stringCaseInsensitive("distance").has_value()
    );
    EXPECT_FALSE(
        BiasTypeMeta::from_stringCaseInsensitive("harmonics").has_value()
    );
}

/**
 * @brief the name of the bias type
 */
TEST(TestCVEnums, biasTypeToString)
{
    EXPECT_EQ(BiasTypeMeta::toString(BiasType::Harmonic), "Harmonic");
}

/**
 * @brief an empty manager knows no CV
 */
TEST(TestCVSpecManager, emptyManager)
{
    const cv::CVSpecManager manager;

    EXPECT_FALSE(manager.getCVSpec(CVLabel("any")).has_value());
    EXPECT_FALSE(manager.getCVSpec(CVLabel("")).has_value());
}

/**
 * @brief an added spec is found by its label with all its fields
 */
TEST(TestCVSpecManager, addAndGet)
{
    cv::CVSpecManager manager;

    manager.addCVSpec(
        cv::CVSpec{
            .label = CVLabel("bond"),
            .type  = CVType::Distance,
            .dependencies =
                cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{3}}}
        }
    );

    const auto spec = manager.getCVSpec(CVLabel("bond"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->label, CVLabel("bond"));
    EXPECT_EQ(spec->type, CVType::Distance);
    const auto indices = cv::getAtomIndices(spec.value());
    ASSERT_EQ(indices.size(), 2);
    EXPECT_EQ(indices[0], GlobalAtomIndex{0});
    EXPECT_EQ(indices[1], GlobalAtomIndex{3});
}

/**
 * @brief contains finds a label, and a spec can be appended without a search
 */
TEST(TestCVSpecManager, containsAndAppend)
{
    cv::CVSpecManager manager;

    EXPECT_FALSE(manager.contains(CVLabel("bond")));

    manager.appendCVSpec(
        cv::CVSpec{
            .label = CVLabel("bond"),
            .type  = CVType::Distance,
            .dependencies =
                cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{3}}}
        }
    );
    manager.appendCVSpec(
        cv::CVSpec{
            .label = CVLabel("delta"),
            .type  = CVType::DifferenceCV,
            .dependencies =
                cv::CVofCVDependency{{CVLabel("bond"), CVLabel("bond")}}
        }
    );

    EXPECT_TRUE(manager.contains(CVLabel("bond")));
    EXPECT_TRUE(manager.contains(CVLabel("delta")));
    EXPECT_FALSE(manager.contains(CVLabel("Bond")));
    ASSERT_EQ(manager.get_specs().size(), 2);
    EXPECT_EQ(manager.get_specs()[0].label, CVLabel("bond"));
    EXPECT_EQ(manager.get_specs()[1].label, CVLabel("delta"));
}

/**
 * @brief several specs are kept apart by their labels, which are case
 * sensitive
 */
TEST(TestCVSpecManager, severalSpecs)
{
    cv::CVSpecManager manager;

    manager.addCVSpec(
        {.label = CVLabel("a"),
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{1}}}}
    );
    manager.addCVSpec(
        {.label = CVLabel("b"),
         .type  = CVType::Angle,
         .dependencies =
             cv::AtomicCVDependency{
                 {GlobalAtomIndex{0}, GlobalAtomIndex{1}, GlobalAtomIndex{2}}
             }}
    );
    manager.addCVSpec(
        {.label = CVLabel("A"),
         .type  = CVType::Dihedral,
         .dependencies =
             cv::AtomicCVDependency{
                 {GlobalAtomIndex{0},
                  GlobalAtomIndex{1},
                  GlobalAtomIndex{2},
                  GlobalAtomIndex{3}}
             }}
    );

    EXPECT_EQ(manager.getCVSpec(CVLabel("a"))->type, CVType::Distance);
    EXPECT_EQ(manager.getCVSpec(CVLabel("b"))->type, CVType::Angle);
    EXPECT_EQ(manager.getCVSpec(CVLabel("A"))->type, CVType::Dihedral);
    const auto depsA = std::get<cv::AtomicCVDependency>(
        manager.getCVSpec(CVLabel("A"))->dependencies
    );
    EXPECT_EQ(depsA.atomIndices.size(), 4);
    EXPECT_FALSE(manager.getCVSpec(CVLabel("c")).has_value());
}

/**
 * @brief a spec with an already known label replaces the old one
 */
TEST(TestCVSpecManager, addReplacesTheSpecOfTheSameLabel)
{
    cv::CVSpecManager manager;

    manager.addCVSpec(
        {.label = CVLabel("x"),
         .type  = CVType::Distance,
         .dependencies =
             cv::AtomicCVDependency{{GlobalAtomIndex{0}, GlobalAtomIndex{1}}}}
    );
    manager.addCVSpec(
        {.label = CVLabel("x"),
         .type  = CVType::Angle,
         .dependencies =
             cv::AtomicCVDependency{
                 {GlobalAtomIndex{4}, GlobalAtomIndex{5}, GlobalAtomIndex{6}}
             }}
    );

    const auto spec = manager.getCVSpec(CVLabel("x"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->type, CVType::Angle);
    const auto indices = cv::getAtomIndices(spec.value());
    EXPECT_EQ(indices.size(), 3);
}

/**
 * @brief the bias spec manager takes specs of every value type
 */
TEST(TestBiasSpecManager, addAcceptsEveryAlternative)
{
    cv::BiasSpecManager manager;

    EXPECT_NO_THROW(manager.add(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel("bond"),
            .target = 1.5 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        }
    ));
    EXPECT_NO_THROW(manager.add(
        cv::HarmonicSpec<Angle>{
            .cv     = CVLabel("bend"),
            .target = 100.0 * deg,
            .k      = 10.0 * kcal_per_mol / (rad * rad)
        }
    ));
}

/**
 * @brief the specifications are kept in the order in which they were added, a
 * replaced one keeps its place
 */
TEST(TestCVSpecManager, specsKeepTheirOrder)
{
    cv::CVSpecManager manager;
    EXPECT_TRUE(manager.get_specs().empty());

    const std::vector<std::string> labels{"z", "a", "m", "b", "y", "c"};
    for (const auto &label : labels)
    {
        manager.addCVSpec(
            {.label = CVLabel{label},
             .type  = CVType::Distance,
             .dependencies =
                 cv::AtomicCVDependency{
                     {GlobalAtomIndex{0}, GlobalAtomIndex{1}}
                 }}
        );
    }
    manager.addCVSpec(
        {.label = CVLabel{"a"},
         .type  = CVType::Angle,
         .dependencies =
             cv::AtomicCVDependency{
                 {GlobalAtomIndex{1}, GlobalAtomIndex{0}, GlobalAtomIndex{2}}
             }}
    );

    const auto &specs = manager.get_specs();
    ASSERT_EQ(specs.size(), labels.size());
    for (size_t index = 0; index < labels.size(); ++index)
    {
        EXPECT_EQ(specs[index].label, CVLabel{labels[index]});
    }
    EXPECT_EQ(specs[0].type, CVType::Distance);
    EXPECT_EQ(specs[1].type, CVType::Angle);
}

/**
 * @brief a difference of CVs has no atoms of its own and no value info that
 * does not depend on the CVs it is made of
 */
namespace
{
    /**
     * @brief expects an InternalException whose message starts with the given
     * text, the exception appends a request to report the issue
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

TEST(TestCVInfo, differenceCVHasNeitherAtomsRestrictionsNorValueInfo)
{
    expectInternalException(
        [&]()
        { std::ignore = cv::getCVAtomsRestrictions(CVType::DifferenceCV); },
        "CVAtomsRestrictions not defined for DifferenceCV type"
    );

    EXPECT_FALSE(cv::CVValueInfo::create(CVType::DifferenceCV).has_value());
    EXPECT_TRUE(cv::CVValueInfo::create(CVType::Distance).has_value());
}

/**
 * @brief the atom indices are only available for specs with atomic
 * dependencies
 */
TEST(TestCVInfo, getAtomIndices)
{
    const cv::CVSpec atomic{
        .label = CVLabel("bond"),
        .type  = CVType::Distance,
        .dependencies =
            cv::AtomicCVDependency({GlobalAtomIndex{0}, GlobalAtomIndex{3}})
    };
    EXPECT_EQ(cv::getAtomIndices(atomic).size(), 2);

    const cv::CVSpec difference{
        .label        = CVLabel("delta"),
        .type         = CVType::DifferenceCV,
        .dependencies = cv::CVofCVDependency({CVLabel("a"), CVLabel("b")})
    };
    expectInternalException(
        [&]() { std::ignore = cv::getAtomIndices(difference); },
        "CV 'delta': the dependencies do not hold atom indices"
    );
}

/**
 * @brief the mass weighting flag is only available for settings that hold it
 */
TEST(TestCVInfo, isMassWeighted)
{
    EXPECT_TRUE(
        cv::isMassWeighted(cv::CVSettings{cv::MassWeightedSettings(true)})
    );
    EXPECT_FALSE(
        cv::isMassWeighted(cv::CVSettings{cv::MassWeightedSettings(false)})
    );
    expectInternalException(
        [&]()
        { std::ignore = cv::isMassWeighted(cv::CVSettings{std::monostate{}}); },
        "The settings do not have a massWeighted flag"
    );
}
