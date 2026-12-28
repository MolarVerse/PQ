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

#include <string>
#include <variant>
#include <vector>

#include "cvs/cvInfo/cvSettings.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/cvFileAtomsSection.hpp"
#include "input/cvFileReader/cvFileCvsSection.hpp"
#include "input/cvFileReader/cvFileMassWeightedSection.hpp"
#include "input/cvFileReader/rawCvSpecManager.hpp"
#include "input/cvFileReader/utils.hpp"
#include "strongTypes.hpp"
#include "testCVFile.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

namespace
{
    const std::string TWO_BONDS =
        "bondA distance atoms=1,2\n"
        "bondB distance atoms=2,3\n";

    const std::string ANGLES_AND_DIHEDRAL =
        "bendA angle atoms=1,2,3\n"
        "bendB angle atoms=2,3,4\n"
        "torsionA dihedral atoms=1,2,3,4\n"
        "torsionB dihedral atoms=2,3,4,5\n";
}   // namespace

/**
 * @class TestCVDifference
 *
 * @brief the difference CV in the CV file: its CVs, the checks of the CVs it
 * is made of and the biases on it
 */
class TestCVDifference : public TestCVFile
{
   protected:
    /**
     * @brief reads the content and expects a CV file error that contains the
     * text
     */
    void _expectError(const std::string &content, const std::string &text);
};

void TestCVDifference::_expectError(
    const std::string &content,
    const std::string &text
)
{
    try
    {
        _readFresh(content);
        FAIL() << "Expected a CVFileException, nothing was thrown";
    }
    catch (const exc::CVFileException &exception)
    {
        EXPECT_THAT(std::string{exception.what()}, ::testing::HasSubstr(text));
    }
}

/**
 * @brief the difference is stored with the labels of its two CVs
 */
TEST_F(TestCVDifference, parse)
{
    _readFresh(
        "cvs\n" + TWO_BONDS + "delta DifferenceCV cvs=bondA,bondB\nend\n"
    );

    const auto spec = _cvSpecManager.getCVSpec(CVLabel("delta"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->type, CVType::DifferenceCV);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(spec->settings));
    ASSERT_TRUE(
        std::holds_alternative<cv::CVofCVDependency>(spec->dependencies)
    );
    EXPECT_EQ(
        std::get<cv::CVofCVDependency>(spec->dependencies).cvs,
        (std::vector<CVLabel>{CVLabel("bondA"), CVLabel("bondB")})
    );
}

/**
 * @brief the type and the key are not case sensitive, empty entries of the
 * list are ignored and the CV may come before the CVs it is made of
 */
TEST_F(TestCVDifference, caseEmptyEntriesAndOrder)
{
    _readFresh(
        "cvs\n"
        "delta differencecv CVS=bondA,,bondB,\n" +
        TWO_BONDS + "end\n"
    );

    const auto spec = _cvSpecManager.getCVSpec(CVLabel("delta"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(
        std::get<cv::CVofCVDependency>(spec->dependencies).cvs,
        (std::vector<CVLabel>{CVLabel("bondA"), CVLabel("bondB")})
    );
}

/**
 * @brief a difference of differences is allowed
 */
TEST_F(TestCVDifference, chain)
{
    _readFresh(
        "cvs\n"
        "outer differencecv cvs=inner,bondC\n"
        "inner differencecv cvs=bondA,bondB\n" +
        TWO_BONDS + "bondC distance atoms=3,4\nend\n"
    );

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("outer")).has_value());
    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("inner")).has_value());
}

/**
 * @brief a difference of the gyration radius, an angle, a dihedral is read as
 * the CVs of the same kind allow
 */
TEST_F(TestCVDifference, differencesOfEveryKind)
{
    _readFresh(
        "cvs\n"
        "rgA gyrationradius atoms=1-4\n"
        "rgB gyrationradius atoms=2-5 mass_weighted=true\n"
        "dRg differencecv cvs=rgA,rgB\n"
        "dBend differencecv cvs=bendA,bendB\n"
        "dTorsion differencecv cvs=torsionA,torsionB\n" +
        ANGLES_AND_DIHEDRAL + "end\n"
    );

    EXPECT_EQ(_cvSpecManager.get_specs().size(), 9);
}

/**
 * @brief the list of CVs is needed and has two entries
 */
TEST_F(TestCVDifference, wrongNumberOfCVs)
{
    _expectError(
        "cvs\n" + TWO_BONDS + "delta differencecv\nend\n",
        "dependent CVs not specified for CV delta of type DifferenceCV where "
        "it is required"
    );
    _expectError(
        "cvs\n" + TWO_BONDS + "delta differencecv cvs=bondA\nend\n",
        "dependent CVs for CV delta of type DifferenceCV must contain exactly "
        "2 entries"
    );
    _expectError(
        "cvs\n" + TWO_BONDS +
            "bondC distance atoms=3,4\n"
            "delta differencecv cvs=bondA,bondB,bondC\nend\n",
        "dependent CVs for CV delta of type DifferenceCV must contain exactly "
        "2 entries"
    );
}

/**
 * @brief the CVs have to exist and to be different
 */
TEST_F(TestCVDifference, unknownAndRepeatedCVs)
{
    _expectError(
        "cvs\n" + TWO_BONDS + "delta differencecv cvs=bondA,missing\nend\n",
        "dependent CV missing for CV delta of type DifferenceCV not found in "
        "registry"
    );
    _expectError(
        "cvs\n" + TWO_BONDS + "delta differencecv cvs=bondA,bondA\nend\n",
        "dependent CV bondA for CV delta of type DifferenceCV is specified "
        "multiple times"
    );
}

/**
 * @brief a CV may not depend on itself, neither directly nor over others
 */
TEST_F(TestCVDifference, cyclicDependencies)
{
    _expectError(
        "cvs\n" + TWO_BONDS + "delta differencecv cvs=bondA,delta\nend\n",
        "the CV 'delta' depends on itself: delta -> delta"
    );
    _expectError(
        "cvs\n" + TWO_BONDS +
            "first differencecv cvs=bondA,second\n"
            "second differencecv cvs=bondB,first\nend\n",
        "depends on itself: first -> second -> first"
    );
}

/**
 * @brief the two CVs have to be of the same kind, with the same periodicity
 */
TEST_F(TestCVDifference, mixedKinds)
{
    _expectError(
        "cvs\n"
        "bond distance atoms=1,2\n"
        "bend angle atoms=1,2,3\n"
        "delta differencecv cvs=bond,bend\nend\n",
        "the CV 'delta' combines CVs of different kinds: 'bond' and 'bend'"
    );
    _expectError(
        "cvs\n" + ANGLES_AND_DIHEDRAL +
            "delta differencecv cvs=bendA,torsionA\nend\n",
        "the CV 'delta' combines CVs with different periodicity: 'bendA' and "
        "'torsionA'"
    );
}

/**
 * @brief the keys of the other CV types do not apply to a difference and
 * the other way round
 */
TEST_F(TestCVDifference, keysOfOtherTypes)
{
    _expectError(
        "cvs\n" + TWO_BONDS +
            "delta differencecv cvs=bondA,bondB atoms=1,2\nend\n",
        "unexpected keys found in CV specification: atoms: 1,2"
    );
    _expectError(
        "cvs\n" + TWO_BONDS +
            "delta differencecv cvs=bondA,bondB mass_weighted=true\nend\n",
        "unexpected keys found in CV specification: mass_weighted: true"
    );
    _expectError(
        "cvs\nbond distance atoms=1,2 cvs=bondA,bondB\nend\n",
        "unexpected keys found in CV specification: cvs: bondA,bondB"
    );
}

/**
 * @brief a bias on a difference of distances may have a negative target
 */
TEST_F(TestCVDifference, biasOnADistanceDifference)
{
    _readFresh(
        "cvs\n" + TWO_BONDS +
        "delta differencecv cvs=bondA,bondB\nend\n"
        "bias\nharmonic cv=delta target=-0.5 k=10\nend\n"
    );

    const auto &specs = _biasSpecManager.get_specs();
    ASSERT_EQ(specs.size(), 1);
    const auto *harmonic =
        std::get_if<cv::HarmonicSpec<Distance>>(specs.data());
    ASSERT_NE(harmonic, nullptr);
    EXPECT_EQ(harmonic->cv, CVLabel("delta"));
    EXPECT_DOUBLE_EQ(harmonic->target.numerical_value_in(angstrom), -0.5);
}

/**
 * @brief a bias on a plain distance still needs a non-negative target
 */
TEST_F(TestCVDifference, biasOnADistanceNeedsAPositiveTarget)
{
    _expectError(
        "cvs\n" + TWO_BONDS +
            "end\nbias\nharmonic cv=bondA target=-0.5 k=10\nend\n",
        "the target of a bias on a distance must not be negative, got -0.5"
    );
}

/**
 * @brief the target of a bias on the difference of two angles lies between
 * -180 and 180 degrees, on the difference of two dihedrals between -180 and
 * 360 degrees
 */
TEST_F(TestCVDifference, biasOnAnAngleDifference)
{
    const std::string cvs =
        "cvs\n" + ANGLES_AND_DIHEDRAL +
        "dBend differencecv cvs=bendA,bendB\n"
        "dTorsion differencecv cvs=torsionA,torsionB\nend\n";

    _readFresh(
        cvs +
        "bias\nharmonic cv=dBend target=-120 k=1\n"
        "harmonic cv=dTorsion target=300 k=1\nend\n"
    );
    EXPECT_EQ(_biasSpecManager.get_specs().size(), 2);

    _expectError(
        cvs + "bias\nharmonic cv=dBend target=181 k=1\nend\n",
        "the target of a bias on a non-periodic angle has to be between -180 "
        "and 180 degrees, got 181"
    );
    _expectError(
        cvs + "bias\nharmonic cv=dTorsion target=361 k=1\nend\n",
        "the target of a bias on a periodic angle has to be between -180 and "
        "360 degrees, got 361"
    );
    _expectError(
        "cvs\n" + ANGLES_AND_DIHEDRAL +
            "end\nbias\nharmonic cv=bendA target=-10 k=1\nend\n",
        "the target of a bias on a non-periodic angle has to be between 0 and "
        "180 degrees, got -10"
    );
}

/**
 * @brief the checks of the sections that can be called directly
 */
TEST_F(TestCVDifference, sectionChecks)
{
    const auto makeSpec = [](CVType type, const std::string &label)
    {
        input::cv::RawCVSpec spec;
        spec.label      = CVLabel(label);
        spec.type       = type;
        spec.lineNumber = 7;
        return spec;
    };

    // atoms are not allowed for a difference, without atoms there is nothing
    // to check
    auto differenceWithAtoms = makeSpec(CVType::DifferenceCV, "delta");
    differenceWithAtoms.atoms.setByUser({GlobalAtomIndex{0}, GlobalAtomIndex{1}}
    );
    EXPECT_THROW_MSG(
        input::cv::CVFileAtomsSection::checkAtoms(differenceWithAtoms),
        exc::CVFileException,
        "Line 7: atoms specified for CV delta of type DifferenceCV are not "
        "allowed"
    );
    EXPECT_NO_THROW(
        input::cv::CVFileAtomsSection::checkAtoms(
            makeSpec(CVType::DifferenceCV, "delta")
        )
    );

    // atoms are required for a distance
    EXPECT_THROW_MSG(
        input::cv::CVFileAtomsSection::checkAtoms(
            makeSpec(CVType::Distance, "bond")
        ),
        exc::CVFileException,
        "Line 7: atoms not specified for CV bond of type Distance"
    );

    // mass weighting is not applicable to a difference
    auto differenceMassWeighted = makeSpec(CVType::DifferenceCV, "delta");
    differenceMassWeighted.massWeighted.setByUser(true);
    EXPECT_THROW_MSG(
        input::cv::CVFileMassWeightedSection::checkMassWeighting(
            differenceMassWeighted
        ),
        exc::CVFileException,
        "Line 7: mass weighting specified for CV delta of type DifferenceCV "
        "where it is not applicable"
    );
    auto differencePlain = makeSpec(CVType::DifferenceCV, "delta");
    EXPECT_NO_THROW(
        input::cv::CVFileMassWeightedSection::checkMassWeighting(
            differencePlain
        )
    );

    // dependent CVs are not applicable to a distance
    input::cv::RawCVSpecManager registry;
    auto                        distance = makeSpec(CVType::Distance, "bond");
    distance.dependentCVs.setByUser({CVLabel("a"), CVLabel("b")});
    EXPECT_THROW_MSG(
        input::cv::CVFileCvsSection::checkDependentCVs(distance, registry),
        exc::CVFileException,
        "Line 7: dependent CVs specified for CV bond of type Distance where it "
        "is not applicable"
    );
}
