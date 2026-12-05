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

#include "testInputFileReader.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <memory>
#include <mstd/utils.hpp>
#include <sstream>
#include <vector>

#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "inputFileParser.hpp"
#include "potentialSettings.hpp"
#include "stringUtilities.hpp"
#include "throwWithMessage.hpp"

namespace
{
    void readKeywordList(
        const std::string        &filename,
        std::vector<std::string> &keywords,
        std::vector<std::string> &values
    )
    {
        std::string   line;
        std::ifstream inputFile(filename);

        while (getline(inputFile, line))
        {
            std::string keyword;
            std::string required;
            std::string value;

            if (std::istringstream(line).str().empty())
                continue;
            std::istringstream(line) >> keyword >> required >> value;

            keywords.push_back(utilities::toLowerAndReplaceDashesCopy(keyword));
            values.push_back(value);
        }
    }
}   // namespace

TEST_F(TestInputFileReader, testAddKeyword)
{
    std::vector<std::string>                  keywordsRef(0);
    [[maybe_unused]] std::vector<std::string> valuesRef(0);

    ::readKeywordList(
        "data/inputFileReader/keywordList.txt",
        keywordsRef,
        valuesRef
    );

    // every registered keyword is in the list and the other way round
    auto registered = _inputFileReader->getKeywords();
    std::ranges::sort(keywordsRef);
    EXPECT_EQ(registered, keywordsRef);

    for (const auto &keyword : keywordsRef)
    {
        EXPECT_FALSE(_inputFileReader->getKeywordSet(keyword));
    }
}

TEST_F(TestInputFileReader, testNotAValidKeyword)
{
    auto lineElements = std::vector<std::string>{"notAValidKeyword", "=", "1"};
    ASSERT_THROW_MSG(
        _inputFileReader->process(lineElements),
        exc::InputFileException,
        "Invalid keyword \"notAValidKeyword\" at line 1"
    );
}

TEST_F(TestInputFileReader, testProcess)
{
    auto lineElements = std::vector<std::string>{"nstep", "=", "1000"};
    _inputFileReader->process(lineElements);
    EXPECT_TRUE(_inputFileReader->getKeywordSet(lineElements[0]));
    EXPECT_FALSE(_inputFileReader->getKeywordSet("timestep"));
    EXPECT_FALSE(_inputFileReader->getKeywordSet("notAValidKeyword"));
}

TEST_F(TestInputFileReader, testKeywordTwiceFails)
{
    auto lineElements = std::vector<std::string>{"nstep", "=", "1000"};
    _inputFileReader->process(lineElements);

    ASSERT_THROW_MSG(
        _inputFileReader->process(lineElements),
        exc::InputFileException,
        "Multiple keywords \"nstep\" in input file"
    );
}

TEST_F(TestInputFileReader, testRequiredKeywordsAreChecked)
{
    ASSERT_THROW_MSG(
        _inputFileReader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Missing keyword \"jobtype\" in input file"
    );

    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);

    ASSERT_THROW_MSG(
        _inputFileReader->validateInputConfiguration(_settings),
        exc::InputFileException,
        "Missing keyword \"start_file\" in input file"
    );
}

TEST_F(TestInputFileReader, testReadFileNotFound)
{
    std::string filename = "data/inputFileReader/inputFileNotFound.txt";
    _inputFileReader =
        std::make_unique<input::InputFileReader>(filename, _settings);
    ASSERT_THROW_MSG(
        _inputFileReader->read(),
        exc::InputFileException,
        "\"data/inputFileReader/inputFileNotFound.txt\" File not found"
    );
}

TEST_F(TestInputFileReader, testReadInputFileFunction)
{
    std::string filename = "data/inputFileReader/inputFile.txt";
    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);
    ASSERT_NO_THROW(input::readInputFile(filename, _settings));
}

TEST_F(TestInputFileReader, testReadInputFileReactionFieldMissingEpsilon)
{
    _fileName = "input_rf_missing_epsilon.in";
    {
        std::ofstream inputFile(_fileName);
        inputFile << "jobtype = mm-md;\n";
        inputFile << "integrator = v-verlet;\n";
        inputFile << "nstep = 1;\n";
        inputFile << "timestep = 0.2;\n";
        inputFile << "start_file = data/atomSection/testProcess.rst;\n";
        inputFile << "rcoulomb = 9.0;\n";
        inputFile << "long_range = reaction-field;\n";
    }

    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);

    ASSERT_THROW_MSG(
        input::readInputFile(_fileName, _settings),
        exc::InputFileException,
        "Missing required keyword \"rf_epsilon\" in input file: it must be "
        "set when the Coulomb long-range correction is set to "
        "\"reaction-field\"."
    );
}

TEST_F(TestInputFileReader, testReadInputFileReactionFieldWithEpsilon)
{
    _fileName = "input_rf_with_epsilon.in";
    {
        std::ofstream inputFile(_fileName);
        inputFile << "jobtype = mm-md;\n";
        inputFile << "integrator = v-verlet;\n";
        inputFile << "nstep = 1;\n";
        inputFile << "timestep = 0.2;\n";
        inputFile << "start_file = data/atomSection/testProcess.rst;\n";
        inputFile << "rcoulomb = 9.0;\n";
        inputFile << "long_range = reaction-field;\n";
        inputFile << "rf_epsilon = 80.0;\n";
    }

    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);
    ASSERT_NO_THROW(input::readInputFile(_fileName, _settings));
    EXPECT_EQ(
        _settings.potentialSettings.get_coulombLRType(),
        CoulombLongRangeType::REACTION_FIELD
    );
    EXPECT_EQ(_settings.potentialSettings.get_reactionFieldEpsilon(), 80.0);
}

TEST_F(TestInputFileReader, testAllKeywordsAcceptValidValue)
{
    std::vector<std::string> keywordsRef(0);
    std::vector<std::string> valuesRef(0);

    ::readKeywordList(
        "data/inputFileReader/keywordList.txt",
        keywordsRef,
        valuesRef
    );

    // "guff_path" is deprecated: its parse function always throws
    // regardless of the value given (see FilesInputParser::addGuffPathKey),
    // so it cannot be exercised by this "does a valid value get accepted"
    // check and is skipped here.
    const std::vector<std::string> keywordsToSkip = {"guff_path"};

    // the "integrator" key refuses to parse unless the current job type is
    // an MD job type (IntegratorInputParser::addIntegratorKey). Pin it
    // explicitly so this test does not depend on whatever job type a
    // previously run test left behind in the shared, static
    // GeneralSettings state.
    _settings.generalSettings.setJobtypeByUser(JobType::MM_MD);

    for (size_t i = 0; i < keywordsRef.size(); ++i)
    {
        const std::string &keyword = keywordsRef[i];
        const std::string &value   = valuesRef[i];

        if (std::ranges::find(keywordsToSkip, keyword) != keywordsToSkip.end())
            continue;

        SCOPED_TRACE(
            std::format("keyword \"{}\" with value \"{}\"", keyword, value)
        );

        EXPECT_NO_THROW(_inputFileReader->process(
            std::vector<std::string>{keyword, "=", value}
        ));

        EXPECT_TRUE(_inputFileReader->getKeywordSet(keyword));
    }
}

namespace
{
    class DestructionTrackingParser : public input::InputFileParser
    {
       private:
        bool *_destroyed;

       public:
        explicit DestructionTrackingParser(bool *destroyed);

        ~DestructionTrackingParser() override;

        MSTD_NO_COPY(DestructionTrackingParser);
        MSTD_NO_MOVE(DestructionTrackingParser);
    };

    DestructionTrackingParser::DestructionTrackingParser(bool *destroyed)
        : _destroyed(destroyed)
    {
    }

    DestructionTrackingParser::~DestructionTrackingParser()
    {
        *_destroyed = true;
    }
}   // namespace

/**
 * @brief parsers are owned through a pointer to the base class
 * (InputFileReader::_parsers), so deleting one has to destroy the derived
 * parser, otherwise it is undefined behaviour
 */
TEST(TestInputFileParserOwnership, derivedParserIsDestroyedThroughBasePointer)
{
    auto destroyed = false;

    std::unique_ptr<input::InputFileParser> parser =
        std::make_unique<DestructionTrackingParser>(&destroyed);

    EXPECT_FALSE(destroyed);

    parser.reset();

    EXPECT_TRUE(destroyed);
}
