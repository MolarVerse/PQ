#include "input/cvFileReader/cvFileReader.hpp"

#include "cvs/cv/cvRegistry.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/cvSection.hpp"
#include "stringUtilities.hpp"

namespace input::cv
{
    /**
     * Constructor for CVFileReader.
     *
     * @param filename The name of the file to be read.
     */
    CVFileReader::CVFileReader(std::string filename)
        : _filename(std::move(filename))
    {
        _fp.open(_filename);

        if (!_fp.is_open())
        {
            throw exc::CVFileException("Failed to open file: " + _filename);
        }

        _sections.push_back(std::make_unique<CVSection>());
    }

    CVFileReader::~CVFileReader() = default;

    void CVFileReader::read(::cv::CVSpecManager &registry)
    {
        std::string line;
        size_t      lineNumber = 1;

        while (getline(_fp, line))
        {
            line              = utilities::removeComments(line, "#");
            auto lineElements = utilities::splitString(line);

            if (lineElements.empty())
            {
                ++lineNumber;
                continue;
            }

            auto *section = determineSection(lineElements);
            ++lineNumber;
            section->process(lineElements, lineNumber, registry, _fp);

            deleteSection(section);
        }
    }

    CVFileSection *CVFileReader::determineSection(
        const std::vector<std::string> &lineElements
    )
    {
        const auto iterStart = _sections.begin();
        const auto iterEnd   = _sections.end();

        for (auto section = iterStart; section != iterEnd; ++section)
            if ((*section)->getKey() ==
                utilities::toLowerAndReplaceDashesCopy(lineElements[0]))
                return (*section).get();

        throw exc::ParameterFileException(
            "Unknown or already parsed keyword \"" + lineElements[0] +
            "\" in parameter file"
        );
    }

    /**
     * @brief deletes section from _sections
     *
     * @param section
     */
    void CVFileReader::deleteSection(const CVFileSection *section)
    {
        auto sectionIsEqual = [section](auto &sectionUniquePtr)
        { return sectionUniquePtr.get() == section; };

        const auto result = std::ranges::find_if(_sections, sectionIsEqual);
        _sections.erase(result);
    }

}   // namespace input::cv
