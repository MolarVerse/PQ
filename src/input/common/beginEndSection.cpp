#include "input/common/beginEndSection.hpp"

#include "exceptions.hpp"
#include "stringUtilities.hpp"

namespace input
{
    template <ExceptionType Exception>
    BeginEndSection<Exception>::BeginEndSection(std::string fileName)
        : _fileName(std::move(fileName))
    {
    }

    template <ExceptionType Exception>
    void BeginEndSection<Exception>::process(
        const std::vector<std::string> &lineElements,
        size_t                         &lineNumber,
        std::fstream                   &filePointer
    )
    {
        _processHeader(lineElements, lineNumber);

        if (_isHeaderOnly())
            return;

        std::string line;
        auto        endedNormal = false;

        while (getline(filePointer, line))
        {
            line                = utilities::removeComments(line, "#");
            const auto elements = utilities::splitString(line);

            if (elements.empty())
            {
                ++lineNumber;
                continue;
            }

            if (utilities::toLowerCopy(elements[0]) == "end")
            {
                ++lineNumber;
                endedNormal = true;
                break;
            }

            _processSection(elements, lineNumber);

            ++lineNumber;
        }

        _endedNormally(endedNormal);
    }

    /**
     * @brief Default implementation for processing a section
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     *
     * @throws exc::InternalException if the section is not header only
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_processSection(
        const std::vector<std::string> & /*lineElements*/,
        size_t /*lineNumber*/
    ) const
    {
        if (!_isHeaderOnly())
        {
            throw exc::InternalException(
                "Section " + getTitle() + " encountered in file " + _fileName +
                ", but it is not a header only section!"
            );
        }
    }

    /**
     * @brief Throws a critical exception if the section did not end normally
     *
     * @param endedNormally Indicates whether the section ended normally
     * @param fileName Name of the file being processed
     *
     * @throws exc::CriticalException<Exception> if the section ended abnormally
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_endedNormally(bool endedNormally) const
    {
        if (!endedNormally)
        {
            throw exc::CriticalException<Exception>(
                "Section " + getTitle() + " section ended abnormally in file " +
                _fileName + "!"
            );
        }
    }

    /**
     * @brief Processes the header of the section
     *
     * @param lineElements Elements of the current line
     * @param lineNumber Current line number
     * @param fileName Name of the file being processed
     *
     * @return false implies that this is not a header only section
     * @return true implies that this is a header only section
     *
     * @throws exc::CriticalException<Exception> if the expected section is not
     * found
     */
    template <ExceptionType Exception>
    void BeginEndSection<Exception>::_processHeader(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (_isHeaderOnly())
        {
            throw exc::InternalException(
                "Header only section " + getTitle() + " encountered in file " +
                _fileName + "!"
            );
        }

        if (lineElements.empty() ||
            utilities::toLowerAndReplaceDashesCopy(lineElements[0]) !=
                getTitle())
        {
            throw exc::CriticalException<Exception>(
                "Expected section " + getTitle() + " not found at line " +
                std::to_string(lineNumber) + " in file " + _fileName + "!"
            );
        }
    }

    /**
     * @brief Indicates whether the section is header only
     *
     * @return true if the section is header only, false otherwise
     */
    template <ExceptionType Exception>
    bool BeginEndSection<Exception>::_isHeaderOnly() const
    {
        return false;
    }

    template class BeginEndSection<ExceptionType::ParameterFileError>;
    template class BeginEndSection<ExceptionType::TopologyError>;
    template class BeginEndSection<ExceptionType::InternalError>;

}   // namespace input
