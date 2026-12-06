#include "input/cvFileReader/cvFileReader.hpp"

#include <utility>

#include "cvs/cv/cvRegistry.hpp"
#include "input/cvFileReader/cvSection.hpp"

namespace input::cv
{
    /**
     * Constructor for CVFileReader.
     *
     * @param fileName The name of the file to be read.
     */
    CVFileReader::CVFileReader(std::string fileName)
        : BeginEndReader<ExceptionType::CVFileError>(std::move(fileName))
    {
        ::cv::CVSpecManager registry;
        _addSection(std::make_unique<CVSection>(registry));
    }

}   // namespace input::cv
