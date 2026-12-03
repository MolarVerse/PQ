#include "input/cvFileReader/cvSection.hpp"

#include <fstream>

namespace input::cv
{
    std::string CVSection::getKey() const { return "CVS"; }

    void CVSection::process(
        const std::vector<std::string> &lineElements,
        size_t                         &lineNumber,
        ::cv::CVSpecManager            &registry,
        std::ifstream                  &filePointer
    )
    {
        while (getline(filePointer, lineElements[0]))
        {
            ++lineNumber;
            // Process the line elements here
        }
    }

}   // namespace input::cv
