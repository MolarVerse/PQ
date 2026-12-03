#ifndef INPUT__CV_FILE_READER__CV_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_SECTION_HPP

#include <string>

#include "cvFileSection.hpp"

namespace input::cv
{
    class CVSection : public CVFileSection
    {
       public:
        [[nodiscard]]
        std::string getKey() const override;

        void process(
            const std::vector<std::string> &lineElements,
            size_t                         &lineNumber,
            ::cv::CVSpecManager            &registry,
            std::ifstream                  &filePointer
        ) override;
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_SECTION_HPP
