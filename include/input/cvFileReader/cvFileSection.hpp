#ifndef INPUT__CV_FILE_READER__CV_FILE_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_SECTION_HPP

#include <string>

namespace cv
{
    class CVSpecManager;
}   // namespace cv

namespace input::cv
{
    class CVFileSection
    {
       public:
        virtual ~CVFileSection() = default;

        [[nodiscard]]
        virtual std::string getKey() const = 0;

        virtual void process(
            const std::vector<std::string> &lineElements,
            size_t                         &lineNumber,
            ::cv::CVSpecManager            &registry,
            std::ifstream                  &filePointer
        ) = 0;
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_SECTION_HPP
