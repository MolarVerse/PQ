#ifndef INPUT__CV_FILE_READER__CV_FILE_READER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_READER_HPP

#include <fstream>
#include <string>

namespace cv
{
    class CVSpecManager;
}   // namespace cv

namespace input::cv
{
    class CVFileSection;

    class CVFileReader
    {
       private:
        std::string   _filename;
        std::ifstream _fp;

        std::vector<std::unique_ptr<CVFileSection>> _sections;

       public:
        explicit CVFileReader(std::string filename);
        ~CVFileReader();

        void read(::cv::CVSpecManager &registry);

        [[nodiscard]]
        CVFileSection *determineSection(
            const std::vector<std::string> &lineElements
        );

        void deleteSection(const CVFileSection *section);
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_READER_HPP
