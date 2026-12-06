#ifndef INPUT__CV_FILE_READER__CV_FILE_READER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_READER_HPP

#include "exceptionTypes.hpp"
#include "input/common/beginEndReader.hpp"

namespace cv
{
    class CVSpecManager;
}   // namespace cv

namespace input::cv
{
    class CVFileSection;

    class CVFileReader : public BeginEndReader<ExceptionType::CVFileError>
    {
       public:
        CVFileReader(std::string filename);
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_READER_HPP
