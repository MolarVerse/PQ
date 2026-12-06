#ifndef INPUT__CV_FILE_READER__CV_FILE_READER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_READER_HPP

#include <mstd/types.hpp>

#include "exceptionTypes.hpp"
#include "input/common/beginEndReader.hpp"

namespace cv
{
    class CVSpecManager;
    class BiasSpecManager;
}   // namespace cv

namespace input::cv
{
    class RawBiasSpecManager;

    class CVFileReader : public BeginEndReader<ExceptionType::CVFileError>
    {
        std::unique_ptr<RawBiasSpecManager> _rawBiasSpecManager;
        mstd::Ref<::cv::CVSpecManager>      _cvSpecManager;

       public:
        CVFileReader(
            const std::string   &filename,
            ::cv::CVSpecManager &cvSpecManager
        );
        ~CVFileReader() override;

        void read(::cv::BiasSpecManager &biasSpecManager);

       private:
        void _finalize(::cv::BiasSpecManager &biasSpecManager);
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_READER_HPP
