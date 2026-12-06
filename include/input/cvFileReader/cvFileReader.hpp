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

    /**
     * @brief Reader for CV input files
     *
     * This class handles the reading and parsing of CV input files. It manages
     * the raw bias specifications and interacts with the CVSpecManager and
     * BiasSpecManager to register the parsed specifications.
     */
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
