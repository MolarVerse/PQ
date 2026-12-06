#ifndef INPUT__CV_FILE_READER__BIAS_SECTION_HPP
#define INPUT__CV_FILE_READER__BIAS_SECTION_HPP

#include <mstd/types.hpp>
#include <vector>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

namespace cv
{
    class BiasSpecManager;
}   // namespace cv

namespace input::cv
{
    class BiasSection : public BeginEndSection<ExceptionType::CVFileError>
    {
       private:
        mstd::Ref<::cv::BiasSpecManager> _registry;

       public:
        BiasSection(std::string fileName, ::cv::BiasSpecManager &registry);

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _parseHarmonicBias(
            std::unordered_map<std::string, std::string> keyValueMap,
            size_t                                       lineNumber
        ) const;
    };

}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__BIAS_SECTION_HPP
