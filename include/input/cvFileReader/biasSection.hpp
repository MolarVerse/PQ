#ifndef INPUT__CV_FILE_READER__BIAS_SECTION_HPP
#define INPUT__CV_FILE_READER__BIAS_SECTION_HPP

#include <mstd/types.hpp>
#include <vector>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

namespace input::cv
{
    class RawBiasSpecManager;

    /**
     * @brief Section handler for bias specifications in CV input files
     *
     * This class is responsible for parsing and processing the bias section
     * of a CV input file. It interacts with the RawBiasSpecManager to register
     * the parsed bias specifications.
     */
    class BiasSection : public BeginEndSection<ExceptionType::CVFileError>
    {
       private:
        mstd::Ref<RawBiasSpecManager> _registry;

       public:
        BiasSection(std::string fileName, RawBiasSpecManager &registry);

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

        template <typename T>
        [[nodiscard]]
        T _getKeyValueAndErase(
            std::unordered_map<std::string, std::string> &keyValueMap,
            const std::string                            &key,
            const std::string                            &context,
            size_t                                        lineNumber
        ) const;
    };

}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__BIAS_SECTION_HPP
