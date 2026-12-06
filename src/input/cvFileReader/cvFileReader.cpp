#include "input/cvFileReader/cvFileReader.hpp"

#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/biasSection.hpp"
#include "input/cvFileReader/cvSection.hpp"
#include "input/cvFileReader/utils.hpp"
#include "units.hpp"

namespace input::cv
{
    /**
     * Constructor for CVFileReader.
     *
     * @param fileName The name of the file to be read.
     */
    CVFileReader::CVFileReader(
        const std::string   &fileName,
        ::cv::CVSpecManager &cvSpecManager
    )
        : BeginEndReader<ExceptionType::CVFileError>(fileName),
          _rawBiasSpecManager(std::make_unique<RawBiasSpecManager>()),
          _cvSpecManager(cvSpecManager)
    {
        _addSection(std::make_unique<CVSection>(fileName, cvSpecManager));
        _addSection(
            std::make_unique<BiasSection>(fileName, *_rawBiasSpecManager)
        );
    }

    CVFileReader::~CVFileReader() = default;

    void CVFileReader::read(::cv::BiasSpecManager &biasSpecManager)
    {
        BeginEndReader<ExceptionType::CVFileError>::read();
        _finalize(biasSpecManager);
    }

    void CVFileReader::_finalize(::cv::BiasSpecManager &biasSpecManager)
    {
        const auto biases = _rawBiasSpecManager->getSpecs();

        for (const auto &bias : biases)
        {
            std::visit(
                [&](auto &&arg)
                {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr (std::is_same_v<T, RawHarmonicSpec>)
                    {
                        const auto cvSpecOpt =
                            _cvSpecManager->getCVSpec(arg.cv);
                        if (cvSpecOpt.has_value())
                        {
                            const auto &cvSpec = cvSpecOpt.value();
                            switch (cvSpec.type)
                            {
                                case CVType::Distance:
                                {
                                    biasSpecManager.add(
                                        ::cv::HarmonicSpec<Distance>{
                                            arg.cv,
                                            arg.target * angstrom,
                                            arg.k * kcal_per_mol /
                                                (angstrom * angstrom)
                                        }
                                    );
                                    break;
                                }
                                case CVType::Angle:
                                case CVType::Dihedral:
                                {
                                    biasSpecManager.add(
                                        ::cv::HarmonicSpec<Angle>{
                                            arg.cv,
                                            arg.target * deg,
                                            arg.k * kcal_per_mol / (rad * rad)
                                        }
                                    );
                                    break;
                                }
                            }
                        }
                        else
                        {
                            throw exc::CVFileException(
                                std::format(
                                    "CV {} not found in registry for bias in "
                                    "line {}",
                                    arg.cv.toString(),
                                    arg.lineNumber
                                )
                            );
                        }
                    }
                },
                bias
            );
        }
    }

}   // namespace input::cv
