#include "input/cvFileReader/cvSection.hpp"

#include <mstd/string/join.hpp>

#include "cvs/cv/cvRegistry.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "cvs/cv/cvUtils.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "selection.hpp"
#include "stringUtilities.hpp"
#include "strongTypes.hpp"

namespace input::cv
{
    std::string CVSection::getTitle() const { return "cvs"; }

    void CVSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.size() < 2)
        {
            throw exc::CVFileException(
                std::format("Line {} has fewer than 2 elements", lineNumber)
            );
        }

        const auto label = CVLabel(lineElements[0]);
        const auto typeOptional =
            CVTypeMeta::from_stringCaseInsensitive(lineElements[1]);

        if (!typeOptional.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {} has an invalid CV type: {}",
                    lineNumber,
                    lineElements[1]
                )
            );
        }
        const auto type = typeOptional.value();

        std::vector<std::string> clearedElements;
        for (size_t i = 2; i < lineElements.size(); ++i)
            clearedElements.push_back(lineElements[i]);

        switch (type)
        {
            case CVType::Angle:
            case CVType::Distance:
            case CVType::Dihedral:
                _registerAtomicCV(clearedElements, lineNumber, type, label);
                break;
        }
    }

    std::string CVSection::_parseKey(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        const std::string        &key,
        CVType                    type
    )
    {
        const auto iter = std::ranges::find_if(
            lineElements,
            [&](const std::string &token)
            {
                const auto equalPos = token.find('=');
                return equalPos != std::string::npos &&
                       utilities::toLowerAndReplaceDashesCopy(
                           token.substr(0, equalPos)
                       ) == key;
            }
        );

        if (iter == lineElements.end())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {} does not contain the key '{}' which is needed for "
                    "CV type {}",
                    lineNumber,
                    std::string(key),
                    CVTypeMeta::toString(type)
                )
            );
        }

        auto value = iter->substr(iter->find('=') + 1);
        lineElements.erase(iter);

        if (value.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: key '{}' has no value",
                    lineNumber,
                    std::string(key)
                )
            );
        }

        return value;
    }

    void CVSection::_registerAtomicCV(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        CVType                    type,
        const CVLabel            &label
    ) const
    {
        const auto atomIndices =
            _parseAtomIndices(lineElements, lineNumber, type);

        if (atomIndices.size() != ::cv::getNumberOfAtoms(type))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {} does not contain the correct number of atom "
                    "indices for CV type {}. Expected {}. Found {}.",
                    lineNumber,
                    CVTypeMeta::toString(type),
                    ::cv::getNumberOfAtoms(type),
                    atomIndices.size()
                )
            );
        }

        for (size_t first = 0; first < atomIndices.size(); ++first)
        {
            for (size_t second = first + 1; second < atomIndices.size();
                 ++second)
            {
                if (atomIndices[first] == atomIndices[second])
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: atom {} appears more than once in CV "
                            "'{}'",
                            lineNumber,
                            atomIndices[first].get() + 1,
                            label.get()
                        )
                    );
                }
            }
        }

        if (!lineElements.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {} contains extra elements after parsing atom "
                    "indices for CV type {}. Extra elements are:",
                    lineNumber,
                    CVTypeMeta::toString(type),
                    mstd::join(lineElements, ", ")
                )
            );
        }

        // At this point, all line elements have been successfully parsed and
        // validated. The function has ensured that the correct number of atom
        // indices are present and that there are no extra elements remaining in
        // the line.
        ::cv::CVSpec spec{
            .label       = label,
            .type        = type,
            .atomIndices = atomIndices
        };
        _registry->addCVSpec(spec);
    }

    std::vector<AtomIndex> CVSection::_parseAtomIndices(
        std::vector<std::string> &lineElements,
        size_t                    lineNumber,
        CVType                    type
    )
    {
        const auto atomsValue =
            _parseKey(lineElements, lineNumber, "atoms", type);
        const auto selection = utilities::parseIndexList(atomsValue);

        if (selection.error != SelectionError::None)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid atom indices '{}' for CV type {}: {}",
                    lineNumber,
                    atomsValue,
                    CVTypeMeta::toString(type),
                    utilities::describeSelectionError(
                        selection.error,
                        atomsValue
                    )
                )
            );
        }

        std::vector<AtomIndex> atomIndices;
        atomIndices.reserve(selection.indices.size());

        for (const auto index : selection.indices)
        {
            if (index < 1)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: atom index {} is invalid, indices are "
                        "1-based",
                        lineNumber,
                        index
                    )
                );
            }
            atomIndices.emplace_back(static_cast<size_t>(index) - 1);
        }

        return atomIndices;
    }

}   // namespace input::cv
