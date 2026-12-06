#include "input/cvFileReader/cvSection.hpp"

#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/cvRegistry.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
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
                "Line " + std::to_string(lineNumber) +
                " has fewer than 2 elements"
            );
        }

        const auto label = CVLabel(lineElements[0]);
        const auto typeOptional =
            CVTypeMeta::from_stringCaseInsensitive(lineElements[1]);

        if (!typeOptional.has_value())
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " has an invalid CV type: " + lineElements[1]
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
        std::string               key,
        CVType                    type
    ) const
    {
        std::string atomsKey;
        size_t      keyIndex = 0;
        for (size_t i = 0; i < lineElements.size(); ++i)
        {
            const auto keyStr =
                utilities::toLowerAndReplaceDashesCopy(lineElements[i]);
            if (keyStr.starts_with(utilities::toLowerAndReplaceDashesCopy(key)))
            {
                atomsKey = keyStr;
                keyIndex = i - 2;
                break;
            }
        }

        if (atomsKey.empty())
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " does not contain a valid key for " + key +
                " which is needed for CV type " + CVTypeMeta::toString(type)
            );
        }

        // remove key from line elements
        lineElements.erase(
            lineElements.begin() + static_cast<std::int64_t>(keyIndex)
        );

        return atomsKey;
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

        bool nAtomsValid = false;
        switch (type)
        {
            case CVType::Angle:
                if (atomIndices.size() == ::cv::AngleCV::nAtoms)
                    nAtomsValid = true;
                break;
            case CVType::Distance:
                if (atomIndices.size() == ::cv::DistanceCV::nAtoms)
                    nAtomsValid = true;
                break;
            case CVType::Dihedral:
                if (atomIndices.size() == ::cv::DihedralCV::nAtoms)
                    nAtomsValid = true;
                break;
        }
        if (!nAtomsValid)
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " does not contain the correct number of atom indices for CV "
                "type " +
                CVTypeMeta::toString(type)
            );
        }

        if (!lineElements.empty())
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " contains extra elements after parsing atom indices for CV "
                "type " +
                CVTypeMeta::toString(type)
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
    ) const
    {
        auto atomsKey = _parseKey(
            const_cast<std::vector<std::string> &>(lineElements),
            lineNumber,
            "atoms",
            type
        );

        atomsKey.replace(0, std::string("atoms").size(), "");

        // check if first character is a '=' and remove it if present
        if (!atomsKey.empty() && atomsKey[0] == '=')
        {
            atomsKey.erase(0, 1);
        }
        else
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " does not contain a valid '=' after the 'atoms' key for CV "
                "type " +
                CVTypeMeta::toString(type)
            );
        }

        // check if we have a structure like '1,2,3'
        if (atomsKey.empty())
        {
            throw exc::CVFileException(
                "Line " + std::to_string(lineNumber) +
                " does not contain any atom indices after the 'atoms=' key for "
                "CV type " +
                CVTypeMeta::toString(type)
            );
        }

        const auto             atomIndicesStr = atomsKey;
        std::vector<AtomIndex> atomIndices;
        size_t                 start = 0;
        while (start < atomIndicesStr.size())
        {
            size_t end = atomIndicesStr.find(',', start);
            if (end == std::string::npos)
            {
                end = atomIndicesStr.size();
            }
            const auto token = atomIndicesStr.substr(start, end - start);
            try
            {
                const auto atomIndex = std::stoul(token);
                if (atomIndex == 0)
                {
                    throw exc::CVFileException(
                        "Line " + std::to_string(lineNumber) +
                        " contains invalid atom index '0' for CV type " +
                        CVTypeMeta::toString(type) +
                        ". Atom indices are 1-based."
                    );
                }
                atomIndices.push_back(AtomIndex(atomIndex - 1));
            }
            catch (const exc::CVFileException &)
            {
                throw;
            }
            catch (const std::exception &)
            {
                throw exc::CVFileException(
                    "Line " + std::to_string(lineNumber) +
                    " contains invalid atom index '" + token +
                    "' for CV type " + CVTypeMeta::toString(type)
                );
            }
            start = end + 1;
        }

        return atomIndices;
    }

}   // namespace input::cv
