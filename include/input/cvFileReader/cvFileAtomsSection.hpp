#ifndef INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP

#include "strongTypes.hpp"

namespace cv
{
    struct CVAtomsRestrictions;
}   // namespace cv

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Handles the atoms section of the CV input file.
     *
     * This class provides functionality to check and validate the atoms
     * defined within a CV specification.
     */
    class CVFileAtomsSection
    {
       public:
        static void checkAtoms(const RawCVSpec &rawCVSpec);

        static void parseAtomIndices(
            RawCVSpec         &rawCV,
            const std::string &value
        );

       private:
        static void _checkNumberOfAtoms(
            const RawCVSpec                    &rawCVSpec,
            const std::vector<GlobalAtomIndex> &atoms,
            const ::cv::CVAtomsRestrictions    &restrictions
        );

        static void _checkDuplicatedAtoms(
            const RawCVSpec                    &rawCVSpec,
            const std::vector<GlobalAtomIndex> &atoms,
            const ::cv::CVAtomsRestrictions    &restrictions
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP
