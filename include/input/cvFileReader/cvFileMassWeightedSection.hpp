#ifndef INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP
#define INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Handles the mass-weighted section of the CV input file.
     *
     * This class provides functionality to parse and validate the mass-weighted
     * specification within a CV input file.
     */
    class CVFileMassWeightedSection
    {
       public:
        static void parseMassWeighting(
            RawCVSpec         &rawCV,
            const std::string &value
        );

        static void checkMassWeighting(RawCVSpec &rawCV);
    };
}   // namespace input::cv

#endif   // INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP
