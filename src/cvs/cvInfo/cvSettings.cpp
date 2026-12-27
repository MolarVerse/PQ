#include "cvs/cvInfo/cvSettings.hpp"

namespace cv
{
    /**
     * @brief Constructs an AtomicCVSettings object with the given atom indices.
     *
     * @param atomIndices_ The indices of the atoms involved in the CV.
     */
    AtomicCVSettings::AtomicCVSettings(
        const std::vector<GlobalAtomIndex> &atomIndices_
    )
        : atomIndices(atomIndices_)
    {
    }

    /**
     * @brief Constructs a MassWeightedSettings object with the given mass
     * weighting flag.
     *
     * @param massWeighted_ Indicates whether the CV should be mass-weighted.
     */
    MassWeightedSettings::MassWeightedSettings(bool massWeighted_)
        : massWeighted(massWeighted_)
    {
    }

    /**
     * @brief Constructs a CVofCVSettings object with the given CV labels.
     *
     * @param cvs_ The labels of the CVs involved in the CV of CV.
     */
    CVofCVSettings::CVofCVSettings(const std::vector<CVLabel> &cvs_) : cvs(cvs_)
    {
    }

    /**
     * @brief Constructs a GyrationRadiusSettings object with the given atom
     * indices.
     *
     * @param atomIndices_ The indices of the atoms involved in the gyration
     * radius calculation.
     */
    GyrationRadiusSettings::GyrationRadiusSettings(
        bool                                massWeighted_,
        const std::vector<GlobalAtomIndex> &atomIndices_
    )
        : MassWeightedSettings(massWeighted_), AtomicCVSettings(atomIndices_)
    {
    }
}   // namespace cv
