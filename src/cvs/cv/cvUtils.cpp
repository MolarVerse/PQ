#include "cvs/cv/cvUtils.hpp"

#include "cvs/cv/angleCV.hpp"
#include "cvs/cv/dihedralCV.hpp"
#include "cvs/cv/distanceCV.hpp"

namespace cv
{
    /**
     * @brief Get the number of atoms associated with a given collective
     * variable type.
     *
     * @param type The type of collective variable.
     * @return size_t The number of atoms involved in the collective variable.
     */
    [[nodiscard]]
    size_t getNumberOfAtoms(CVType type)
    {
        switch (type)
        {
            case CVType::Distance: return DistanceCV::nAtoms;
            case CVType::Angle: return AngleCV::nAtoms;
            case CVType::Dihedral: return DihedralCV::nAtoms;
        }

        std::unreachable();
    }
}   // namespace cv
