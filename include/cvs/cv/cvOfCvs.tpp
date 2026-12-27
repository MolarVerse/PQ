#ifndef CVS__CV__CV_OF_CVS_TPP
#define CVS__CV__CV_OF_CVS_TPP

#include "cvs/cv/cvOfCvs.hpp"

namespace cv
{
    /**
     * Constructor for CVofCV.
     *
     * @param cvs The underlying collective variables.
     * @param cvLabel The label for this CVofCV.
     * @param settings The settings for this CVofCV.
     */
    template <typename Q, typename CV>
    CVofCV<Q, CV>::CVofCV(
        const typename CVofCV<Q, CV>::CVs &cvs,
        const CVLabel                     &cvLabel,
        const CVofCVSettings              &settings
    )
        : CachedCollectiveVariable<Q>(cvLabel, settings), _cvs(cvs)
    {
    }

}   // namespace cv

#endif   // CVS__CV__CV_OF_CVS_TPP
