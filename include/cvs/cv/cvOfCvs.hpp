#ifndef CVS__CV__CV_OF_CVS_HPP
#define CVS__CV__CV_OF_CVS_HPP

#include "cachedCollectiveVariable.hpp"
#include "cvs/cv/collectiveVariable.hpp"

namespace cv
{

    template <typename Q, typename CV>
    class CVofCV : public CachedCollectiveVariable<Q>
    {
       public:
        using underlyingCVType      = CV;
        using underlyingCVValueType = typename CV::value_type;
        using CVs =
            std::vector<mstd::Ref<CollectiveVariable<underlyingCVValueType>>>;

        static constexpr bool isCVofCV = true;

       private:
        CVs _cvs;

       public:
        explicit CVofCV(
            const std::vector<
                mstd::Ref<CollectiveVariable<underlyingCVValueType>>> &cvs,
            const CVLabel                                             &cvLabel,
            const CVofCVSettings                                      &settings
        );

       protected:
        INTERNAL_GETTER(_cvs);
    };

}   // namespace cv

#ifndef CVS__CV__CV_OF_CVS_TPP
#include "cvOfCvs.tpp"
#endif   // CVS__CV__CV_OF_CVS_TPP

#endif   // CVS__CV__CV_OF_CVS_HPP
