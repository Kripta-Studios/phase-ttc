/* One pass over a native packet, with the same raster and clipping as data.py. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
EXPORT int raster_counts(const int32_t *x, const int32_t *y, const int8_t *p,
                         size_t n, const uint8_t *lut, uint16_t *counts, uint8_t *out) {
    const size_t cells = 2u*180u*320u;
    memset(counts, 0, cells*sizeof(*counts));
    for (size_t i=0; i<n; ++i) {
        if ((uint32_t)x[i]>=1280u || (uint32_t)y[i]>=720u) return 1;
        size_t cell = (((p[i]>0)*180u + ((uint32_t)y[i]>>2))*320u) + ((uint32_t)x[i]>>2);
        if (counts[cell]<1023u) ++counts[cell];
    }
    for (size_t j=0; j<cells; ++j) out[j]=lut[counts[j]];
    return 0;
}

#ifdef _OPENMP
#include <omp.h>
/* Four disjoint histograms avoid atomics for repeated hot pixels. */
EXPORT int raster_counts_parallel(const int32_t *x, const int32_t *y, const int8_t *p,
        size_t n, const uint8_t *lut, uint16_t *scratch, uint8_t *out) {
    const size_t cells=2u*180u*320u;
    int invalid=0;
    memset(scratch,0,4*cells*sizeof(*scratch));
    #pragma omp parallel num_threads(4) reduction(|:invalid)
    {
        uint16_t *local=scratch+omp_get_thread_num()*cells;
        #pragma omp for schedule(static)
        for (size_t i=0;i<n;++i) {
            if ((uint32_t)x[i]>=1280u || (uint32_t)y[i]>=720u) {
                invalid=1;
                continue;
            }
            size_t k=(((p[i]>0)*180u+((uint32_t)y[i]>>2))*320u)+((uint32_t)x[i]>>2);
            if (local[k]<1023u) ++local[k];
        }
        #pragma omp for schedule(static)
        for (size_t j=0;j<cells;++j) {
            unsigned v=scratch[j]+scratch[cells+j]+scratch[2*cells+j]+scratch[3*cells+j];
            out[j]=lut[v<1023u?v:1023u];
        }
    }
    return invalid;
}
#endif
