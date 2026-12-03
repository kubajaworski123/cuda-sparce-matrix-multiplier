#include "gpu_spmv.h"

#include <cstdio>

namespace {

const int kBlockSize = 256;

// Pełna maska warpa: w każdym shufflu biorą udział wszystkie 32 wątki.
const unsigned kFullMask = 0xffffffffu;

// y = A * x, grupa G wątków na wiersz.
template <int G>
__global__ void spmvCsrKernel(int32_t rows,
                              const int32_t* __restrict__ rowPtr,
                              const int32_t* __restrict__ colInd,
                              const float* __restrict__ values,
                              const float* __restrict__ x,
                              float* __restrict__ y)
{
    static_assert(G >= 1 && G <= 32 && (G & (G - 1)) == 0, "G must be a power of two in [1, 32]");

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t row = tid / G;
    const uint32_t threadNumInGroup = threadIdx.x % G;  // numer wątku w grupie

    float sum = 0.0f;
    if (row < rows) {
        // Bez znaku: k + G nie przepełni się nawet dla nnz bliskiego INT32_MAX.
        const uint32_t begin = static_cast<uint32_t>(rowPtr[row]);
        const uint32_t end = static_cast<uint32_t>(rowPtr[row + 1]);
        // Wątki grupy czytają kolejne elementy wiersza -> odczyty colInd i values są łączone.
        // x czytamy przez cache tylko do odczytu (__ldg)
        for (uint32_t k = begin + threadNumInGroup; k < end; k += G) {
            sum += values[k] * __ldg(&x[colInd[k]]);
        }
    }
    for (int offset = G / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(kFullMask, sum, offset, G);
    }

    if (row < rows && threadNumInGroup == 0) {
        y[row] = sum;
    }
}

template <int G>
bool launchSpmv(const CsrDevice& A, const float* x, float* y)
{
    const int64_t threads = static_cast<int64_t>(A.rows) * G;
    const int64_t blocks = (threads + kBlockSize - 1) / kBlockSize; 
    spmvCsrKernel<G><<<static_cast<unsigned>(blocks), kBlockSize>>>(
        A.rows, A.rowPtr.data(), A.colInd.data(), A.values.data(), x, y);
    return CUDA_CHECK(cudaGetLastError());
}

} 

bool isValidSpmvGroup(int32_t group)
{
    return group == 0 || group == 1 || group == 2 || group == 4 || group == 8 || group == 16 || group == 32;
}

int32_t chooseSpmvGroup(int32_t rows, int32_t nnz)
{
    if (rows <= 0 || nnz <= 0) {
        return 1;
    }
    const double avg = static_cast<double>(nnz) / rows;
    // Największa potęga dwójki nie większa niż połowa średniej długości wiersza, w [1, 32]: Próg dobrany pomiarami
    int32_t g = 1;
    while (g < 32 && 2.0 * g <= avg / 2.0) {
        g *= 2;
    }
    return g;
}

bool gpuSpmv(const CsrDevice& A, const DeviceBuffer<float>& x, DeviceBuffer<float>& y,
             int32_t group, int32_t* usedGroup)
{
    const char* what = "gpuSpmv";
    if (A.rows < 0 || A.cols < 0 || A.nnz < 0 ||
        A.rowPtr.size() != static_cast<size_t>(A.rows) + 1 ||
        A.colInd.size() != static_cast<size_t>(A.nnz) ||
        A.values.size() != static_cast<size_t>(A.nnz)) {
        fprintf(stderr, "%s: matrix A has inconsistent size\n", what);
        return false;
    }
    if (x.size() != static_cast<size_t>(A.cols)) {
        fprintf(stderr, "%s: x has %zu elements, expected A.cols = %d\n", what, x.size(), A.cols);
        return false;
    }
    if (y.size() != static_cast<size_t>(A.rows)) {
        fprintf(stderr, "%s: y has %zu elements, expected A.rows = %d\n", what, y.size(), A.rows);
        return false;
    }
    if (!isValidSpmvGroup(group)) {
        fprintf(stderr, "%s: invalid group size %d (expected 0, 1, 2, 4, 8, 16 or 32)\n", what, group);
        return false;
    }

    const int32_t g = (group == 0) ? chooseSpmvGroup(A.rows, A.nnz) : group;
    if (usedGroup != nullptr) {
        *usedGroup = g;
    }
    // Brak wierszy
    if (A.rows == 0) {
        return true;
    }

    const float* xp = x.data();
    float* yp = y.data();
    bool launched = false;
    switch (g) {
    case 1:  launched = launchSpmv<1>(A, xp, yp);  break;
    case 2:  launched = launchSpmv<2>(A, xp, yp);  break;
    case 4:  launched = launchSpmv<4>(A, xp, yp);  break;
    case 8:  launched = launchSpmv<8>(A, xp, yp);  break;
    case 16: launched = launchSpmv<16>(A, xp, yp); break;
    case 32: launched = launchSpmv<32>(A, xp, yp); break;
    }
    if (!launched) {
        return false;
    }
    return CUDA_CHECK(cudaDeviceSynchronize());
}
