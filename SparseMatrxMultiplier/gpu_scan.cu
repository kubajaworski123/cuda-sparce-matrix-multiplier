#include "gpu_scan.h"

#include "device_buffer.h"

#include <climits>
#include <cstdio>

namespace {

const int kScanThreads = 256;
const int kScanItems = 2 * kScanThreads;  // każdy wątek obsługuje 2 elementy

// Scan fragmentu 512 elementów w pamięci współdzielonej (Blelloch).
// Sumę całego fragmentu zapisuje do blockSums[blockIdx.x] (o ile blockSums != nullptr).
__global__ void blockScanKernel(int64_t* data, int64_t n, int64_t* blockSums)
{
    __shared__ int64_t s[kScanItems];
    const int t = threadIdx.x;
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kScanItems;
    const int64_t i0 = base + t;
    const int64_t i1 = base + t + kScanThreads;

    // Odczyt łączony; elementy poza tablicą traktujemy jak zera.
    s[t] = (i0 < n) ? data[i0] : 0;
    s[t + kScanThreads] = (i1 < n) ? data[i1] : 0;

    // Up-sweep: drzewo sum częściowych, suma całości ląduje w ostatnim elemencie.
    int offset = 1;
    for (int d = kScanItems >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (t < d) {
            const int ai = offset * (2 * t + 1) - 1;
            const int bi = offset * (2 * t + 2) - 1;
            s[bi] += s[ai];
        }
        offset <<= 1;
    }

    if (t == 0) {
        if (blockSums != nullptr) {
            blockSums[blockIdx.x] = s[kScanItems - 1];
        }
        s[kScanItems - 1] = 0;
    }

    // Down-sweep: rozprowadzenie sum w dół drzewa daje scan wykluczający element.
    for (int d = 1; d < kScanItems; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (t < d) {
            const int ai = offset * (2 * t + 1) - 1;
            const int bi = offset * (2 * t + 2) - 1;
            const int64_t left = s[ai];
            s[ai] = s[bi];
            s[bi] += left;
        }
    }
    __syncthreads();

    if (i0 < n) {
        data[i0] = s[t];
    }
    if (i1 < n) {
        data[i1] = s[t + kScanThreads];
    }
}

// Dodaje do każdego fragmentu sumę wszystkich wcześniejszych fragmentów.
__global__ void addBlockOffsetsKernel(int64_t* data, int64_t n, const int64_t* blockOffsets)
{
    const int64_t offset = blockOffsets[blockIdx.x];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * kScanItems;
    for (int j = threadIdx.x; j < kScanItems; j += blockDim.x) {
        const int64_t i = base + j;
        if (i < n) {
            data[i] += offset;
        }
    }
}

}

bool gpuExclusiveScan(int64_t* data, int64_t n)
{
    if (n < 0 || (n > 0 && data == nullptr)) {
        fprintf(stderr, "gpuExclusiveScan: invalid arguments (n = %lld)\n", static_cast<long long>(n));
        return false;
    }
    if (n == 0) {
        return true;
    }

    const int64_t blocks = (n + kScanItems - 1) / kScanItems;
    if (blocks > INT_MAX) {
        fprintf(stderr, "gpuExclusiveScan: array too large (n = %lld)\n", static_cast<long long>(n));
        return false;
    }

    if (blocks == 1) {
        blockScanKernel<<<1, kScanThreads>>>(data, n, nullptr);
        return CUDA_CHECK(cudaGetLastError());
    }

    // scan każdego fragmentu, scan sum fragmentów (rekurencyjnie), korekta fragmentów.
    DeviceBuffer<int64_t> blockSums;
    if (!fitsInDeviceMemory(static_cast<uint64_t>(blocks) * sizeof(int64_t), "gpuExclusiveScan") ||
        !blockSums.allocate(static_cast<size_t>(blocks))) {
        return false;
    }
    blockScanKernel<<<static_cast<unsigned>(blocks), kScanThreads>>>(data, n, blockSums.data());
    if (!CUDA_CHECK(cudaGetLastError())) {
        return false;
    }
    if (!gpuExclusiveScan(blockSums.data(), blocks)) {
        return false;
    }
    addBlockOffsetsKernel<<<static_cast<unsigned>(blocks), kScanThreads>>>(data, n, blockSums.data());
    // blockSums zwalniane przy wyjściu: cudaFree czeka na zakończenie zleconych kerneli.
    return CUDA_CHECK(cudaGetLastError());
}
