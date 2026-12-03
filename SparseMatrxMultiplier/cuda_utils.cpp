#include "cuda_utils.h"

#include <cstdio>

bool checkCuda(cudaError_t err, const char* expr, const char* file, int line)
{
    if (err == cudaSuccess) {
        return true;
    }
    fprintf(stderr, "CUDA error %d (%s) in %s\n  at %s:%d\n",
            static_cast<int>(err), cudaGetErrorString(err), expr, file, line);
    // Usuwa błąd z "ostatniego błędu", żeby nie został przypisany kolejnemu wywołaniu.
    cudaGetLastError();
    return false;
}

bool initDevice()
{
    int count = 0;
    if (!CUDA_CHECK(cudaGetDeviceCount(&count))) {
        return false;
    }
    if (count == 0) {
        fprintf(stderr, "initDevice: no CUDA device found\n");
        return false;
    }

    const int device = 0;
    cudaDeviceProp prop;
    if (!CUDA_CHECK(cudaGetDeviceProperties(&prop, device))) {
        return false;
    }
    // Program jest kompilowany dla sm_75 i nowszych; starsze karty nie wykonają kerneli.
    if (prop.major < 7 || (prop.major == 7 && prop.minor < 5)) {
        fprintf(stderr, "initDevice: GPU '%s' has compute capability %d.%d, at least 7.5 is required\n",
                prop.name, prop.major, prop.minor);
        return false;
    }

    if (!CUDA_CHECK(cudaSetDevice(device))) {
        return false;
    }
    // cudaFree(nullptr) wymusza utworzenie kontekstu CUDA już teraz.
    if (!CUDA_CHECK(cudaFree(nullptr))) {
        return false;
    }

    size_t freeBytes = 0, totalBytes = 0;
    if (!CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes))) {
        return false;
    }
    printf("GPU: %s, compute capability %d.%d, %d SMs, %.0f MB memory (%.0f MB free)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           totalBytes / 1048576.0, freeBytes / 1048576.0);
    return true;
}

bool fitsInDeviceMemory(uint64_t bytes, const char* what)
{
    size_t freeBytes = 0, totalBytes = 0;
    if (!CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes))) {
        fprintf(stderr, "%s: cannot query free GPU memory\n", what);
        return false;
    }

    const uint64_t limit = static_cast<uint64_t>(freeBytes) / 10 * 9;
    if (bytes > limit) {
        fprintf(stderr, "%s: needs %.1f MB of GPU memory, but only %.1f MB is safely available (90%% of %.1f MB free)\n",
                what, bytes / 1048576.0, limit / 1048576.0, freeBytes / 1048576.0);
        return false;
    }
    return true;
}
