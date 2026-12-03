#include "host_memory.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>

bool fitsInHostMemory(uint64_t bytes, const char* what)
{
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        fprintf(stderr, "%s: cannot query available memory (GlobalMemoryStatusEx failed)\n", what);
        return false;
    }

    // Zostawiamy 20% wolnej pamięci
    const uint64_t limit = status.ullAvailPhys / 10 * 8;
    if (bytes > limit) {
        fprintf(stderr, "%s: needs %.1f MB, but only %.1f MB is safely available (80%% of %.1f MB free RAM)\n",
                what, bytes / 1048576.0, limit / 1048576.0, status.ullAvailPhys / 1048576.0);
        return false;
    }
    return true;
}
