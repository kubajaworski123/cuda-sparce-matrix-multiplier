#include "gpu_spgemm.h"

#include "gpu_scan.h"

#include <climits>
#include <cstdio>
#include <utility>

namespace {

const int kThreads = 256;                        
const int kWarpSize = 32;
const int kWarpsPerBlock = kThreads / kWarpSize;  
const unsigned kFullMask = 0xffffffffu;

// Pusty slot tablicy haszującej. Indeks kolumny jest < cols <= INT32_MAX, więc nie koliduje z kolumną,
// a przy sortowaniu rosnącym puste sloty trafiają na koniec tablicy.
const int32_t kEmpty = INT32_MAX;

// Kosz "warp": wiersze o liczbie iloczynów P <= 256. Różnych kolumn jest wtedy najwyżej 256,
// więc tablica 512 slotów wypełnia się najwyżej w połowie.
const int kWarpMaxProducts = 256;
const int kWarpTableSize = 512;

// Kosz "blok": P > 256. Tablica 4096 slotów; wiersz o ponad 2048 różnych kolumnach
// przechodzi do ścieżki gęstej (żeby tablica nie wypełniła się powyżej ~56%).
const int kBlockTableSize = 4096;
const int kBlockMaxNnz = 2048;

const int kBinWarp = 0;
const int kBinBlock = 1;
const int kBinCount = 2;

// Indeksy w buforze liczników.
const int kCounterWarp = 0;
const int kCounterBlock = 1;
const int kCounterDense = 2;
const int kCounterTotal = 3;

// Tablica haszująca w pamięci współdzielonej (adresowanie otwarte, próbkowanie liniowe)
// Mnożenie przez stałą Knutha miesza bity, a xor z górną połową przenosi je do dolnych bitów,
// które wybiera maska. Bez tego kolumny o wspólnych dolnych bitach (np. wielokrotności 512)
// trafiałyby do jednego slotu.
__device__ __forceinline__ uint32_t hashSlot(int32_t col, uint32_t mask)
{
    uint32_t h = static_cast<uint32_t>(col) * 2654435761u;
    h ^= h >> 16;
    return h & mask;
}

// Wstawia kolumnę col (jeśli jej jeszcze nie ma) i zwraca numer jej slotu.
// isNew = true, gdy ten wątek wstawił klucz jako pierwszy.
// atomicCAS zapewnia, że dwa wątki wstawiające tę samą kolumnę dostaną ten sam slot.
// Tablica nigdy nie jest pełna, więc pętla zawsze się kończy.
__device__ __forceinline__ uint32_t insertKey(int32_t* keys, uint32_t mask, int32_t col, bool& isNew)
{
    uint32_t slot = hashSlot(col, mask);
    while (true) {
        const int32_t prev = atomicCAS(&keys[slot], kEmpty, col);
        if (prev == kEmpty) {
            isNew = true;
            return slot;
        }
        if (prev == col) {
            isNew = false;
            return slot;
        }
        slot = (slot + 1) & mask;  // slot zajęty przez inną kolumnę: następny
    }
}

// Najmniejsza potęga dwójki >= max(minSize, n).
__device__ __forceinline__ uint32_t pow2AtLeast(uint32_t n, uint32_t minSize)
{
    uint32_t size = minSize;
    while (size < n) {
        size <<= 1;
    }
    return size;
}

// Jeden krok dla pary numer p: elementy i oraz i + j, gdzie i ma bit j równy 0.
__device__ __forceinline__ void bitonicStep(int32_t* keys, float* vals, uint32_t p, uint32_t j, uint32_t k)
{
    const uint32_t i = ((p & ~(j - 1)) << 1) | (p & (j - 1));
    const uint32_t ixj = i + j;
    const bool ascending = (i & k) == 0;
    const int32_t ki = keys[i];
    const int32_t kj = keys[ixj];
    if ((ki > kj) == ascending) {
        keys[i] = kj;
        keys[ixj] = ki;
        const float v = vals[i];
        vals[i] = vals[ixj];
        vals[ixj] = v;
    }
}

// Sortowanie bitoniczne par (klucz, wartość) rosnąco po kluczu. size - potęga dwójki >= 2.
// Wersja dla warpa (synchronizacja __syncwarp) i dla bloku (__syncthreads).
__device__ void bitonicSortWarp(int32_t* keys, float* vals, uint32_t size, uint32_t lane)
{
    for (uint32_t k = 2; k <= size; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t p = lane; p < size / 2; p += kWarpSize) {
                bitonicStep(keys, vals, p, j, k);
            }
            __syncwarp();
        }
    }
}

__device__ void bitonicSortBlock(int32_t* keys, float* vals, uint32_t size)
{
    for (uint32_t k = 2; k <= size; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t p = threadIdx.x; p < size / 2; p += kThreads) {
                bitonicStep(keys, vals, p, j, k);
            }
            __syncthreads();
        }
    }
}

// Organizacja tablicy przed sortowaniem: zajęte sloty przechodzą na początek (pozycja = liczba
// zajętych slotów przed nim: ballot + popc), sloty [n, sortSize) dostają kEmpty.
// Sortujemy wtedy tylko sortSize >= n elementów zamiast całej, w połowie pustej tablicy.
// Zapis w miejscu jest bezpieczny: pozycja docelowa nie jest większa od slotu źródłowego,
// a wszystkie odczyty porcji kończą się (synchronizacja) przed zapisami.
// size - wielokrotność 32. Tylko wersja dla warpa: wersja blokowa potrzebowałaby liczników warpów
// w pamięci współdzielonej, a każdy dodatkowy bajt ponad 32 KB tablicy obniża liczbę bloków na SM
// na sm_75 z 2 do 1 (64 KB na SM) - zmierzone spowolnienie ~1.6x. Blok sortuje więc całą tablicę.
__device__ void compactWarp(int32_t* keys, float* vals, uint32_t size, uint32_t sortSize, uint32_t lane)
{
    const unsigned lowerLanes = (1u << lane) - 1u;
    uint32_t written = 0;
    for (uint32_t base = 0; base < size; base += kWarpSize) {
        const int32_t key = keys[base + lane];
        const float val = vals[base + lane];
        const bool has = key != kEmpty;
        const unsigned members = __ballot_sync(kFullMask, has);
        __syncwarp();
        if (has) {
            const uint32_t pos = written + __popc(members & lowerLanes);
            keys[pos] = key;
            vals[pos] = val;
        }
        written += __popc(members);
        __syncwarp();
    }
    for (uint32_t i = written + lane; i < sortSize; i += kWarpSize) {
        keys[i] = kEmpty;
    }
    __syncwarp();
}

// 1. Analiza: liczba iloczynów w wierszu i podział na kosze
// Wątek na wiersz. P = suma długości wierszy B wskazanych przez kolumny wiersza A.
// Wiersz trafia na listę swojego kosza: binRows[bin * rows + pozycja].
// Dopisywanie z agregacją w warpie: zamiast atomicAdd każdego wątku jeden atomicAdd na warp
// (lider rezerwuje miejsce dla wszystkich, pozostali liczą swoją pozycję z maski ballot).
__global__ void analyzeRowsKernel(int32_t rows,
                                  const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                  const int32_t* __restrict__ bRowPtr,
                                  int32_t* binCounts, int32_t* binRows)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x % kWarpSize;

    int bin = -1;  // -1: pusty wiersz C (albo wątek poza macierzą)
    if (row < rows) {
        int64_t products = 0;
        const uint32_t end = static_cast<uint32_t>(aRowPtr[row + 1]);
        for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]); a < end; ++a) {
            const int32_t k = aColInd[a];
            products += bRowPtr[k + 1] - bRowPtr[k];
        }
        if (products > 0) {
            bin = (products <= kWarpMaxProducts) ? kBinWarp : kBinBlock;
        }
    }

    // Wszystkie wątki warpa dochodzą tutaj (brak wcześniejszego return), więc pełna maska jest poprawna.
    for (int b = 0; b < kBinCount; ++b) {
        const unsigned members = __ballot_sync(kFullMask, bin == b);
        if (members == 0) {
            continue; 
        }
        const int leader = __ffs(members) - 1;
        int32_t base = 0;
        if (static_cast<int>(lane) == leader) {
            base = atomicAdd(&binCounts[b], __popc(members));
        }
        base = __shfl_sync(kFullMask, base, leader);
        if (bin == b) {
            const int32_t offset = __popc(members & ((1u << lane) - 1u));
            binRows[static_cast<int64_t>(b) * rows + base + offset] = static_cast<int32_t>(row);
        }
    }
}

// 2. Faza symboliczna: liczba różnych kolumn w wierszu C
// Warp na wiersz z kosza "warp". Każdy warp ma własną tablicę 512 kluczy.
// Wiersze A przechodzimy po kolei, wątki warpa dzielą się wierszem B (odczyty łączone).
__global__ void symbolicWarpKernel(int32_t count, const int32_t* __restrict__ rowList,
                                   const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                   const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                   int64_t* rowNnz)
{
    __shared__ int32_t sKeys[kWarpsPerBlock][kWarpTableSize];

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (idx >= count) {
        return;  // cały warp naraz
    }
    const int32_t row = rowList[idx];
    int32_t* keys = sKeys[warp];
    const uint32_t mask = kWarpTableSize - 1;

    for (uint32_t i = lane; i < kWarpTableSize; i += kWarpSize) {
        keys[i] = kEmpty;
    }
    __syncwarp();

    int32_t newKeys = 0;  // klucze wstawione przez ten wątek
    const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
    for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]); a < aEnd; ++a) {
        const int32_t k = aColInd[a];
        const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
        for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
            bool isNew = false;
            insertKey(keys, mask, bColInd[b], isNew);
            newKeys += isNew ? 1 : 0;
        }
    }

    // Suma po warpie: liczba różnych kolumn w wierszu.
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        newKeys += __shfl_down_sync(kFullMask, newKeys, offset);
    }
    if (lane == 0) {
        rowNnz[row] = newKeys;
    }
}

// Blok na wiersz z kosza "blok". Tablica 4096 kluczy na blok.
// Warpy biorą kolejne elementy wiersza A (co 8), wątki warpa dzielą się wierszem B.
// Gdy różnych kolumn jest ponad 2048, wiersz trafia na listę ścieżki gęstej.
__global__ void symbolicBlockKernel(const int32_t* __restrict__ rowList,
                                    const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                    const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                    int64_t* rowNnz, int32_t* denseCount, int32_t* denseRows)
{
    __shared__ int32_t keys[kBlockTableSize];
    __shared__ int32_t distinct;

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const int32_t row = rowList[blockIdx.x];
    const uint32_t mask = kBlockTableSize - 1;

    for (uint32_t i = threadIdx.x; i < kBlockTableSize; i += kThreads) {
        keys[i] = kEmpty;
    }
    if (threadIdx.x == 0) {
        distinct = 0;
    }
    __syncthreads();

    // Wątek przerywa pracę, gdy jego własny atomicAdd pokaże, że limit został przekroczony.
    // Każdy wątek wstawi więc najwyżej jeden klucz ponad limit: w tablicy jest najwyżej
    // 2048 + 256 kluczy < 4096, więc próbkowanie zawsze znajdzie wolny slot.
    bool overflow = false;
    const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
    for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]) + warp; a < aEnd && !overflow; a += kWarpsPerBlock) {
        const int32_t k = aColInd[a];
        const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
        for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
            bool isNew = false;
            insertKey(keys, mask, bColInd[b], isNew);
            if (isNew && atomicAdd(&distinct, 1) >= kBlockMaxNnz) {
                overflow = true;
                break;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (distinct > kBlockMaxNnz) {
            denseRows[atomicAdd(denseCount, 1)] = row;  // rowNnz policzy symbolicDenseKernel
        } else {
            rowNnz[row] = distinct;
        }
    }
}

// Ścieżka gęsta: bloki "trwałe" (grid mniejszy niż liczba wierszy), każdy blok ma własną tablicę
// flag długości cols w pamięci globalnej. Blok zaznacza kolumny wiersza, liczy je i zeruje flagi.
__global__ void symbolicDenseKernel(int32_t count, const int32_t* __restrict__ rowList,
                                    const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                    const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                    int32_t cols, uint8_t* flagsAll, int64_t* rowNnz)
{
    __shared__ int32_t warpSums[kWarpsPerBlock];

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    uint8_t* flags = flagsAll + static_cast<size_t>(blockIdx.x) * cols;

    for (int64_t idx = blockIdx.x; idx < count; idx += gridDim.x) {
        const int32_t row = rowList[idx];

        // Zaznaczenie kolumn. Kilka wątków może zapisać 1 pod ten sam adres - wynik jest ten sam.
        const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
        for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]) + warp; a < aEnd; a += kWarpsPerBlock) {
            const int32_t k = aColInd[a];
            const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
            for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
                flags[bColInd[b]] = 1;
            }
        }
        __syncthreads();  // zapisy do pamięci globalnej widoczne dla całego bloku

        // Zliczenie i wyzerowanie flag (gotowe dla następnego wiersza).
        int32_t cnt = 0;
        for (uint32_t j = threadIdx.x; j < static_cast<uint32_t>(cols); j += kThreads) {
            if (flags[j] != 0) {
                ++cnt;
                flags[j] = 0;
            }
        }
        for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
            cnt += __shfl_down_sync(kFullMask, cnt, offset);
        }
        if (lane == 0) {
            warpSums[warp] = cnt;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int64_t total = 0;
            for (int w = 0; w < kWarpsPerBlock; ++w) {
                total += warpSums[w];
            }
            rowNnz[row] = total;
        }
        __syncthreads();  // warpSums i flagi gotowe do ponownego użycia
    }
}

// 3. Przesunięcia wierszy
__global__ void offsetsToRowPtrKernel(const int64_t* __restrict__ offsets, int32_t* __restrict__ rowPtr, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        rowPtr[i] = static_cast<int32_t>(offsets[i]);
    }
}

// 4. Faza numeryczna: wartości, sortowanie kolumn, zapis C
// Warp na wiersz z kosza "warp". Tablica: klucze + wartości (2 x 512 na warp = 32 KB na blok).
// Rozmiar tablicy dopasowany do liczby kolumn wiersza n (znanej z fazy symbolicznej).
// Po akumulacji: kompakcja n zajętych slotów na początek, sortowanie, zapis n pierwszych.
__global__ void numericWarpKernel(int32_t count, const int32_t* __restrict__ rowList,
                                  const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                  const float* __restrict__ aValues,
                                  const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                  const float* __restrict__ bValues,
                                  const int32_t* __restrict__ cRowPtr, int32_t* __restrict__ cColInd,
                                  float* __restrict__ cValues)
{
    __shared__ int32_t sKeys[kWarpsPerBlock][kWarpTableSize];
    __shared__ float sVals[kWarpsPerBlock][kWarpTableSize];

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (idx >= count) {
        return;
    }
    const int32_t row = rowList[idx];
    const int32_t start = cRowPtr[row];
    const int32_t n = cRowPtr[row + 1] - start;
    const uint32_t size = pow2AtLeast(2u * static_cast<uint32_t>(n), kWarpSize);  // wypełnienie <= 50%
    const uint32_t mask = size - 1;
    int32_t* keys = sKeys[warp];
    float* vals = sVals[warp];

    for (uint32_t i = lane; i < size; i += kWarpSize) {
        keys[i] = kEmpty;
        vals[i] = 0.0f;
    }
    __syncwarp();

    const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
    for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]); a < aEnd; ++a) {
        const int32_t k = aColInd[a];
        const float av = aValues[a];
        const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
        for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
            bool isNew = false;
            const uint32_t slot = insertKey(keys, mask, bColInd[b], isNew);
            atomicAdd(&vals[slot], av * bValues[b]);
        }
    }
    __syncwarp();

    const uint32_t sortSize = pow2AtLeast(static_cast<uint32_t>(n), 2);
    compactWarp(keys, vals, size, sortSize, lane);
    bitonicSortWarp(keys, vals, sortSize, lane);

    for (int32_t i = static_cast<int32_t>(lane); i < n; i += kWarpSize) {
        cColInd[start + i] = keys[i];
        cValues[start + i] = vals[i];
    }
}

// Blok na wiersz z kosza "blok". Tablica: 4096 kluczy + 4096 wartości = 32 KB - dokładnie tyle,
// żeby na sm_75 (64 KB pamięci współdzielonej na SM) zmieściły się 2 bloki na SM.
// Wiersze o ponad 2048 kolumnach obsługuje numericDenseKernel - tutaj są pomijane.
__global__ void numericBlockKernel(const int32_t* __restrict__ rowList,
                                   const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                   const float* __restrict__ aValues,
                                   const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                   const float* __restrict__ bValues,
                                   const int32_t* __restrict__ cRowPtr, int32_t* __restrict__ cColInd,
                                   float* __restrict__ cValues)
{
    __shared__ int32_t keys[kBlockTableSize];
    __shared__ float vals[kBlockTableSize];

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    const int32_t row = rowList[blockIdx.x];
    const int32_t start = cRowPtr[row];
    const int32_t n = cRowPtr[row + 1] - start;
    if (n > kBlockMaxNnz) {
        return;  // cały blok naraz (n jednakowe dla bloku), przed pierwszym __syncthreads
    }
    const uint32_t size = pow2AtLeast(2u * static_cast<uint32_t>(n), 2 * kWarpSize);  // wypełnienie <= 50%
    const uint32_t mask = size - 1;

    for (uint32_t i = threadIdx.x; i < size; i += kThreads) {
        keys[i] = kEmpty;
        vals[i] = 0.0f;
    }
    __syncthreads();

    const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
    for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]) + warp; a < aEnd; a += kWarpsPerBlock) {
        const int32_t k = aColInd[a];
        const float av = aValues[a];
        const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
        for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
            bool isNew = false;
            const uint32_t slot = insertKey(keys, mask, bColInd[b], isNew);
            atomicAdd(&vals[slot], av * bValues[b]);
        }
    }
    __syncthreads();

    bitonicSortBlock(keys, vals, size);  // puste sloty (kEmpty) trafiają na koniec

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n; i += kThreads) {
        cColInd[start + i] = keys[i];
        cValues[start + i] = vals[i];
    }
}

// Ścieżka gęsta: akumulator acc[cols] i flagi w pamięci globalnej (osobne dla każdego bloku).
// Zapis wyniku przeglądając kolumny po kolei w porcjach po 256 ("pack" z ballot), więc kolumny
// wychodzą już posortowane. Akumulator i flagi są zerowane przy odczycie.
__global__ void numericDenseKernel(int32_t count, const int32_t* __restrict__ rowList,
                                   const int32_t* __restrict__ aRowPtr, const int32_t* __restrict__ aColInd,
                                   const float* __restrict__ aValues,
                                   const int32_t* __restrict__ bRowPtr, const int32_t* __restrict__ bColInd,
                                   const float* __restrict__ bValues,
                                   int32_t cols, uint8_t* flagsAll, float* accAll,
                                   const int32_t* __restrict__ cRowPtr, int32_t* __restrict__ cColInd,
                                   float* __restrict__ cValues)
{
    __shared__ int32_t warpCounts[kWarpsPerBlock];

    const uint32_t warp = threadIdx.x / kWarpSize;
    const uint32_t lane = threadIdx.x % kWarpSize;
    uint8_t* flags = flagsAll + static_cast<size_t>(blockIdx.x) * cols;
    float* acc = accAll + static_cast<size_t>(blockIdx.x) * cols;

    for (int64_t idx = blockIdx.x; idx < count; idx += gridDim.x) {
        const int32_t row = rowList[idx];

        const uint32_t aEnd = static_cast<uint32_t>(aRowPtr[row + 1]);
        for (uint32_t a = static_cast<uint32_t>(aRowPtr[row]) + warp; a < aEnd; a += kWarpsPerBlock) {
            const int32_t k = aColInd[a];
            const float av = aValues[a];
            const uint32_t bEnd = static_cast<uint32_t>(bRowPtr[k + 1]);
            for (uint32_t b = static_cast<uint32_t>(bRowPtr[k]) + lane; b < bEnd; b += kWarpSize) {
                const int32_t j = bColInd[b];
                atomicAdd(&acc[j], av * bValues[b]);
                flags[j] = 1;
            }
        }
        __syncthreads();

        // Uporządkowany zapis: pozycja = już zapisane + elementy wcześniejszych warpów w porcji
        // + elementy wcześniejszych wątków w warpie.
        const int32_t start = cRowPtr[row];
        int32_t written = 0;  // jednakowe we wszystkich wątkach bloku
        for (uint32_t base = 0; base < static_cast<uint32_t>(cols); base += kThreads) {
            const uint32_t j = base + threadIdx.x;
            bool has = false;
            float v = 0.0f;
            if (j < static_cast<uint32_t>(cols) && flags[j] != 0) {
                has = true;
                v = acc[j];
                acc[j] = 0.0f;
                flags[j] = 0;
            }
            const unsigned members = __ballot_sync(kFullMask, has);
            if (lane == 0) {
                warpCounts[warp] = __popc(members);
            }
            __syncthreads();

            int32_t before = 0;
            int32_t total = 0;
            for (uint32_t w = 0; w < kWarpsPerBlock; ++w) {
                const int32_t c = warpCounts[w];
                before += (w < warp) ? c : 0;
                total += c;
            }
            if (has) {
                const int32_t pos = start + written + before + __popc(members & ((1u << lane) - 1u));
                cColInd[pos] = static_cast<int32_t>(j);
                cValues[pos] = v;
            }
            written += total;
            __syncthreads();  // warpCounts gotowe do nadpisania w następnej porcji
        }
    }
}

// Host
bool checkShape(const CsrDevice& M, const char* name)
{
    if (M.rows < 0 || M.cols < 0 || M.nnz < 0 ||
        M.rowPtr.size() != static_cast<size_t>(M.rows) + 1 ||
        M.colInd.size() != static_cast<size_t>(M.nnz) ||
        M.values.size() != static_cast<size_t>(M.nnz)) {
        fprintf(stderr, "gpuSpgemm: matrix %s has inconsistent size\n", name);
        return false;
    }
    return true;
}

unsigned gridFor(int64_t items, int64_t perBlock)
{
    return static_cast<unsigned>((items + perBlock - 1) / perBlock);
}

}

bool gpuSpgemm(const CsrDevice& A, const CsrDevice& B, CsrDevice& C, SpgemmStats* stats)
{
    const char* what = "gpuSpgemm";
    if (!checkShape(A, "A") || !checkShape(B, "B")) {
        return false;
    }
    if (A.cols != B.rows) {
        fprintf(stderr, "%s: dimension mismatch, A is %d x %d, B is %d x %d\n",
                what, A.rows, A.cols, B.rows, B.cols);
        return false;
    }

    const int32_t rows = A.rows;
    const int32_t cols = B.cols;
    CsrDevice result;  // C zmieniamy dopiero po sukcesie
    result.rows = rows;
    result.cols = cols;

    // Bufory robocze: rowNnz/przesunięcia (int64), listy koszy, lista wierszy gęstych, liczniki.
    const uint64_t workBytes = (static_cast<uint64_t>(rows) + 1) * (sizeof(int64_t) + sizeof(int32_t)) +
                               static_cast<uint64_t>(rows) * 3 * sizeof(int32_t) +
                               kCounterTotal * sizeof(int32_t);
    if (!fitsInDeviceMemory(workBytes, what)) {
        return false;
    }
    DeviceBuffer<int64_t> rowNnz;
    DeviceBuffer<int32_t> binRows;
    DeviceBuffer<int32_t> denseRows;
    DeviceBuffer<int32_t> counters;
    if (!rowNnz.allocate(static_cast<size_t>(rows) + 1) ||
        !binRows.allocate(static_cast<size_t>(rows) * kBinCount) ||
        !denseRows.allocate(static_cast<size_t>(rows)) ||
        !counters.allocate(kCounterTotal) ||
        !result.rowPtr.allocate(static_cast<size_t>(rows) + 1)) {
        return false;
    }
    // Wiersze bez iloczynów nie są odwiedzane przez żaden kernel - zostaje im 0.
    if (!CUDA_CHECK(cudaMemset(rowNnz.data(), 0, rowNnz.size() * sizeof(int64_t))) ||
        !CUDA_CHECK(cudaMemset(counters.data(), 0, counters.size() * sizeof(int32_t)))) {
        return false;
    }

    int32_t hostCounters[kCounterTotal] = {0, 0, 0};
    DeviceBuffer<uint8_t> denseFlags;
    DeviceBuffer<float> denseAcc;
    unsigned denseBlocks = 0;

    const bool anyProducts = rows > 0 && A.nnz > 0 && B.nnz > 0;
    if (anyProducts) {
        // 1. Analiza
        analyzeRowsKernel<<<gridFor(rows, kThreads), kThreads>>>(
            rows, A.rowPtr.data(), A.colInd.data(), B.rowPtr.data(),
            counters.data() + kCounterWarp, binRows.data());
        if (!CUDA_CHECK(cudaGetLastError()) ||
            !CUDA_CHECK(cudaMemcpy(hostCounters, counters.data(), sizeof(hostCounters), cudaMemcpyDeviceToHost))) {
            return false;
        }
        const int32_t nWarp = hostCounters[kCounterWarp];
        const int32_t nBlock = hostCounters[kCounterBlock];
        const int32_t* warpList = binRows.data();
        const int32_t* blockList = binRows.data() + rows;

        // 2. Faza symboliczna
        if (nWarp > 0) {
            symbolicWarpKernel<<<gridFor(nWarp, kWarpsPerBlock), kThreads>>>(
                nWarp, warpList, A.rowPtr.data(), A.colInd.data(), B.rowPtr.data(), B.colInd.data(),
                rowNnz.data());
            if (!CUDA_CHECK(cudaGetLastError())) {
                return false;
            }
        }
        if (nBlock > 0) {
            symbolicBlockKernel<<<static_cast<unsigned>(nBlock), kThreads>>>(
                blockList, A.rowPtr.data(), A.colInd.data(), B.rowPtr.data(), B.colInd.data(),
                rowNnz.data(), counters.data() + kCounterDense, denseRows.data());
            if (!CUDA_CHECK(cudaGetLastError()) ||
                !CUDA_CHECK(cudaMemcpy(&hostCounters[kCounterDense], counters.data() + kCounterDense,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost))) {
                return false;
            }
        }

        const int32_t nDense = hostCounters[kCounterDense];
        if (nDense > 0) {
            // Bufory ścieżki gęstej: flagi (1 B) + akumulator (4 B) na kolumnę, osobno dla każdego bloku.
            // Liczba bloków: do 2 na SM, ale tak, żeby bufory zajęły najwyżej połowę wolnej pamięci.
            int device = 0;
            int smCount = 1;
            size_t freeBytes = 0;
            size_t totalBytes = 0;
            if (!CUDA_CHECK(cudaGetDevice(&device)) ||
                !CUDA_CHECK(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device)) ||
                !CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes))) {
                return false;
            }
            const uint64_t bytesPerBlock = static_cast<uint64_t>(cols) * (sizeof(uint8_t) + sizeof(float));
            uint64_t nb = static_cast<uint64_t>(2 * smCount);
            if (nb > static_cast<uint64_t>(nDense)) {
                nb = static_cast<uint64_t>(nDense);
            }
            const uint64_t affordable = (freeBytes / 2) / bytesPerBlock;
            if (nb > affordable) {
                nb = affordable;
            }
            if (nb < 1) {
                nb = 1;
            }
            const size_t scratch = static_cast<size_t>(nb) * static_cast<size_t>(cols);
            if (!fitsInDeviceMemory(nb * bytesPerBlock, what) ||
                !denseFlags.allocate(scratch) || !denseAcc.allocate(scratch) ||
                !CUDA_CHECK(cudaMemset(denseFlags.data(), 0, scratch * sizeof(uint8_t))) ||
                !CUDA_CHECK(cudaMemset(denseAcc.data(), 0, scratch * sizeof(float)))) {
                return false;
            }
            denseBlocks = static_cast<unsigned>(nb);

            symbolicDenseKernel<<<denseBlocks, kThreads>>>(
                nDense, denseRows.data(), A.rowPtr.data(), A.colInd.data(), B.rowPtr.data(), B.colInd.data(),
                cols, denseFlags.data(), rowNnz.data());
            if (!CUDA_CHECK(cudaGetLastError())) {
                return false;
            }
        }
    }

    // 3. Scan: rowNnz[i] -> początek wiersza i, rowNnz[rows] -> nnz(C).
    if (!gpuExclusiveScan(rowNnz.data(), static_cast<int64_t>(rows) + 1)) {
        return false;
    }
    int64_t total = 0;
    if (!CUDA_CHECK(cudaMemcpy(&total, rowNnz.data() + rows, sizeof(int64_t), cudaMemcpyDeviceToHost))) {
        return false;
    }
    if (total > INT32_MAX) {
        fprintf(stderr, "%s: result has %lld non-zeros, more than the int32 limit %d\n",
                what, static_cast<long long>(total), INT32_MAX);
        return false;
    }
    if (!fitsInDeviceMemory(static_cast<uint64_t>(total) * (sizeof(int32_t) + sizeof(float)), what) ||
        !result.colInd.allocate(static_cast<size_t>(total)) ||
        !result.values.allocate(static_cast<size_t>(total))) {
        return false;
    }
    offsetsToRowPtrKernel<<<gridFor(static_cast<int64_t>(rows) + 1, kThreads), kThreads>>>(
        rowNnz.data(), result.rowPtr.data(), static_cast<int64_t>(rows) + 1);
    if (!CUDA_CHECK(cudaGetLastError())) {
        return false;
    }

    // 4. Faza numeryczna
    if (anyProducts && total > 0) {
        const int32_t nWarp = hostCounters[kCounterWarp];
        const int32_t nBlock = hostCounters[kCounterBlock];
        const int32_t nDense = hostCounters[kCounterDense];
        const int32_t* warpList = binRows.data();
        const int32_t* blockList = binRows.data() + rows;

        if (nWarp > 0) {
            numericWarpKernel<<<gridFor(nWarp, kWarpsPerBlock), kThreads>>>(
                nWarp, warpList, A.rowPtr.data(), A.colInd.data(), A.values.data(),
                B.rowPtr.data(), B.colInd.data(), B.values.data(),
                result.rowPtr.data(), result.colInd.data(), result.values.data());
            if (!CUDA_CHECK(cudaGetLastError())) {
                return false;
            }
        }
        if (nBlock > 0) {
            numericBlockKernel<<<static_cast<unsigned>(nBlock), kThreads>>>(
                blockList, A.rowPtr.data(), A.colInd.data(), A.values.data(),
                B.rowPtr.data(), B.colInd.data(), B.values.data(),
                result.rowPtr.data(), result.colInd.data(), result.values.data());
            if (!CUDA_CHECK(cudaGetLastError())) {
                return false;
            }
        }
        if (nDense > 0) {
            numericDenseKernel<<<denseBlocks, kThreads>>>(
                nDense, denseRows.data(), A.rowPtr.data(), A.colInd.data(), A.values.data(),
                B.rowPtr.data(), B.colInd.data(), B.values.data(),
                cols, denseFlags.data(), denseAcc.data(),
                result.rowPtr.data(), result.colInd.data(), result.values.data());
            if (!CUDA_CHECK(cudaGetLastError())) {
                return false;
            }
        }
    }
    if (!CUDA_CHECK(cudaDeviceSynchronize())) {
        return false;
    }

    result.nnz = static_cast<int32_t>(total);
    C = std::move(result);
    if (stats != nullptr) {
        stats->warpRows = hostCounters[kCounterWarp];
        stats->blockRows = hostCounters[kCounterBlock] - hostCounters[kCounterDense];
        stats->denseRows = hostCounters[kCounterDense];
        stats->emptyRows = rows - hostCounters[kCounterWarp] - hostCounters[kCounterBlock];
    }
    return true;
}
