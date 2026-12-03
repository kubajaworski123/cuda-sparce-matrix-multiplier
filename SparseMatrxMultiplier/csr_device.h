#pragma once

// Macierz CSR w pamięci GPU oraz kopiowanie macierzy i wektorów między hostem a GPU.
// Układ danych identyczny jak w CsrHost.

#include "csr.h"
#include "device_buffer.h"

#include <cstdint>
#include <vector>

struct CsrDevice {
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t nnz = 0;
    DeviceBuffer<int32_t> rowPtr;  // rows + 1
    DeviceBuffer<int32_t> colInd;  // nnz
    DeviceBuffer<float>   values;  // nnz
};

// Kopiuje macierz z hosta na GPU. Sprawdza spójność rozmiarów tablic i wolną pamięć GPU.
// Przy błędzie wypisuje komunikat, zwraca false i nie modyfikuje out.
bool CsrHostToGpu(const CsrHost& host, CsrDevice& out);

// Kopiuje macierz z GPU na hosta. Sprawdza wolną pamięć RAM.
// Przy błędzie wypisuje komunikat, zwraca false i nie modyfikuje out.
bool CsrGpuToHost(const CsrDevice& dev, CsrHost& out);

// Kopiuje wektor z hosta na GPU. Przy błędzie zwraca false i nie modyfikuje out.
bool VecHostToGpu(const std::vector<float>& host, DeviceBuffer<float>& out);

// Kopiuje wektor z GPU na hosta. Przy błędzie zwraca false i nie modyfikuje out.
bool VecGpuToHost(const DeviceBuffer<float>& dev, std::vector<float>& out);
