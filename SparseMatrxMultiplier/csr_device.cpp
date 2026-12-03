#include "csr_device.h"
#include "host_memory.h"

#include <cstdio>
#include <new>
#include <utility>

// Kopiuje macierz z hosta na GPU. Sprawdza spójność rozmiarów tablic i wolną pamięć GPU.
// Przy błędzie wypisuje komunikat, zwraca false i nie modyfikuje out.
bool CsrHostToGpu(const CsrHost& host, CsrDevice& out)
{
    const size_t nnz = static_cast<size_t>(host.nnz());
    if (host.rows < 0 || host.cols < 0 ||
        host.rowPtr.size() != static_cast<size_t>(host.rows) + 1 ||
        host.colInd.size() != nnz || host.values.size() != nnz) {
        fprintf(stderr, "uploadCsr: matrix has inconsistent array sizes\n");
        return false;
    }
    if (!fitsInDeviceMemory(csrBytes(host.rows, host.nnz()), "uploadCsr")) {
        return false;
    }

    CsrDevice dev;
    dev.rows = host.rows;
    dev.cols = host.cols;
    dev.nnz = host.nnz();
    if (!dev.rowPtr.allocate(host.rowPtr.size()) ||
        !dev.colInd.allocate(nnz) ||
        !dev.values.allocate(nnz)) {
        return false;
    }
    if (!dev.rowPtr.copyFromHost(host.rowPtr.data()) ||
        !dev.colInd.copyFromHost(host.colInd.data()) ||
        !dev.values.copyFromHost(host.values.data())) {
        return false;
    }

    out = std::move(dev);
    return true;
}

// Kopiuje macierz z GPU na hosta. Sprawdza wolną pamięć RAM.
// Przy błędzie wypisuje komunikat, zwraca false i nie modyfikuje out.
bool CsrGpuToHost(const CsrDevice& dev, CsrHost& out)
{
    if (!fitsInHostMemory(csrBytes(dev.rows, dev.nnz), "downloadCsr")) {
        return false;
    }

    CsrHost host;
    host.rows = dev.rows;
    host.cols = dev.cols;
    try {
        host.rowPtr.resize(dev.rowPtr.size());
        host.colInd.resize(dev.colInd.size());
        host.values.resize(dev.values.size());
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "downloadCsr: host memory allocation failed\n");
        return false;
    }

    if (!dev.rowPtr.copyToHost(host.rowPtr.data()) ||
        !dev.colInd.copyToHost(host.colInd.data()) ||
        !dev.values.copyToHost(host.values.data())) {
        return false;
    }

    out = std::move(host);
    return true;
}

// Kopiuje wektor z hosta na GPU. Przy błędzie zwraca false i nie modyfikuje out.
bool VecHostToGpu(const std::vector<float>& host, DeviceBuffer<float>& out)
{
    if (!fitsInDeviceMemory(static_cast<uint64_t>(host.size()) * sizeof(float), "uploadVector")) {
        return false;
    }
    DeviceBuffer<float> dev;
    if (!dev.allocate(host.size()) || !dev.copyFromHost(host.data())) {
        return false;
    }
    out = std::move(dev);
    return true;
}

// Kopiuje wektor z GPU na hosta. Przy błędzie zwraca false i nie modyfikuje out.
bool VecGpuToHost(const DeviceBuffer<float>& dev, std::vector<float>& out)
{
    std::vector<float> host;
    try {
        host.resize(dev.size());
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "downloadVector: host memory allocation failed\n");
        return false;
    }
    if (!dev.copyToHost(host.data())) {
        return false;
    }
    out = std::move(host);
    return true;
}
