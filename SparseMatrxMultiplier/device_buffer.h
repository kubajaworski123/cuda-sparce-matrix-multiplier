#pragma once

// Tablica w pamięci GPU z automatycznym zwalnianiem (RAII).

#include "cuda_utils.h"

#include <cstddef>
#include <cstdio>

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { release(); }

    // Kopiowanie zablokowane (dwa obiekty zwalniałyby tę samą pamięć), przenoszenie dozwolone.
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_)
    {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    // Zwalnia dotychczasową pamięć i alokuje count elementów (niezainicjalizowanych).
    // Dla count == 0 nic nie alokuje (data() == nullptr). Przy błędzie wypisuje komunikat,
    // zwraca false, a bufor jest pusty.
    bool allocate(size_t count)
    {
        release();
        if (count == 0) {
            return true;
        }
        T* p = nullptr;
        if (!CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)))) {
            return false;
        }
        ptr_ = p;
        size_ = count;
        return true;
    }

    // Zwalnia pamięć. Bezpieczne dla pustego bufora.
    void release()
    {
        if (ptr_ != nullptr) {
            CUDA_CHECK(cudaFree(ptr_));
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    // Kopiuje size() elementów z hosta. src musi wskazywać na co najmniej size() elementów.
    bool copyFromHost(const T* src)
    {
        if (size_ == 0) {
            return true;
        }
        return CUDA_CHECK(cudaMemcpy(ptr_, src, size_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    // Kopiuje size() elementów na hosta. dst musi wskazywać na co najmniej size() elementów.
    bool copyToHost(T* dst) const
    {
        if (size_ == 0) {
            return true;
        }
        return CUDA_CHECK(cudaMemcpy(dst, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }

private:
    T* ptr_ = nullptr;
    size_t size_ = 0;
};
