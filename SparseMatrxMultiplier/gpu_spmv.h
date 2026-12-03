#pragma once

// Własne mnożenie macierzy rzadkiej CSR przez wektor na GPU: y = A * x.
//
// Każdy wiersz liczy grupa G kolejnych wątków (G = 1, 2, 4, 8, 16, 32):
//   - wątki grupy czytają kolejne elementy wiersza
//   - każdy wątek zbiera sumę częściową, grupa redukuje je przez __shfl_down_sync.
// G = 1 to wariant "jeden wątek na wiersz" (bez redukcji).

#include "csr_device.h"
#include "device_buffer.h"

#include <cstdint>

// Czy group jest dozwolonym rozmiarem grupy: 0 albo potęga dwójki z [1, 32].
bool isValidSpmvGroup(int32_t group);

// Wybiera rozmiar grupy na podstawie średniej liczby niezerowych w wierszu (nnz / rows).
int32_t chooseSpmvGroup(int32_t rows, int32_t nnz);

// y = A * x na GPU. Uruchamia kernel i czeka na jego zakończenie (funkcja synchroniczna).
// x musi mieć A.cols elementów, y - A.rows elementów (y musi być już zaalokowany).
// group: 1, 2, 4, 8, 16, 32 albo 0 = wybór automatyczny (chooseSpmvGroup).
// usedGroup (opcjonalnie): faktycznie użyty rozmiar grupy.
// Przy błędnych argumentach wypisuje komunikat, zwraca false i nie modyfikuje y.
// Przy błędzie wykonania kernela wypisuje komunikat i zwraca false.
bool gpuSpmv(const CsrDevice& A, const DeviceBuffer<float>& x, DeviceBuffer<float>& y,
             int32_t group, int32_t* usedGroup = nullptr);
