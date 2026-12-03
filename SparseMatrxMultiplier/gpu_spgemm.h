#pragma once

// Własne mnożenie macierzy rzadkich CSR na GPU: C = A * B.
//
// Algorytm Gustavsona w dwóch fazach (jak na CPU), akumulator - tablica haszująca w pamięci współdzielonej:
//   1. analiza: liczba iloczynów P w każdym wierszu C i podział wierszy 
//   2. faza symboliczna: liczba różnych kolumn w każdym wierszu C,
//   3. scan: rowPtr(C) = suma prefiksowa, kontrola nnz(C) i pamięci, alokacja C,
//   4. faza numeryczna: wartości, sortowanie kolumn w wierszu, zapis C.
// ścieżki:
//   - P <= 256:  warp na wiersz, tablica 512 slotów na warp,
//   - P > 256:   blok na wiersz, tablica 4096 slotów,
//   - wiersze, które mają ponad 2048 różnych kolumn: akumulator w pamięci globalnej.

#include "csr_device.h"

#include <cstdint>

struct SpgemmStats {
    int32_t emptyRows = 0;  // brak iloczynów: pusty wiersz C
    int32_t warpRows = 0;   // warp na wiersz
    int32_t blockRows = 0;  // blok na wiersz
    int32_t denseRows = 0;  // gęsty akumulator w pamięci globalnej
};

// C = A * B na GPU. Funkcja synchroniczna: po powrocie C jest gotowa w pamięci GPU.
// Wynik: kolumny w wierszach rosnąco, zera strukturalne zachowane (jak cpuSpgemm).
// Przed każdą alokacją sprawdza wolną pamięć GPU, a nnz(C) - z limitem int32.
// stats (opcjonalnie): liczba wierszy obsłużonych przez każdą ścieżkę.
// Przy błędzie wypisuje komunikat, zwraca false i nie modyfikuje C.
bool gpuSpgemm(const CsrDevice& A, const CsrDevice& B, CsrDevice& C, SpgemmStats* stats = nullptr);
