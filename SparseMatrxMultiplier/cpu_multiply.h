#pragma once

// Sekwencyjne (jednowątkowe) mnożenie macierzy rzadkich CSR na CPU - wersja referencyjna
// do porównania z GPU. Obliczenia w float, tak jak na GPU.

#include "csr.h"

#include <vector>

// y = A * x.
// A musi być poprawną macierzą CSR. Przy niezgodnych wymiarach lub braku pamięci
// wypisuje błąd na stderr, zwraca false i nie modyfikuje y.
bool cpuSpmv(const CsrHost& A, const std::vector<float>& x, std::vector<float>& y);

// C = A * B algorytmem Gustavsona w dwóch przebiegach:
//   1. symboliczny - liczba niezerowych w każdym wierszu C,
//   2. suma prefiksowa, sprawdzenie limitu int32 i pamięci, jedna dokładna alokacja,
//   3. numeryczny - wartości z gęstym akumulatorem, kolumny w wierszu sortowane rosnąco.
// A i B muszą być poprawnymi macierzami CSR. Wynik zachowuje zera strukturalne (element, którego
// wartość wyszła 0 przez skrócenie się iloczynów, zostaje w strukturze).
// Przy niezgodnych wymiarach, nnz(C) > INT32_MAX lub braku pamięci wypisuje błąd na stderr,
// zwraca false i nie modyfikuje C.
bool cpuSpgemm(const CsrHost& A, const CsrHost& B, CsrHost& C);
