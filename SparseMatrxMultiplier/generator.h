#pragma once

// Generator losowych macierzy rzadkich (CSR) i wektorów.

#include "csr.h"

#include <cstdint>
#include <vector>

enum class MatrixType {
    Random,  // niezerowe rozłożone losowo w całej macierzy
    Banded   // niezerowe tylko w paśmie |i - j| <= bandwidth
};

struct GenParams {
    MatrixType type    = MatrixType::Random;
    int32_t  rows      = 1000;
    int32_t  cols      = 1000;
    double   density   = 0.01;   // prawdopodobieństwo, że element jest niezerowy 
    int32_t  bandwidth = 0;      // półszerokość pasma - pełna szerokość to 2 * bandwidth + 1
    float    minValue  = -1.0f;  // wartości losowane są z [minValue, maxValue)
    float    maxValue  = 1.0f;
    uint64_t seed      = 1;      // to samo ziarno daje tę samą macierz
};

// Generuje macierz według parametrów. Każdy dopuszczalny element (cała macierz dla Random,
// pasmo dla Banded) jest niezerowy niezależnie z prawdopodobieństwem density.
// Czas działania O(rows + nnz) - kolejne niezerowe wyznaczane przeskokami geometrycznymi.
// Przy błędnych parametrach, zbyt dużym nnz (> INT32_MAX) lub braku pamięci wypisuje błąd
// na stderr, zwraca false i nie modyfikuje out.
bool generateCsr(const GenParams& p, CsrHost& out);

// Generuje wektor długości n o wartościach z [minValue, maxValue).
// Przy błędnych parametrach wypisuje błąd na stderr, zwraca false i nie modyfikuje out.
bool generateVector(int32_t n, float minValue, float maxValue, uint64_t seed, std::vector<float>& out);
