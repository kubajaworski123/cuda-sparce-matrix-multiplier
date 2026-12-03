#include "cpu_multiply.h"
#include "host_memory.h"

#include <algorithm>
#include <cstdio>
#include <new>

namespace {

// Minimalne sprawdzenie spójności rozmiarów, potrzebne do bezpiecznego indeksowania.
// Pełna walidacja (validateCsr) kosztuje O(nnz), więc nie wykonujemy jej przy każdym mnożeniu.
bool checkShape(const CsrHost& m, const char* what, const char* name)
{
    if (m.rows < 0 || m.cols < 0 || m.rowPtr.size() != static_cast<size_t>(m.rows) + 1) {
        fprintf(stderr, "%s: matrix %s has inconsistent size\n", what, name);
        return false;
    }
    const size_t nnz = static_cast<size_t>(m.nnz());
    if (m.colInd.size() != nnz || m.values.size() != nnz) {
        fprintf(stderr, "%s: matrix %s has inconsistent nnz\n", what, name);
        return false;
    }
    return true;
}

} // namespace

bool cpuSpmv(const CsrHost& A, const std::vector<float>& x, std::vector<float>& y)
{
    if (!checkShape(A, "cpuSpmv", "A")) {
        return false;
    }
    if (x.size() != static_cast<size_t>(A.cols)) {
        fprintf(stderr, "cpuSpmv: x has %zu elements, expected A.cols = %d\n", x.size(), A.cols);
        return false;
    }

    std::vector<float> result;
    try {
        result.resize(static_cast<size_t>(A.rows));
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "cpuSpmv: memory allocation failed\n");
        return false;
    }

    for (int32_t i = 0; i < A.rows; ++i) {
        float sum = 0.0f;
        for (int32_t k = A.rowPtr[i]; k < A.rowPtr[i + 1]; ++k) {
            sum += A.values[k] * x[A.colInd[k]];
        }
        result[i] = sum;
    }

    y = std::move(result);
    return true;
}

bool cpuSpgemm(const CsrHost& A, const CsrHost& B, CsrHost& C)
{
    if (!checkShape(A, "cpuSpgemm", "A") || !checkShape(B, "cpuSpgemm", "B")) {
        return false;
    }
    if (A.cols != B.rows) {
        fprintf(stderr, "cpuSpgemm: dimension mismatch (%d x %d) * (%d x %d)\n",
                A.rows, A.cols, B.rows, B.cols);
        return false;
    }

    const int32_t rows = A.rows;
    const int32_t cols = B.cols;

    CsrHost result;
    result.rows = rows;
    result.cols = cols;

    // marker[j] == i oznacza, że kolumna j wystąpiła już w bieżącym wierszu i.
    // Zapisujemy numer wiersza, więc tablicy nie trzeba czyścić między wierszami.
    std::vector<int32_t> marker;

    // Pamięć na rowPtr wyniku i tablicę znaczników.
    const uint64_t symbolicBytes = (static_cast<uint64_t>(rows) + 1) * sizeof(int32_t)
                                 + static_cast<uint64_t>(cols) * sizeof(int32_t);
    if (!fitsInHostMemory(symbolicBytes, "cpuSpgemm")) {
        return false;
    }
    try {
        result.rowPtr.assign(static_cast<size_t>(rows) + 1, 0);
        marker.assign(static_cast<size_t>(cols), -1);
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "cpuSpgemm: memory allocation failed\n");
        return false;
    }

    // Przebieg 1 (symboliczny): liczba różnych kolumn w każdym wierszu C
    // i od razu suma prefiksowa. Suma w int64_t, żeby wykryć przekroczenie int32.
    int64_t total = 0;
    for (int32_t i = 0; i < rows; ++i) {
        int32_t count = 0;
        for (int32_t ka = A.rowPtr[i]; ka < A.rowPtr[i + 1]; ++ka) {
            const int32_t k = A.colInd[ka];
            for (int32_t kb = B.rowPtr[k]; kb < B.rowPtr[k + 1]; ++kb) {
                const int32_t j = B.colInd[kb];
                if (marker[j] != i) {
                    marker[j] = i;
                    ++count;
                }
            }
        }
        total += count;
        if (total > INT32_MAX) {
            fprintf(stderr, "cpuSpgemm: nnz(C) exceeds int32 limit %d (already %lld after row %d)\n",
                    INT32_MAX, static_cast<long long>(total), i);
            return false;
        }
        result.rowPtr[static_cast<size_t>(i) + 1] = static_cast<int32_t>(total);
    }

    // Pamięć na colInd i values wyniku oraz akumulator i listę dotkniętych kolumn.
    const uint64_t numericBytes = static_cast<uint64_t>(total) * (sizeof(int32_t) + sizeof(float))
                                + static_cast<uint64_t>(cols) * (sizeof(float) + sizeof(int32_t));
    if (!fitsInHostMemory(numericBytes, "cpuSpgemm")) {
        return false;
    }

    std::vector<float> acc;        // gęsty akumulator wartości bieżącego wiersza
    std::vector<int32_t> touched;  // kolumny, które wystąpiły w bieżącym wierszu
    try {
        result.colInd.resize(static_cast<size_t>(total));
        result.values.resize(static_cast<size_t>(total));
        acc.resize(static_cast<size_t>(cols));
        touched.reserve(static_cast<size_t>(cols));
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "cpuSpgemm: memory allocation failed\n");
        return false;
    }

    // Znaczniki z przebiegu symbolicznego zawierają numery wierszy - trzeba je zresetować.
    std::fill(marker.begin(), marker.end(), -1);

    // Przebieg 2 (numeryczny).
    for (int32_t i = 0; i < rows; ++i) {
        touched.clear();
        for (int32_t ka = A.rowPtr[i]; ka < A.rowPtr[i + 1]; ++ka) {
            const int32_t k = A.colInd[ka];
            const float a = A.values[ka];
            for (int32_t kb = B.rowPtr[k]; kb < B.rowPtr[k + 1]; ++kb) {
                const int32_t j = B.colInd[kb];
                if (marker[j] != i) {
                    // Pierwsze wystąpienie kolumny: przypisanie, więc acc nie trzeba zerować.
                    marker[j] = i;
                    acc[j] = a * B.values[kb];
                    touched.push_back(j);
                } else {
                    acc[j] += a * B.values[kb];
                }
            }
        }

        // Niezmiennik CSR: kolumny w wierszu rosnąco.
        std::sort(touched.begin(), touched.end());

        int32_t pos = result.rowPtr[i];
        for (int32_t j : touched) {
            result.colInd[pos] = j;
            result.values[pos] = acc[j];
            ++pos;
        }
    }

    C = std::move(result);
    return true;
}
