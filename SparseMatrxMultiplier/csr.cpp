#include "csr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

bool makeEmptyCsr(int32_t rows, int32_t cols, CsrHost& out)
{
    if (rows < 0 || cols < 0) {
        fprintf(stderr, "makeEmptyCsr: negative dimensions %d x %d\n", rows, cols);
        return false;
    }

    out.rows = rows;
    out.cols = cols;
    out.rowPtr.assign(static_cast<size_t>(rows) + 1, 0);
    out.colInd.clear();
    out.values.clear();
    return true;
}

bool validateCsr(const CsrHost& m)
{
    if (m.rows < 0 || m.cols < 0) {
        fprintf(stderr, "validateCsr: negative dimensions %d x %d\n", m.rows, m.cols);
        return false;
    }

    // Rozmiar i początek rowPtr.
    if (m.rowPtr.size() != static_cast<size_t>(m.rows) + 1) {
        fprintf(stderr, "validateCsr: rowPtr.size() = %zu, expected rows + 1 = %d\n",
                m.rowPtr.size(), m.rows + 1);
        return false;
    }
    if (m.rowPtr[0] != 0) {
        fprintf(stderr, "validateCsr: rowPtr[0] = %d, expected 0\n", m.rowPtr[0]);
        return false;
    }

    // Rozmiary colInd i values zgodne z nnz.
    const int32_t nnz = m.rowPtr[m.rows];
    if (m.colInd.size() != static_cast<size_t>(nnz) || m.values.size() != static_cast<size_t>(nnz)) {
        fprintf(stderr, "validateCsr: nnz = %d, but colInd.size() = %zu, values.size() = %zu\n",
                nnz, m.colInd.size(), m.values.size());
        return false;
    }

    for (int32_t i = 0; i < m.rows; ++i) {
        const int32_t begin = m.rowPtr[i];
        const int32_t end = m.rowPtr[i + 1];

        // RowPtr musi być niemalejące.
        if (end < begin) {
            fprintf(stderr, "validateCsr: rowPtr decreases at row %d (%d -> %d)\n", i, begin, end);
            return false;
        }

        for (int32_t k = begin; k < end; ++k) {
            const int32_t c = m.colInd[k];

            // Kolumna w zakresie długości kolumn macierzy
            if (c < 0 || c >= m.cols) {
                fprintf(stderr, "validateCsr: row %d, entry %d: column %d out of range [0, %d)\n",
                        i, k, c, m.cols);
                return false;
            }
            // Kolumny rosnące w obrębie wiersza.
            if (k > begin && c <= m.colInd[k - 1]) {
                fprintf(stderr, "validateCsr: row %d: columns not strictly increasing (%d after %d)\n",
                        i, c, m.colInd[k - 1]);
                return false;
            }
        }
    }

    return true;
}

// Rozmiar macierzy CSR w bajtach: (rows + 1) · 4  +  nnz * 8
uint64_t csrBytes(int64_t rows, int64_t nnz)
{
    if (rows < 0 || nnz < 0) {
        fprintf(stderr, "csrBytes: negative argument (rows = %lld, nnz = %lld)\n",
                static_cast<long long>(rows), static_cast<long long>(nnz));
        return UINT64_MAX;
    }
    // Ochrona przed przepełnieniem mnożenia w uint64_t (8 bajtów na niezerowy element).
    const int64_t limit = INT64_MAX / 16;
    if (rows >= limit || nnz >= limit) {
        fprintf(stderr, "csrBytes: arguments too large (rows = %lld, nnz = %lld)\n",
                static_cast<long long>(rows), static_cast<long long>(nnz));
        return UINT64_MAX;
    }

    return (static_cast<uint64_t>(rows) + 1) * sizeof(int32_t)
         + static_cast<uint64_t>(nnz) * (sizeof(int32_t) + sizeof(float));
}

bool compareCsr(const CsrHost& a, const CsrHost& b, float relTol)
{
    if (a.rows != b.rows || a.cols != b.cols) {
        fprintf(stderr, "compareCsr: dimensions differ (%d x %d vs %d x %d)\n",
                a.rows, a.cols, b.rows, b.cols);
        return false;
    }
    if (a.nnz() != b.nnz()) {
        fprintf(stderr, "compareCsr: nnz differs (%d vs %d)\n", a.nnz(), b.nnz());
        return false;
    }

    // RowPtr musi być identyczne - wtedy mamy ten sam podział na wiersze.
    for (int32_t i = 0; i <= a.rows; ++i) {
        if (a.rowPtr[i] != b.rowPtr[i]) {
            fprintf(stderr, "compareCsr: rowPtr[%d] differs (%d vs %d)\n", i, a.rowPtr[i], b.rowPtr[i]);
            return false;
        }
    }

    for (int32_t i = 0; i < a.rows; ++i) {
        for (int32_t k = a.rowPtr[i]; k < a.rowPtr[i + 1]; ++k) {
            if (a.colInd[k] != b.colInd[k]) {
                fprintf(stderr, "compareCsr: row %d, entry %d: column differs (%d vs %d)\n",
                        i, k, a.colInd[k], b.colInd[k]);
                return false;
            }

            const float va = a.values[k];
            const float vb = b.values[k];
            const float diff = std::fabs(va - vb);
            const float scale = std::max(1.0f, std::max(std::fabs(va), std::fabs(vb)));
            if (!(diff <= relTol * scale)) {
                fprintf(stderr, "compareCsr: value at (%d, %d) differs (%g vs %g, |diff| = %g)\n",
                        i, a.colInd[k], va, vb, diff);
                return false;
            }
        }
    }

    return true;
}

void printCsrDense(const CsrHost& m)
{
    const int32_t maxDim = 20;
    if (m.rows > maxDim || m.cols > maxDim) {
        printf("Matrix %d x %d is too large to print (limit %d x %d)\n", m.rows, m.cols, maxDim, maxDim);
        return;
    }

    for (int32_t i = 0; i < m.rows; ++i) {
        // Kolumny w wierszu są posortowane
        int32_t k = m.rowPtr[i];
        const int32_t end = m.rowPtr[i + 1];
        for (int32_t j = 0; j < m.cols; ++j) {
            if (k < end && m.colInd[k] == j) {
                printf("%7.2f ", m.values[k]);
                ++k;
            } else {
                printf("      . ");
            }
        }
        printf("\n");
    }
}
