#include "generator.h"
#include "host_memory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <new>
#include <random>

namespace {

// Zakres kolumn [lo, hi], w którym w wierszu i mogą wystąpić niezerowe.
// Liczone w int64_t, bo i + bandwidth może przekroczyć zakres int32_t.
void allowedColumns(const GenParams& p, int32_t i, int64_t& lo, int64_t& hi)
{
    if (p.type == MatrixType::Random) {
        lo = 0;
        hi = static_cast<int64_t>(p.cols) - 1;
    } else {
        lo = std::max<int64_t>(0, static_cast<int64_t>(i) - p.bandwidth);
        hi = std::min<int64_t>(static_cast<int64_t>(p.cols) - 1, static_cast<int64_t>(i) + p.bandwidth);
    }
}

bool checkParams(const GenParams& p)
{
    if (p.type != MatrixType::Random && p.type != MatrixType::Banded) {
        fprintf(stderr, "generateCsr: unknown matrix type\n");
        return false;
    }
    if (p.rows < 0 || p.cols < 0) {
        fprintf(stderr, "generateCsr: negative dimensions %d x %d\n", p.rows, p.cols);
        return false;
    }
    if (!(p.density >= 0.0 && p.density <= 1.0)) {
        fprintf(stderr, "generateCsr: density %g outside [0, 1]\n", p.density);
        return false;
    }
    if (p.type == MatrixType::Banded && p.bandwidth < 0) {
        fprintf(stderr, "generateCsr: negative bandwidth %d\n", p.bandwidth);
        return false;
    }
    if (!(p.minValue <= p.maxValue)) {
        fprintf(stderr, "generateCsr: invalid value range [%g, %g)\n", p.minValue, p.maxValue);
        return false;
    }
    return true;
}

}

bool generateCsr(const GenParams& p, CsrHost& out)
{
    if (!checkParams(p)) {
        return false;
    }

    // Liczba pozycji, na których może pojawić się niezerowa wartość
    int64_t candidates = 0;
    for (int32_t i = 0; i < p.rows; ++i) {
        int64_t lo, hi;
        allowedColumns(p, i, lo, hi);
        if (lo <= hi) {
            candidates += hi - lo + 1;
        }
    }
    const double expectedNnz = static_cast<double>(candidates) * p.density;
    if (expectedNnz > static_cast<double>(INT32_MAX)) {
        fprintf(stderr, "generateCsr: expected nnz %.0f exceeds int32 limit %d\n", expectedNnz, INT32_MAX);
        return false;
    }

    // Rezerwujemy z zapasem, żeby rzeczywiste (losowe) nnz zwykle zmieściło się bez realokacji.
    const int64_t reserveNnz = std::min<int64_t>(
        std::min<int64_t>(candidates, INT32_MAX),
        static_cast<int64_t>(std::ceil(expectedNnz * 1.05)) + 64);
    if (!fitsInHostMemory(csrBytes(p.rows, reserveNnz), "generateCsr")) {
        return false;
    }

    CsrHost m;
    m.rows = p.rows;
    m.cols = p.cols;
    try {
        m.rowPtr.assign(static_cast<size_t>(p.rows) + 1, 0);
        m.colInd.reserve(static_cast<size_t>(reserveNnz));
        m.values.reserve(static_cast<size_t>(reserveNnz));
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "generateCsr: memory allocation failed\n");
        return false;
    }

    std::mt19937_64 rng(p.seed);
    std::uniform_real_distribution<float> valueDist(p.minValue, p.maxValue);
    // Liczba pozycji pomijanych przed kolejnym niezerowym ma rozkład geometryczny.
    // std::geometric_distribution wymaga 0 < p < 1
    const bool useGaps = p.density > 0.0 && p.density < 1.0;
    std::geometric_distribution<int64_t> gapDist(useGaps ? p.density : 0.05);
    int64_t nnz = 0;
    try {
        for (int32_t i = 0; i < p.rows; ++i) {
            int64_t lo, hi;
            allowedColumns(p, i, lo, hi);

            if (p.density > 0.0 && lo <= hi) {
                if (useGaps) {
                    // j rośnie, więc kolumny są posortowane i bez duplikatów.
                    int64_t j = lo - 1;
                    while (true) {
                        j += gapDist(rng) + 1;
                        if (j > hi) {
                            break;
                        }
                        m.colInd.push_back(static_cast<int32_t>(j));
                        m.values.push_back(valueDist(rng));
                    }
                } else {
                    // density == 1: wszystkie dopuszczalne pozycje.
                    for (int64_t j = lo; j <= hi; ++j) {
                        m.colInd.push_back(static_cast<int32_t>(j));
                        m.values.push_back(valueDist(rng));
                    }
                }
            }

            nnz = static_cast<int64_t>(m.colInd.size());
            if (nnz > INT32_MAX) {
                fprintf(stderr, "generateCsr: nnz exceeded int32 limit during generation\n");
                return false;
            }
            m.rowPtr[static_cast<size_t>(i) + 1] = static_cast<int32_t>(nnz);
        }
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "generateCsr: memory allocation failed during generation\n");
        return false;
    }

    out = std::move(m);
    return true;
}

bool generateVector(int32_t n, float minValue, float maxValue, uint64_t seed, std::vector<float>& out)
{
    if (n < 0) {
        fprintf(stderr, "generateVector: negative length %d\n", n);
        return false;
    }
    if (!(minValue <= maxValue)) {
        fprintf(stderr, "generateVector: invalid value range [%g, %g)\n", minValue, maxValue);
        return false;
    }

    std::vector<float> v;
    try {
        v.resize(static_cast<size_t>(n));
    } catch (const std::bad_alloc&) {
        fprintf(stderr, "generateVector: memory allocation failed\n");
        return false;
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> valueDist(minValue, maxValue);
    for (float& x : v) {
        x = valueDist(rng);
    }

    out = std::move(v);
    return true;
}
