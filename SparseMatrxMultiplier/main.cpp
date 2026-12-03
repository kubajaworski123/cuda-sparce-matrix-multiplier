// Mnożenie macierzy rzadkich (CSR): macierz x wektor i macierz x macierz.
// Uruchamianie i opis parametrów: printUsage() w options.cpp.

#include "cpu_multiply.h"
#include "csr.h"
#include "cuda_utils.h"
#include "generator.h"
#include "options.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct TimingStats {
    double medianMs = 0.0;
    double minMs = 0.0;
    double maxMs = 0.0;
};

// times nie może być puste.
TimingStats summarize(std::vector<double> times)
{
    std::sort(times.begin(), times.end());
    const size_t n = times.size();
    TimingStats s;
    s.medianMs = (n % 2 == 1) ? times[n / 2] : 0.5 * (times[n / 2 - 1] + times[n / 2]);
    s.minMs = times.front();
    s.maxMs = times.back();
    return s;
}

enum class CaseStatus { Ok, Invalid, Skipped };

const char* statusName(CaseStatus s)
{
    switch (s) {
    case CaseStatus::Ok:      return "OK";
    case CaseStatus::Invalid: return "INVALID";
    case CaseStatus::Skipped: return "SKIPPED";
    }
    return "?";
}

// Wynik jednego testu (jednej konfiguracji).
struct CaseResult {
    CaseStatus  status = CaseStatus::Skipped;
    std::string aDesc, bDesc;        // opis pochodzenia operandów
    bool        haveA = false;       // czy operand udało się uzyskać (wygenerować / wczytać)
    bool        haveB = false;
    int32_t     aRows = 0, aCols = 0;
    int64_t     nnzA = 0;
    int32_t     bRows = 0, bCols = 0;
    int64_t     nnzB = 0;            // spmv: długość wektora x
    int32_t     outRows = 0, outCols = 0;
    int64_t     nnzOut = 0;          // spmv: długość wektora y
    double      genMs = 0.0;
    TimingStats cpu;
};

std::string describe(const MatrixSpec& spec)
{
    if (spec.source == Source::File) {
        return "file '" + spec.path + "'";
    }
    char buf[160];
    if (spec.gen.type == MatrixType::Banded) {
        snprintf(buf, sizeof(buf), "banded, band %d, density %g, seed %llu",
                 spec.gen.bandwidth, spec.gen.density, static_cast<unsigned long long>(spec.gen.seed));
    } else {
        snprintf(buf, sizeof(buf), "random, density %g, seed %llu",
                 spec.gen.density, static_cast<unsigned long long>(spec.gen.seed));
    }
    return buf;
}

std::string describe(const VectorSpec& spec)
{
    if (spec.source == Source::File) {
        return "file '" + spec.path + "'";
    }
    char buf[64];
    snprintf(buf, sizeof(buf), "random, seed %llu", static_cast<unsigned long long>(spec.seed));
    return buf;
}

// Generuje macierz albo wczytuje ją z pliku.
bool obtainMatrix(const MatrixSpec& spec, CsrHost& out)
{
    if (spec.source == Source::File) {
        fprintf(stderr, "Reading '%s': file mode is not implemented yet\n", spec.path.c_str());
        return false;
    }
    return generateCsr(spec.gen, out);
}

// Generuje wektor długości n albo wczytuje go z pliku.
bool obtainVector(const VectorSpec& spec, int32_t n, std::vector<float>& out)
{
    if (spec.source == Source::File) {
        fprintf(stderr, "Reading '%s': file mode is not implemented yet\n", spec.path.c_str());
        return false;
    }
    const GenParams defaults;
    return generateVector(n, defaults.minValue, defaults.maxValue, spec.seed, out);
}

void printVector(const char* name, const std::vector<float>& v)
{
    const size_t maxLen = 20;
    if (v.size() > maxLen) {
        printf("%s: vector of length %zu is too long to print (limit %zu)\n", name, v.size(), maxLen);
        return;
    }
    printf("%s =", name);
    for (float x : v) {
        printf(" %7.2f", x);
    }
    printf("\n");
}

bool allFinite(const std::vector<float>& v)
{
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// y = A * x: przygotowanie danych, rozgrzewka, repeat pomiarów, sprawdzenie wyniku.
void runSpmvCase(const MatrixSpec& aSpec, const VectorSpec& xSpec, int32_t repeat, bool print, CaseResult& r)
{
    r = CaseResult();
    r.aDesc = describe(aSpec);
    r.bDesc = describe(xSpec);

    CsrHost A;
    std::vector<float> x, y;

    const Clock::time_point genStart = Clock::now();
    if (!obtainMatrix(aSpec, A)) {
        return;
    }
    r.haveA = true;
    r.aRows = A.rows;
    r.aCols = A.cols;
    r.nnzA = A.nnz();
    if (!obtainVector(xSpec, A.cols, x)) {
        return;
    }
    r.haveB = true;
    r.genMs = msSince(genStart);
    r.nnzB = static_cast<int64_t>(x.size());

    if (print) {
        printf("A =\n");
        printCsrDense(A);
        printVector("x", x);
    }

    // Rozgrzewka (bez pomiaru).
    if (!cpuSpmv(A, x, y)) {
        return;
    }
    std::vector<double> times;
    for (int32_t rep = 0; rep < repeat; ++rep) {
        const Clock::time_point t0 = Clock::now();
        const bool ok = cpuSpmv(A, x, y);
        const double ms = msSince(t0);
        if (!ok) {
            return;
        }
        times.push_back(ms);
    }
    r.cpu = summarize(times);

    r.outRows = static_cast<int32_t>(y.size());
    r.outCols = 1;
    r.nnzOut = static_cast<int64_t>(y.size());
    r.status = (y.size() == static_cast<size_t>(A.rows) && allFinite(y)) ? CaseStatus::Ok : CaseStatus::Invalid;

    if (print) {
        printVector("y", y);
    }
}

// C = A * B: przygotowanie danych, rozgrzewka, repeat pomiarów, sprawdzenie wyniku.
void runSpgemmCase(const MatrixSpec& aSpec, const MatrixSpec& bSpecIn, int32_t bCols,
                   int32_t repeat, bool print, CaseResult& r)
{
    r = CaseResult();
    r.aDesc = describe(aSpec);

    CsrHost A, B, C;

    const Clock::time_point genStart = Clock::now();
    if (!obtainMatrix(aSpec, A)) {
        r.bDesc = describe(bSpecIn);
        return;
    }
    r.haveA = true;
    r.aRows = A.rows;
    r.aCols = A.cols;
    r.nnzA = A.nnz();
    // Wymiary generowanej B zależą od A: rows(B) = cols(A).
    MatrixSpec bSpec = bSpecIn;
    if (bSpec.source == Source::Generate) {
        bSpec.gen.rows = A.cols;
        bSpec.gen.cols = (bCols >= 0) ? bCols : A.cols;
    }
    r.bDesc = describe(bSpec);
    if (!obtainMatrix(bSpec, B)) {
        return;
    }
    r.haveB = true;
    r.genMs = msSince(genStart);
    r.bRows = B.rows;
    r.bCols = B.cols;
    r.nnzB = B.nnz();

    if (print) {
        printf("A =\n");
        printCsrDense(A);
        printf("B =\n");
        printCsrDense(B);
    }

    // Rozgrzewka (bez pomiaru).
    if (!cpuSpgemm(A, B, C)) {
        return;
    }
    std::vector<double> times;
    for (int32_t rep = 0; rep < repeat; ++rep) {
        C = CsrHost();
        const Clock::time_point t0 = Clock::now();
        const bool ok = cpuSpgemm(A, B, C);
        const double ms = msSince(t0);
        if (!ok) {
            return;
        }
        times.push_back(ms);
    }
    r.cpu = summarize(times);

    r.outRows = C.rows;
    r.outCols = C.cols;
    r.nnzOut = C.nnz();
    r.status = validateCsr(C) ? CaseStatus::Ok : CaseStatus::Invalid;

    if (print) {
        printf("C =\n");
        printCsrDense(C);
    }
}

double fillPercent(int64_t nnz, int32_t rows, int32_t cols)
{
    const double total = static_cast<double>(rows) * static_cast<double>(cols);
    return total > 0.0 ? 100.0 * static_cast<double>(nnz) / total : 0.0;
}

void printSingleResult(Command cmd, const CaseResult& r, int32_t repeat)
{
    const bool spmv = (cmd == Command::Spmv);
    printf("\n%s\n", spmv ? "SpMV: y = A * x" : "SpGEMM: C = A * B");
    if (r.haveA) {
        printf("  A: %-45s %d x %d, nnz %lld (%.3f%% fill)\n", r.aDesc.c_str(),
               r.aRows, r.aCols, static_cast<long long>(r.nnzA), fillPercent(r.nnzA, r.aRows, r.aCols));
    } else {
        printf("  A: %s\n", r.aDesc.c_str());
    }
    if (!r.haveB) {
        printf("  %s: %s\n", spmv ? "x" : "B", r.bDesc.c_str());
    } else if (spmv) {
        printf("  x: %-45s length %lld\n", r.bDesc.c_str(), static_cast<long long>(r.nnzB));
    } else {
        printf("  B: %-45s %d x %d, nnz %lld (%.3f%% fill)\n", r.bDesc.c_str(),
               r.bRows, r.bCols, static_cast<long long>(r.nnzB), fillPercent(r.nnzB, r.bRows, r.bCols));
    }

    if (r.status == CaseStatus::Skipped) {
        printf("  status: SKIPPED (see error above)\n");
        return;
    }

    if (spmv) {
        printf("  y: length %lld\n", static_cast<long long>(r.nnzOut));
    } else {
        printf("  C: %d x %d, nnz %lld (%.3f%% fill)\n", r.outRows, r.outCols,
               static_cast<long long>(r.nnzOut), fillPercent(r.nnzOut, r.outRows, r.outCols));
    }
    printf("  generation: %.2f ms\n", r.genMs);
    printf("  CPU:        %.3f ms (median of %d runs, min %.3f, max %.3f)\n",
           r.cpu.medianMs, repeat, r.cpu.minMs, r.cpu.maxMs);
    printf("  status:     %s\n", statusName(r.status));
}

int runSingle(const Options& opt)
{
    if (!opt.outPath.empty()) {
        fprintf(stderr, "Writing the result to '%s': file mode is not implemented yet\n", opt.outPath.c_str());
        return 1;
    }

    CaseResult r;
    if (opt.command == Command::Spmv) {
        runSpmvCase(opt.a, opt.x, opt.repeat, opt.print, r);
    } else {
        runSpgemmCase(opt.a, opt.b, opt.bCols, opt.repeat, opt.print, r);
    }
    fflush(stderr);
    printSingleResult(opt.command, r, opt.repeat);
    return (r.status == CaseStatus::Ok) ? 0 : 1;
}

// Jedna konfiguracja zestawu testów: macierze kwadratowe size x size, A i B o tych samych parametrach.
struct BenchCase {
    Command    op;
    MatrixType type;
    int32_t    size;
    double     density;
    int32_t    band;
};

const BenchCase kBenchCases[] = {
    // SpMV, macierze losowe
    { Command::Spmv,   MatrixType::Random,   1000, 0.01,  0 },
    { Command::Spmv,   MatrixType::Random,  10000, 0.01,  0 },
    { Command::Spmv,   MatrixType::Random,  50000, 0.005, 0 },
    // SpMV, macierze pasmowe (pełne pasmo)
    { Command::Spmv,   MatrixType::Banded,  10000, 1.0,   1 },
    { Command::Spmv,   MatrixType::Banded,  10000, 1.0,   100 },
    { Command::Spmv,   MatrixType::Banded, 100000, 1.0,   10 },
    // SpGEMM, macierze losowe
    { Command::Spgemm, MatrixType::Random,   1000, 0.01,  0 },
    { Command::Spgemm, MatrixType::Random,   1000, 0.05,  0 },
    { Command::Spgemm, MatrixType::Random,   5000, 0.01,  0 },
    // SpGEMM, macierze pasmowe (pełne pasmo)
    { Command::Spgemm, MatrixType::Banded,  10000, 1.0,   1 },
    { Command::Spgemm, MatrixType::Banded,  10000, 1.0,   50 },
    { Command::Spgemm, MatrixType::Banded,  50000, 1.0,   10 },
};

int runBench(const Options& opt)
{
    printf("Benchmark: %zu cases, median of %d runs (+1 warm-up), seed %llu\n\n",
           sizeof(kBenchCases) / sizeof(kBenchCases[0]), opt.repeat,
           static_cast<unsigned long long>(opt.seed));
    printf("%-7s %-7s %7s %8s %5s %11s %11s %10s %11s  %s\n",
           "op", "type", "size", "density", "band", "nnz(A)", "nnz(C)", "gen[ms]", "CPU[ms]", "status");
    fflush(stdout);

    int invalid = 0;
    for (const BenchCase& bc : kBenchCases) {
        MatrixSpec a;
        a.gen.type = bc.type;
        a.gen.rows = bc.size;
        a.gen.cols = bc.size;
        a.gen.density = bc.density;
        a.gen.bandwidth = bc.band;
        a.gen.seed = opt.seed;

        CaseResult r;
        if (bc.op == Command::Spmv) {
            VectorSpec x;
            x.seed = opt.seed + 2;
            runSpmvCase(a, x, opt.repeat, false, r);
        } else {
            MatrixSpec b = a;
            b.gen.seed = opt.seed + 1;
            runSpgemmCase(a, b, -1, opt.repeat, false, r);
        }
        fflush(stderr);

        char band[16];
        if (bc.type == MatrixType::Banded) {
            snprintf(band, sizeof(band), "%d", bc.band);
        } else {
            snprintf(band, sizeof(band), "-");
        }
        const char* opName = (bc.op == Command::Spmv) ? "spmv" : "spgemm";
        const char* typeName = (bc.type == MatrixType::Banded) ? "banded" : "random";

        if (r.status == CaseStatus::Skipped) {
            printf("%-7s %-7s %7d %8g %5s %11s %11s %10s %11s  %s\n",
                   opName, typeName, bc.size, bc.density, band, "-", "-", "-", "-", statusName(r.status));
        } else {
            char nnzOut[24];
            if (bc.op == Command::Spmv) {
                snprintf(nnzOut, sizeof(nnzOut), "-");
            } else {
                snprintf(nnzOut, sizeof(nnzOut), "%lld", static_cast<long long>(r.nnzOut));
            }
            printf("%-7s %-7s %7d %8g %5s %11lld %11s %10.2f %11.3f  %s\n",
                   opName, typeName, bc.size, bc.density, band, static_cast<long long>(r.nnzA),
                   nnzOut, r.genMs, r.cpu.medianMs, statusName(r.status));
        }
        fflush(stdout);

        if (r.status == CaseStatus::Invalid) {
            ++invalid;
        }
    }

    return invalid == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    Options opt;
    if (!parseArgs(argc, argv, opt)) {
        fprintf(stderr, "Run 'SparseMatrxMultiplier.exe help' for usage.\n");
        return 1;
    }

#ifdef _DEBUG
    if (opt.command != Command::Help) {
        printf("WARNING: Debug build - timings are not representative, use the Release configuration.\n\n");
    }
#endif

    // Inicjalizacja GPU przed pomiarami: koszt utworzenia kontekstu CUDA nie wpada do czasów.
    if (opt.command != Command::Help) {
        if (!initDevice()) {
            return 1;
        }
    }

    switch (opt.command) {
    case Command::Help:
        printUsage();
        return 0;
    case Command::Bench:
        return runBench(opt);
    case Command::Spmv:
    case Command::Spgemm:
        return runSingle(opt);
    }
    return 1;
}
