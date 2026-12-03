// Mnożenie macierzy rzadkich (CSR): macierz x wektor i macierz x macierz.
// Uruchamianie i opis parametrów: printUsage() w options.cpp.

#include "cpu_multiply.h"
#include "csr.h"
#include "csr_device.h"
#include "cuda_utils.h"
#include "generator.h"
#include "gpu_spgemm.h"
#include "gpu_spmv.h"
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

// Tolerancja porównania wyników GPU z CPU: |a - b| <= tol * max(1, |a|, |b|).
// Sumy float liczone w innej kolejności różnią się błędami zaokrągleń, więc nie porównujemy dokładnie.
const float kCompareTol = 1e-3f;

enum class CaseStatus {
    Ok,         // wynik CPU poprawny, wynik GPU (jeśli jest) zgodny z CPU
    Invalid,    // wynik CPU niepoprawny
    Mismatch,   // wynik GPU różni się od CPU
    GpuFailed,  // obliczenie na GPU się nie udało (np. brak pamięci)
    Skipped     // nie udało się przygotować danych albo policzyć wyniku na CPU
};

const char* statusName(CaseStatus s)
{
    switch (s) {
    case CaseStatus::Ok:        return "OK";
    case CaseStatus::Invalid:   return "INVALID";
    case CaseStatus::Mismatch:  return "MISMATCH";
    case CaseStatus::GpuFailed: return "GPU FAIL";
    case CaseStatus::Skipped:   return "SKIPPED";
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
    bool        haveGpu = false;     // czy pomiar na GPU się udał
    TimingStats gpu;
    int32_t     gpuGroup = 0;        // spmv: użyty rozmiar grupy wątków na wiersz
    int64_t     products = 0;        // spgemm: liczba iloczynów a_ik * b_kj (mnożeń)
    SpgemmStats spgemm;              // spgemm: liczba wierszy C obsłużonych przez każdą ścieżkę GPU
};

// Liczba iloczynów a_ik * b_kj w C = A * B: suma długości wierszy B wskazanych przez kolumny A.
// Każdy iloczyn to mnożenie i dodawanie, więc SpGEMM wykonuje 2 * products operacji.
int64_t countProducts(const CsrHost& A, const CsrHost& B)
{
    int64_t products = 0;
    for (int32_t k : A.colInd) {
        products += B.rowPtr[k + 1] - B.rowPtr[k];
    }
    return products;
}

// Minimalna liczba bajtów, które SpMV musi przeczytać i zapisać w pamięci globalnej:
// rowPtr, colInd, values, każdy element x co najmniej raz, zapis y.
// Dzielona przez czas daje efektywną przepustowość (dolne oszacowanie ruchu w pamięci).
double spmvMinBytes(const CaseResult& r)
{
    return (static_cast<double>(r.aRows) + 1.0) * sizeof(int32_t)
         + static_cast<double>(r.nnzA) * (sizeof(int32_t) + sizeof(float))
         + static_cast<double>(r.aCols) * sizeof(float)
         + static_cast<double>(r.aRows) * sizeof(float);
}

// Bajty (albo operacje) na ms -> G/s.
double perSecondG(double amount, double ms)
{
    return ms > 0.0 ? amount / (ms * 1e6) : 0.0;
}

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

// Porównuje wektory z tolerancją |a - b| <= tol * max(1, |a|, |b|) (jak compareCsr).
// Przy pierwszej różnicy wypisuje ją na stderr i zwraca false.
bool compareVectors(const std::vector<float>& a, const std::vector<float>& b, float tol)
{
    if (a.size() != b.size()) {
        fprintf(stderr, "compareVectors: lengths differ (%zu vs %zu)\n", a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        const float scale = std::max(1.0f, std::max(std::fabs(a[i]), std::fabs(b[i])));
        if (!(diff <= tol * scale)) {
            fprintf(stderr, "compareVectors: element %zu differs (%g vs %g, |diff| = %g)\n", i, a[i], b[i], diff);
            return false;
        }
    }
    return true;
}

// y = A * x na GPU. Poza pomiarem: kopiowanie A i x na GPU, alokacja y, rozgrzewka
// i kopiowanie wyniku z powrotem. Mierzone: samo mnożenie (kernel + synchronizacja), repeat razy.
// Rozmiar grupy wątków na wiersz wybierany automatycznie (chooseSpmvGroup).
bool timeGpuSpmv(const CsrHost& A, const std::vector<float>& x, int32_t repeat,
                 TimingStats& stats, std::vector<float>& y, int32_t& usedGroup)
{
    CsrDevice dA;
    DeviceBuffer<float> dx, dy;
    if (!CsrHostToGpu(A, dA) || !VecHostToGpu(x, dx)) {
        return false;
    }
    if (!fitsInDeviceMemory(static_cast<uint64_t>(A.rows) * sizeof(float), "GPU SpMV") ||
        !dy.allocate(static_cast<size_t>(A.rows))) {
        return false;
    }

    // Rozgrzewka (bez pomiaru): pierwsze uruchomienie ładuje kernel na kartę.
    const int32_t autoGroup = 0;
    if (!gpuSpmv(dA, dx, dy, autoGroup, &usedGroup)) {
        return false;
    }
    std::vector<double> times;
    for (int32_t rep = 0; rep < repeat; ++rep) {
        const Clock::time_point t0 = Clock::now();
        const bool ok = gpuSpmv(dA, dx, dy, autoGroup);
        const double ms = msSince(t0);
        if (!ok) {
            return false;
        }
        times.push_back(ms);
    }
    stats = summarize(times);
    return VecGpuToHost(dy, y);
}

// C = A * B na GPU. Poza pomiarem: kopiowanie A i B na GPU, rozgrzewka i kopiowanie C z powrotem.
// Mierzone: całe mnożenie (wszystkie fazy razem z alokacją buforów roboczych i macierzy C), repeat razy.
bool timeGpuSpgemm(const CsrHost& A, const CsrHost& B, int32_t repeat,
                   TimingStats& stats, CsrHost& C, SpgemmStats& pathStats)
{
    CsrDevice dA, dB, dC;
    if (!CsrHostToGpu(A, dA) || !CsrHostToGpu(B, dB)) {
        return false;
    }

    // Rozgrzewka (bez pomiaru): pierwsze uruchomienie ładuje kernele na kartę.
    if (!gpuSpgemm(dA, dB, dC, &pathStats)) {
        return false;
    }
    std::vector<double> times;
    for (int32_t rep = 0; rep < repeat; ++rep) {
        dC = CsrDevice();  // zwolnienie poprzedniego wyniku poza pomiarem
        const Clock::time_point t0 = Clock::now();
        const bool ok = gpuSpgemm(dA, dB, dC);
        const double ms = msSince(t0);
        if (!ok) {
            return false;
        }
        times.push_back(ms);
    }
    stats = summarize(times);
    return CsrGpuToHost(dC, C);
}

// y = A * x: przygotowanie danych, rozgrzewka, repeat pomiarów (CPU i GPU), sprawdzenie wyniku.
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
    if (print) {
        printVector("y", y);
    }
    if (y.size() != static_cast<size_t>(A.rows) || !allFinite(y)) {
        r.status = CaseStatus::Invalid;
        return;
    }

    // GPU i porównanie z wynikiem CPU.
    std::vector<float> yGpu;
    if (!timeGpuSpmv(A, x, repeat, r.gpu, yGpu, r.gpuGroup)) {
        r.status = CaseStatus::GpuFailed;
        return;
    }
    r.haveGpu = true;
    r.status = compareVectors(y, yGpu, kCompareTol) ? CaseStatus::Ok : CaseStatus::Mismatch;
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
    if (A.cols == B.rows) {
        r.products = countProducts(A, B);
    }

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

    if (print) {
        printf("C =\n");
        printCsrDense(C);
    }
    if (!validateCsr(C)) {
        r.status = CaseStatus::Invalid;
        return;
    }

    // GPU i porównanie z wynikiem CPU.
    CsrHost cGpu;
    if (!timeGpuSpgemm(A, B, repeat, r.gpu, cGpu, r.spgemm)) {
        r.status = CaseStatus::GpuFailed;
        return;
    }
    r.haveGpu = true;
    r.status = compareCsr(C, cGpu, kCompareTol) ? CaseStatus::Ok : CaseStatus::Mismatch;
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
    if (r.haveGpu) {
        printf("  GPU:        %.3f ms (median of %d runs, min %.3f, max %.3f), speedup x%.2f",
               r.gpu.medianMs, repeat, r.gpu.minMs, r.gpu.maxMs,
               r.gpu.medianMs > 0.0 ? r.cpu.medianMs / r.gpu.medianMs : 0.0);
        if (spmv) {
            printf(", %d thread(s) per row", r.gpuGroup);
        }
        printf("\n");
        if (spmv) {
            // Efektywna przepustowość (dolne oszacowanie ruchu w pamięci) i wydajność: 2 * nnz operacji.
            const double bytes = spmvMinBytes(r);
            const double flops = 2.0 * static_cast<double>(r.nnzA);
            printf("  SpMV:       CPU %.1f GB/s, %.2f GFLOP/s | GPU %.1f GB/s, %.2f GFLOP/s\n",
                   perSecondG(bytes, r.cpu.medianMs), perSecondG(flops, r.cpu.medianMs),
                   perSecondG(bytes, r.gpu.medianMs), perSecondG(flops, r.gpu.medianMs));
        } else {
            // Wydajność: 2 operacje (mnożenie + dodawanie) na iloczyn.
            const double flops = 2.0 * static_cast<double>(r.products);
            printf("  SpGEMM:     %lld products | CPU %.2f GFLOP/s | GPU %.2f GFLOP/s\n",
                   static_cast<long long>(r.products),
                   perSecondG(flops, r.cpu.medianMs), perSecondG(flops, r.gpu.medianMs));
            printf("  GPU rows:   warp %d, block %d, dense %d, empty %d\n",
                   r.spgemm.warpRows, r.spgemm.blockRows, r.spgemm.denseRows, r.spgemm.emptyRows);
        }
    } else if (r.status == CaseStatus::GpuFailed) {
        printf("  GPU:        failed (see error above)\n");
    }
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
    printf("%-7s %-7s %7s %8s %5s %11s %11s %10s %11s %11s %8s %3s  %s\n",
           "op", "type", "size", "density", "band", "nnz(A)", "nnz(C)", "gen[ms]", "CPU[ms]", "GPU[ms]",
           "speedup", "G", "status");
    fflush(stdout);

    int failed = 0;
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
            printf("%-7s %-7s %7d %8g %5s %11s %11s %10s %11s %11s %8s %3s  %s\n",
                   opName, typeName, bc.size, bc.density, band, "-", "-", "-", "-", "-", "-", "-",
                   statusName(r.status));
        } else {
            char nnzOut[24], gpuMs[24], speedup[24], group[8];
            if (bc.op == Command::Spmv) {
                snprintf(nnzOut, sizeof(nnzOut), "-");
            } else {
                snprintf(nnzOut, sizeof(nnzOut), "%lld", static_cast<long long>(r.nnzOut));
            }
            if (r.haveGpu) {
                snprintf(gpuMs, sizeof(gpuMs), "%.3f", r.gpu.medianMs);
                snprintf(speedup, sizeof(speedup), "%.2f",
                         r.gpu.medianMs > 0.0 ? r.cpu.medianMs / r.gpu.medianMs : 0.0);
            } else {
                snprintf(gpuMs, sizeof(gpuMs), "-");
                snprintf(speedup, sizeof(speedup), "-");
            }
            if (r.haveGpu && bc.op == Command::Spmv) {
                snprintf(group, sizeof(group), "%d", r.gpuGroup);
            } else {
                snprintf(group, sizeof(group), "-");
            }
            printf("%-7s %-7s %7d %8g %5s %11lld %11s %10.2f %11.3f %11s %8s %3s  %s\n",
                   opName, typeName, bc.size, bc.density, band, static_cast<long long>(r.nnzA),
                   nnzOut, r.genMs, r.cpu.medianMs, gpuMs, speedup, group, statusName(r.status));
        }
        fflush(stdout);

        if (r.status != CaseStatus::Ok) {
            ++failed;
        }
    }

    return failed == 0 ? 0 : 1;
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
