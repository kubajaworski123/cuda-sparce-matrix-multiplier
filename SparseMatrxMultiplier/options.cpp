#include "options.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>

namespace {

// Wszystkie znane opcje
const std::set<std::string> kAllOptions = {
    "--type", "--size", "--rows", "--cols", "--density", "--band", "--seed",
    "--b-type", "--b-density", "--b-band", "--b-cols",
    "--a-file", "--b-file", "--x-file", "--out",
    "--repeat", "--print",
};

// Opcje opisujące generowanie A - sprzeczne z --a-file.
const char* const kAGenOptions[] = { "--type", "--size", "--rows", "--cols", "--density", "--band" };
// Opcje opisujące generowanie B - sprzeczne z --b-file.
const char* const kBGenOptions[] = { "--b-type", "--b-density", "--b-band", "--b-cols" };

// Zwraca zbiór opcji dozwolonych dla danego polecenia
std::set<std::string> allowedOptions(Command cmd)
{
    const std::set<std::string> aOptions = {
        "--type", "--size", "--rows", "--cols", "--density", "--band", "--seed", "--a-file",
    };

    std::set<std::string> allowed;
    switch (cmd) {
    case Command::Bench:
        allowed = { "--repeat", "--seed" };
        break;
    case Command::Spmv:
        allowed = aOptions;
        allowed.insert({ "--x-file", "--out", "--repeat", "--print" });
        break;
    case Command::Spgemm:
        allowed = aOptions;
        allowed.insert({ "--b-type", "--b-density", "--b-band", "--b-cols", "--b-file",
                         "--out", "--repeat", "--print" });
        break;
    case Command::Help:
        break;
    }
    return allowed;
}
// Zamienia wartość enuma na tekst
const char* commandName(Command cmd)
{
    switch (cmd) {
    case Command::Bench:  return "bench";
    case Command::Spmv:   return "spmv";
    case Command::Spgemm: return "spgemm";
    case Command::Help:   return "help";
    }
    return "?";
}
// Parsowanie tesktu na int32
bool parseInt32(const std::string& s, int32_t minValue, int32_t maxValue, int32_t& out)
{
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (*end != '\0' || errno == ERANGE || v < minValue || v > maxValue) {
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

// parsowanie tesktu na uint64
bool parseUint64(const std::string& s, uint64_t& out)
{
    if (s.empty() || s[0] == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (*end != '\0' || errno == ERANGE) {
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}
// parsowanie tesktu na double
bool parseDouble(const std::string& s, double minValue, double maxValue, double& out)
{
    if (s.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (*end != '\0' || errno == ERANGE || !std::isfinite(v) || v < minValue || v > maxValue) {
        return false;
    }
    out = v;
    return true;
}
// Parsuje typ macierzy 
bool parseType(const std::string& s, MatrixType& out)
{
    if (s == "random") {
        out = MatrixType::Random;
        return true;
    }
    if (s == "banded") {
        out = MatrixType::Banded;
        return true;
    }
    return false;
}

// Waliduje parametry z argv, sprawdza czy opcję podano, parsuje jej wartość 
class OptionValues {
public:
    explicit OptionValues(const std::map<std::string, std::string>& values) : values_(values) {}

    bool has(const char* name) const { return values_.count(name) != 0; }

    bool getInt32(const char* name, int32_t minValue, int32_t maxValue, int32_t& out) const
    {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return true;
        }
        if (!parseInt32(it->second, minValue, maxValue, out)) {
            fprintf(stderr, "Invalid value for %s: '%s' (expected an integer in [%d, %d])\n",
                    name, it->second.c_str(), minValue, maxValue);
            return false;
        }
        return true;
    }

    bool getUint64(const char* name, uint64_t& out) const
    {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return true;
        }
        if (!parseUint64(it->second, out)) {
            fprintf(stderr, "Invalid value for %s: '%s' (expected a non-negative integer)\n",
                    name, it->second.c_str());
            return false;
        }
        return true;
    }

    bool getDouble(const char* name, double minValue, double maxValue, double& out) const
    {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return true;
        }
        if (!parseDouble(it->second, minValue, maxValue, out)) {
            fprintf(stderr, "Invalid value for %s: '%s' (expected a number in [%g, %g])\n",
                    name, it->second.c_str(), minValue, maxValue);
            return false;
        }
        return true;
    }

    bool getType(const char* name, MatrixType& out) const
    {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return true;
        }
        if (!parseType(it->second, out)) {
            fprintf(stderr, "Invalid value for %s: '%s' (expected 'random' or 'banded')\n",
                    name, it->second.c_str());
            return false;
        }
        return true;
    }

    bool getPath(const char* name, std::string& out) const
    {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return true;
        }
        if (it->second.empty()) {
            fprintf(stderr, "Invalid value for %s: empty path\n", name);
            return false;
        }
        out = it->second;
        return true;
    }

private:
	const std::map<std::string, std::string>& values_; // opcje argv i ich wartości niesparsowane np. "--size" -> "2137"
};

}

bool parseArgs(int argc, char** argv, Options& opt)
{
    Options result;

    // Bez argumentów: zestaw testów z domyślnymi ustawieniami.
    if (argc < 2) {
        result.command = Command::Bench;
        opt = result;
        return true;
    }

	// Pierwszy argument: polecenie
    const std::string cmd = argv[1];
    if (cmd == "bench") {
        result.command = Command::Bench;
    } else if (cmd == "spmv") {
        result.command = Command::Spmv;
    } else if (cmd == "spgemm") {
        result.command = Command::Spgemm;
    } else if (cmd == "help" || cmd == "--help" || cmd == "-h") {
        result.command = Command::Help;
    } else {
        fprintf(stderr, "Unknown command '%s'\n", cmd.c_str());
        return false;
    }

    // Tryb help
    if (result.command == Command::Help) {
        if (argc > 2) {
            fprintf(stderr, "Command 'help' takes no options\n");
            return false;
        }
        opt = result;
        return true;
    }

    // Zebranie par "--opcja wartość".
    const std::set<std::string> allowed = allowedOptions(result.command);
    std::map<std::string, std::string> values;
    for (int i = 2; i < argc; ++i) {
        const std::string name = argv[i];

        if (kAllOptions.count(name) == 0) {
            fprintf(stderr, "Unknown option '%s'\n", name.c_str());
            return false;
        }
        if (allowed.count(name) == 0) {
            fprintf(stderr, "Option %s is not valid for command '%s'\n",
                    name.c_str(), commandName(result.command));
            return false;
        }
        if (values.count(name) != 0 || (name == "--print" && result.print)) {
            fprintf(stderr, "Option %s given more than once\n", name.c_str());
            return false;
        }

        if (name == "--print") {
            result.print = true;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "Missing value for option %s\n", name.c_str());
            return false;
        }
        values[name] = argv[++i];
    }

    const OptionValues v(values);

    // Opcje wspólne.
    if (!v.getUint64("--seed", result.seed) ||
        !v.getInt32("--repeat", 1, 1000, result.repeat)) {
        return false;
    }

    if (result.command == Command::Bench) {
        opt = result;
        return true;
    }

    // Macierz A.
    int32_t size = 1000;
    GenParams a;
    if (!v.getInt32("--size", 1, INT32_MAX, size)) {
        return false;
    }
    a.rows = size;
    a.cols = size;
    if (!v.getInt32("--rows", 1, INT32_MAX, a.rows) ||
        !v.getInt32("--cols", 1, INT32_MAX, a.cols) ||
        !v.getType("--type", a.type) ||
        !v.getDouble("--density", 0.0, 1.0, a.density) ||
        !v.getInt32("--band", 0, INT32_MAX, a.bandwidth)) {
        return false;
    }
    if (v.has("--band") && a.type != MatrixType::Banded) {
        fprintf(stderr, "Option --band requires --type banded\n");
        return false;
    }
    a.seed = result.seed;
    result.a.gen = a;

    if (v.has("--a-file")) {
        for (const char* name : kAGenOptions) {
            if (v.has(name)) {
                fprintf(stderr, "Option %s cannot be combined with --a-file\n", name);
                return false;
            }
        }
        result.a.source = Source::File;
        if (!v.getPath("--a-file", result.a.path)) {
            return false;
        }
    }

    // Macierz B (spgemm): domyślnie te same parametry co A, inne ziarno.
    if (result.command == Command::Spgemm) {
        GenParams b = a;
        b.seed = result.seed + 1;
        if (!v.getType("--b-type", b.type) ||
            !v.getDouble("--b-density", 0.0, 1.0, b.density)) {
            return false;
        }
        // Pasmo z A tylko wtedy, gdy A też jest pasmowa.
        b.bandwidth = (a.type == MatrixType::Banded) ? a.bandwidth : 0;
        if (!v.getInt32("--b-band", 0, INT32_MAX, b.bandwidth) ||
            !v.getInt32("--b-cols", 1, INT32_MAX, result.bCols)) {
            return false;
        }
        if (v.has("--b-band") && b.type != MatrixType::Banded) {
            fprintf(stderr, "Option --b-band requires B to be banded (--b-type banded or --type banded)\n");
            return false;
        }
        result.b.gen = b;

        if (v.has("--b-file")) {
            for (const char* name : kBGenOptions) {
                if (v.has(name)) {
                    fprintf(stderr, "Option %s cannot be combined with --b-file\n", name);
                    return false;
                }
            }
            result.b.source = Source::File;
            if (!v.getPath("--b-file", result.b.path)) {
                return false;
            }
        }
    }

    // Wektor x (spmv).
    if (result.command == Command::Spmv) {
        result.x.seed = result.seed + 2;
        if (v.has("--x-file")) {
            result.x.source = Source::File;
            if (!v.getPath("--x-file", result.x.path)) {
                return false;
            }
        }
    }

    if (!v.getPath("--out", result.outPath)) {
        return false;
    }

    opt = result;
    return true;
}

void printUsage()
{
    printf(
        "Usage: SparseMatrxMultiplier.exe [command] [--option value ...]\n"
        "\n"
        "Commands:\n"
        "  bench    run the predefined benchmark suite (default when no command is given)\n"
        "  spmv     single test: sparse matrix x dense vector (y = A * x)\n"
        "  spgemm   single test: sparse matrix x sparse matrix (C = A * B)\n"
        "  help     show this text\n"
        "\n"
        "Matrix A (spmv, spgemm):\n"
        "  --type random|banded   matrix type (default random)\n"
        "  --size N               rows = cols = N (default 1000)\n"
        "  --rows N, --cols N     dimensions separately (override --size)\n"
        "  --density D            probability of a nonzero, in [0, 1]; for banded: inside the band (default 0.01)\n"
        "  --band B               band half-width, nonzeros only where |i - j| <= B (banded only, default 0)\n"
        "  --seed S               random seed; B uses S + 1, x uses S + 2 (default 1)\n"
        "\n"
        "Matrix B (spgemm only; defaults to the parameters of A, rows(B) = cols(A)):\n"
        "  --b-type, --b-density, --b-band   as for A\n"
        "  --b-cols N             number of columns of B (default cols(A))\n"
        "\n"
        "Execution:\n"
        "  --repeat N             measured runs, median is reported; one extra warm-up run (default 5)\n"
        "  --print                print small matrices and vectors (up to 20 x 20)\n"
        "\n"
        "File mode (reserved, not implemented yet):\n"
        "  --a-file P, --b-file P, --x-file P   read operand from file instead of generating it\n"
        "  --out P                write the result to file\n"
        "\n"
        "bench accepts only --repeat and --seed.\n"
        "\n"
        "Examples:\n"
        "  SparseMatrxMultiplier.exe spgemm --size 5000 --density 0.01\n"
        "  SparseMatrxMultiplier.exe spgemm --type banded --size 20000 --density 1 --band 50 --b-band 10\n"
        "  SparseMatrxMultiplier.exe spmv --size 100000 --density 0.0005 --repeat 20\n");
}
