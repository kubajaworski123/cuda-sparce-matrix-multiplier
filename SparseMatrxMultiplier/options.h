#pragma once

// Parametry wywołania programu.
//
//   SparseMatrxMultiplier.exe <polecenie> [--opcja wartość ...]
//
// Polecenia: bench (domyślne), spmv, spgemm, help. Pełny opis: printUsage().

#include "generator.h"

#include <cstdint>
#include <string>

enum class Command { Help, Bench, Spmv, Spgemm };

enum class Source { Generate, File };

struct MatrixSpec {
    Source      source = Source::Generate;
    GenParams   gen;    // gdy Generate; dla B wymiary są ustalane dopiero po uzyskaniu A
    std::string path;   // gdy File
};

struct VectorSpec {
    Source      source = Source::Generate;
    uint64_t    seed = 0;  // gdy Generate; długość wektora = cols(A)
    std::string path;      // gdy File
};

struct Options {
    Command     command = Command::Bench;
    MatrixSpec  a;
    MatrixSpec  b;               // tylko spgemm
    int32_t     bCols = -1;      // tylko spgemm; -1 oznacza cols(A)
    VectorSpec  x;               // tylko spmv
    std::string outPath;         // pusty = bez zapisu wyniku do pliku
    uint64_t    seed = 1;        // ziarno bazowe (A: seed, B: seed + 1, x: seed + 2)
    int32_t     repeat = 5;      // liczba mierzonych powtórzeń (plus jedno rozgrzewające)
    bool        print = false;   // wypisanie małych macierzy i wektorów
};

// Wypełnia opt na podstawie argumentów. Przy nieznanej lub niedozwolonej opcji,
// brakującej lub niepoprawnej wartości albo sprzecznych opcjach wypisuje błąd na stderr
// i zwraca false (opt pozostaje niezmienione).
bool parseArgs(int argc, char** argv, Options& opt);

// Wypisuje opis poleceń i opcji.
void printUsage();
