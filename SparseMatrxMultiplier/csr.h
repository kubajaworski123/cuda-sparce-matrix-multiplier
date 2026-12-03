#pragma once

// Model danych macierzy rzadkiej w formacie CSR (Compressed Sparse Row).
//
// Układ pamięci jest zgodny z tym, czego oczekuje cuSPARSE,
// dzięki czemu przekazanie danych do biblioteki nie wymaga żadnej konwersji.
#include <cstdint>
#include <vector>

// Macierz CSR w pamięci hosta. Struktura tablic: trzy ciągłe tablice.
// Indeksy int32_t odpowiadają CUSPARSE_INDEX_32I, wartości float - CUDA_R_32F.
struct CsrHost {
    int32_t rows = 0;
    int32_t cols = 0;
    std::vector<int32_t> rowPtr;  // rozmiar rows + 1; wiersz i zajmuje [rowPtr[i], rowPtr[i+1])
    std::vector<int32_t> colInd;  // rozmiar nnz; indeksy kolumn kolejnych niezerowych
    std::vector<float>   values;  // rozmiar nnz; wartości kolejnych niezerowych

    // Liczba zapisanych elementów.
    int32_t nnz() const { return rowPtr.empty() ? 0 : rowPtr.back(); }
};

// Zapisuje do out pustą (bez niezerowych) macierz rows x cols: rowPtr wypełnione zerami.
// Dla ujemnych wymiarów wypisuje błąd na stderr, zwraca false i nie modyfikuje out.
bool makeEmptyCsr(int32_t rows, int32_t cols, CsrHost& out);

// Sprawdza poprawność macierzy. Przy pierwszym naruszeniu wypisuje na stderr i zwraca false.
bool validateCsr(const CsrHost& m);

// Liczba bajtów potrzebna na macierz CSR o podanej liczbie wierszy i niezerowych.
// Dla błędnych argumentów (ujemne lub zbyt duże) wypisuje błąd na stderr i zwraca UINT64_MAX.
uint64_t csrBytes(int64_t rows, int64_t nnz);

// Porównuje dwie macierze: wymiary i struktura (rowPtr, colInd) muszą być identyczne,
// wartości muszą być zgodne z tolerancją:
//     |a - b| <= relTol * max(1, |a|, |b|)
// (dla dużych wartości tolerancja względna, dla bliskich zeru - bezwzględna równa relTol).
// Przy pierwszej różnicy wypisuje ją na stderr i zwraca false.
bool compareCsr(const CsrHost& a, const CsrHost& b, float Tol);

// Wypisuje małą macierz (do 20 x 20) w postaci gęstej - do debugowania.
// Dla większych macierzy wypisuje tylko informację, że jest za duża.
void printCsrDense(const CsrHost& m);
