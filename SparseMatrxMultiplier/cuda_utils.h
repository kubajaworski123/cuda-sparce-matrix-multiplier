#pragma once

// Narzędzia CUDA: sprawdzanie błędów, inicjalizacja urządzenia, kontrola wolnej pamięci GPU.

#include <cuda_runtime.h>

#include <cstdint>

// Sprawdza wynik wywołania CUDA. Przy błędzie wypisuje na stderr wywołanie, plik, linię
// i opis błędu, czyści ostatni błąd CUDA (cudaGetLastError) i zwraca false.
bool checkCuda(cudaError_t err, const char* expr, const char* file, int line);

// Użycie: if (!CUDA_CHECK(cudaMalloc(&p, bytes))) return false;
#define CUDA_CHECK(call) checkCuda((call), #call, __FILE__, __LINE__)

// Wybiera urządzenie 0, sprawdza, czy ma compute capability co najmniej 7.5, i tworzy
// kontekst CUDA (żeby koszt inicjalizacji nie wpadał do pomiarów). Wypisuje nazwę karty
// i jej parametry. Przy braku karty lub błędzie wypisuje komunikat i zwraca false.
bool initDevice();

// Sprawdza, czy alokacja bytes bajtów zmieści się w 90% wolnej pamięci GPU
// (reszta zostaje na bufory robocze bibliotek i sterownika). Gdy się nie mieści
// albo nie da się odczytać stanu pamięci, wypisuje komunikat (z nazwą what) i zwraca false.
bool fitsInDeviceMemory(uint64_t bytes, const char* what);
