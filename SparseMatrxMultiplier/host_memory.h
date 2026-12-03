#pragma once

#include <cstdint>

// Sprawdza, czy alokacja `bytes` bajtów w RAM zmieści się.
// Gdy się nie mieści albo nie da się odczytać stanu pamięci, wypisuje komunikat
// na stderr i zwraca false.
bool fitsInHostMemory(uint64_t bytes, const char* what);
