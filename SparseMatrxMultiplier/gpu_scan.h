#pragma once

// Suma prefiksowa (scan) na GPU.

#include <cstdint>

// suma prefiksowa w miejscu: data[i] = data[0] + ... + data[i-1], data[0] = 0.
// Algorytm Blellocha (up-sweep / down-sweep) w pamięci współdzielonej, po 512 elementów na blok;
// sumy bloków są skanowane rekurencyjnie i dodawane z powrotem do bloków.
bool gpuExclusiveScan(int64_t* data, int64_t n);
