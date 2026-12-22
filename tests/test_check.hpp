#pragma once

#include <cstdio>
#include <cstdlib>

// Test expressions must execute in optimized builds too.
#define KIMODO_CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(EXIT_FAILURE); \
    } \
} while (false)
