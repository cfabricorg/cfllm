// Reference for CFabric's packed load when building with upstream chpl.
#include <stdint.h>
#include <string.h>
static inline float __builtin_cfabric_bf16(uint16_t bits) {
    uint32_t word = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}
