// A null destination selects a descriptor. Zero columns identifies a
// 2048-wide vocabulary head with sorted pages. Shift the weight address
// only, keeping the compact row and stride for every output in the tile.
// A group uses concatenated output rows. End offsets saturate at the
// total for short groups.
// Resolve one matrix per warp before loading any BF16 weights.
#define SELECT_PROJECTION() do { \
    if (y) break; \
    if (!cols) { \
        const unsigned long *head=(const unsigned long *)w; \
        const unsigned *pages=(const unsigned *)head[2]; \
        unsigned page=row/128; \
        w=(const unsigned *)head[0]+(pages[page]-page)*128*1024; \
        y=(float *)head[1]; \
        cols=2048; \
    } else { \
        const unsigned long *group=(const unsigned long *)w; \
        unsigned part=(row>=group[0])+(row>=group[1])+(row>=group[2]); \
        unsigned start=part ? group[part-1] : 0; \
        row-=start; \
        rows=group[part]-start; \
        w=(const unsigned *)group[4+part]; \
        y=(float *)group[8+part]; \
    } \
} while (0)
