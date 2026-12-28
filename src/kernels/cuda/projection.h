// A null destination selects a group. The launch covers the concatenated
// output rows. The three end offsets saturate at the total for short groups.
// Resolve one matrix per warp before loading any BF16 weights.
#define SELECT_PROJECTION() do { \
    if (!y) { \
        const unsigned long *group=(const unsigned long *)w; \
        unsigned part=(row>=group[0])+(row>=group[1])+(row>=group[2]); \
        unsigned start=part ? group[part-1] : 0; \
        row-=start; \
        rows=group[part]-start; \
        w=(const unsigned *)group[4+part]; \
        y=(float *)group[8+part]; \
    } \
} while (0)
