#ifndef CFLLM_VOCAB_H
#define CFLLM_VOCAB_H

enum { VOCAB_PAGE=128 };
int cf_vocab_pages(const int *hits,int pages,int common,int control,int budget,int *selected);

// Keep the full final page (possibly short) for the tokenizer's controls.
// Drop complete pages until the projection fits the requested upper bound.
static inline int vocab_budget(int requested,int width) {
    if (!requested || requested>=width) return width;
    if (width==512) return requested>=259 ? requested : 0;
    if (requested<4096) return 0;
    return width-((width-requested+VOCAB_PAGE-1)/VOCAB_PAGE)*VOCAB_PAGE;
}

static inline int vocab_page_count(int rows) {
    return (rows+VOCAB_PAGE-1)/VOCAB_PAGE;
}

static inline int vocab_select(const int *hits,int width,int first_control,int rows,int *selected) {
    int pages=vocab_page_count(width), budget=vocab_page_count(rows);
    int control=first_control/VOCAB_PAGE;
    int common=budget/2, available=budget-(pages-control);
    if (common>available) common=available;
    if (common<2) return 1;
    return cf_vocab_pages(hits,pages,common,control,budget,selected)!=budget;
}

static inline int vocab_token(const int *pages,int row) {
    return pages[row/VOCAB_PAGE]*VOCAB_PAGE+row%VOCAB_PAGE;
}
#endif
