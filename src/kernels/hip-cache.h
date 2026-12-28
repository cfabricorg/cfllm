#ifndef CFLLM_HIP_CACHE_H
#define CFLLM_HIP_CACHE_H
#include <atomic>
#include <cstdint>
#include <mutex>

// Mappings and device allocations live until process exit. Never evict or
// move a published span. Readers can use it while another upload is blocked.
class HipWeights {
    struct Weight {
        const void *host;
        size_t bytes;
        void *device;
    };
    static constexpr unsigned capacity=2048, slots=capacity*2;
    Weight entries[capacity];
    std::atomic<const Weight *> table[slots]{};
    unsigned count=0;
    size_t used=0;
    std::mutex writer;

    unsigned find(const void *host,size_t bytes,void **result) const {
        // Mix high address bits too: many tensors start on page boundaries.
        uint64_t h=(uintptr_t)host ^ bytes;
        h^=h>>16;
        h*=0x9e3779b97f4a7c15ULL;
        unsigned i=(h>>52)%slots;
        while (const Weight *w=table[i].load(std::memory_order_acquire)) {
            if (w->host==host && w->bytes==bytes) {
                *result=w->device;
                return slots;
            }
            i=(i+1)%slots;
        }
        return i;
    }

public:
    template<class Upload>
    int resident(const void *host,size_t bytes,size_t budget,void **result,Upload upload) {
        if (find(host,bytes,result)==slots) return 0;
        std::lock_guard<std::mutex> guard(writer);
        unsigned i=find(host,bytes,result);
        if (i==slots) return 0;
        if (count==capacity || used>budget || bytes>budget-used) return -1;
        if (!upload(host,bytes,result)) return 1;
        Weight *entry=&entries[count++];
        *entry={host,bytes,*result};
        used+=bytes;
        table[i].store(entry,std::memory_order_release);
        return 0;
    }
};
#endif
