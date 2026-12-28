#include "../src/kernels/hip-cache.h"
#include <cassert>
#include <future>
#include <thread>

int main() {
    HipWeights cache;
    int data[2049]={};
    void *result=nullptr;
    std::atomic<int> uploads{0};
    auto copy=[&](const void *src,size_t,void **out) {
        ++uploads;
        *out=const_cast<void *>(src);
        return true;
    };
    auto fail=[](const void *,size_t,void **) { return false; };
    assert(cache.resident(data,4,8192,&result,fail)==1);
    assert(cache.resident(data,4,8192,&result,copy)==0 && result==data);
    assert(cache.resident(data,8,11,&result,copy)==-1);
    assert(cache.resident(data,8,12,&result,copy)==0 && uploads==2);

    // Keep the writer busy on a cold miss. A hit must still complete.
    std::promise<void> started, release;
    std::thread writer([&] {
        void *p;
        assert(cache.resident(data+1,4,8192,&p,[&](const void *src,size_t size,void **out) {
            started.set_value();
            release.get_future().wait();
            return copy(src,size,out);
        })==0);
    });
    started.get_future().wait();
    auto hit=std::async(std::launch::async,[&] {
        return cache.resident(data,4,8192,&result,fail);
    });
    auto status=hit.wait_for(std::chrono::seconds(3));
    release.set_value();
    writer.join();
    assert(status==std::future_status::ready && hit.get()==0 && result==data);

    std::thread workers[8];
    for (auto &worker:workers) worker=std::thread([&] {
        for (int i=1;i<=2046;i++) {
            void *p;
            assert(cache.resident(data+i,4,16384,&p,copy)==0 && p==data+i);
        }
    });
    for (auto &worker:workers) worker.join();
    assert(uploads==2048);
    assert(cache.resident(data+2047,4,16384,&result,copy)==-1);
}
