// Bounded CUPTI 12.6 activity capture (one synchronized forward in this process).
#include <cupti_activity.h>
#include <array>
#include <cstdlib>
#include <ctime>
#include <mutex>

struct Row { uint64_t start,end,bytes; uint32_t kind,subtype,device,stream; };
namespace {
constexpr size_t capacity=32768;
std::array<Row,capacity> rows;
size_t used=0; bool failed=false;
std::mutex lock;
constexpr CUpti_ActivityKind kinds[]={CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                      CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET};
uint64_t CUPTIAPI now() {
    timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);
    return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;
}
void CUPTIAPI request(uint8_t **buffer,size_t *size,size_t *max) {
    *size=1<<20; *max=0; *buffer=static_cast<uint8_t*>(std::aligned_alloc(64,*size));
    if (!*buffer) *size=0;
}
void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t *buf,size_t,size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *item=nullptr; CUptiResult rc=CUPTI_SUCCESS;
    while (valid && (rc=cuptiActivityGetNextRecord(buf,valid,&item))==CUPTI_SUCCESS) {
        Row v{};
        if (item->kind==kinds[0]) {
            auto *p=reinterpret_cast<CUpti_ActivityKernel9*>(item);
            v={p->start,p->end,0,0,0,p->deviceId,p->streamId};
        } else if (item->kind==kinds[1]) {
            auto *p=reinterpret_cast<CUpti_ActivityMemcpy5*>(item);
            v={p->start,p->end,p->bytes,1,p->copyKind,p->deviceId,p->streamId};
        } else if (item->kind==kinds[2]) {
            auto *p=reinterpret_cast<CUpti_ActivityMemset4*>(item);
            v={p->start,p->end,p->bytes,2,0,p->deviceId,p->streamId};
        } else continue;
        if (used==capacity) failed=true;
        else rows[used++]=v;
    }
    size_t dropped=0;
    if ((valid && rc!=CUPTI_ERROR_MAX_LIMIT_REACHED) ||
        cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped)!=CUPTI_SUCCESS || dropped) failed=true;
    std::free(buf);
}
}
extern "C" int hq_span_begin() {
    if (auto rc=cuptiActivityRegisterTimestampCallback(now)) return rc;
    if (auto rc=cuptiActivityRegisterCallbacks(request,complete)) return rc;
    for (auto k:kinds) if (auto rc=cuptiActivityEnable(k)) return rc;
    return 0;
}
extern "C" int hq_span_end(const Row **data,size_t *n) {
    for (auto k:kinds) if (auto rc=cuptiActivityDisable(k)) return rc;
    if (auto rc=cuptiActivityFlushAll(0)) return rc;
    std::lock_guard<std::mutex> guard(lock);
    if (failed || !used) return -1;
    *data=rows.data(); *n=used; return 0;
}
