/* CUDA 12.6 / Linux: device activity, not elapsed time between queued CUDA events.
 * Private diagnostic only. All activities use the same clock as Python monotonic_ns. */
#include <cupti_activity.h>
#include <cupti_result.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>

static FILE *sink;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int invalid;
static CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                    CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET};
static uint64_t CUPTIAPI timestamp(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static int ok(CUptiResult r) {
    if (r == CUPTI_SUCCESS) return 1;
    const char *s = NULL;
    cuptiGetResultString(r, &s);
    fprintf(stderr, "stream CUPTI: %d %s\n", r, s ? s : "unknown");
    return 0;
}
static void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *records) {
    *size = 1 << 20; *records = 0;
    if (posix_memalign((void **)buf, 16, *size)) abort();
}
static void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf,
                               size_t size, size_t valid) {
    (void)size;
    CUpti_Activity *record = NULL;
    CUptiResult r;
    pthread_mutex_lock(&lock);
    while ((r = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
        uint64_t a, b, n = 0; const char *name; unsigned device;
        if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const CUpti_ActivityKernel9 *k = (void *)record;
            a=k->start; b=k->end; device=k->deviceId; name=k->name;
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const CUpti_ActivityMemcpy5 *c = (void *)record;
            a=c->start; b=c->end; device=c->deviceId; n=c->bytes;
            name=c->copyKind==CUPTI_ACTIVITY_MEMCPY_KIND_HTOD ? "h2d" : "other_copy";
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            const CUpti_ActivityMemset4 *c = (void *)record;
            a=c->start; b=c->end; device=c->deviceId; n=c->bytes; name="memset";
        } else {invalid=1; continue;}
        if (!name || !a || b <= a || device != 0) {invalid=1; continue;}
        if (fprintf(sink,"%llu\t%llu\t%llu\t%s\n",(unsigned long long)a,
                    (unsigned long long)b,(unsigned long long)n,name)<0) invalid=1;
    }
    size_t dropped=0;
    if (r!=CUPTI_ERROR_MAX_LIMIT_REACHED || !ok(cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped)) || dropped)
        invalid=1;
    pthread_mutex_unlock(&lock);
    free(buf);
}
int stream_start(const char *path) {
    sink=fopen(path,"wx"); if (!sink) return 1;
    if (!ok(cuptiActivityRegisterTimestampCallback(timestamp)) ||
        !ok(cuptiActivityRegisterCallbacks(request,complete))) return 2;
    for (unsigned k=0;k<3;k++) if (!ok(cuptiActivityEnable(kinds[k]))) return 3;
    return 0;
}
int stream_stop(void) {
    for (unsigned k=0;k<3;k++) if (!ok(cuptiActivityDisable(kinds[k]))) return 1;
    if (!ok(cuptiActivityFlushAll(0))) return 2;
    return fclose(sink)!=0 || invalid ? 3 : 0;
}
