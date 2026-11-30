// Host clocks exist only in the diagnostic build, never the deployment clock.
#pragma once
#ifdef HARPQ_GRANITE_PHASES
#include <chrono>
namespace gnphase {
using Ns=long long;
inline Ns now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();}
struct Counters {Ns file=0,read=0,stage=0,copy=0,terminal=0,h2d=0;};
inline Counters counters;
struct Span {
    Ns& dst; Ns start;
    explicit Span(Ns& d):dst(d),start(now()){}
    ~Span(){dst+=now()-start;}
};
}
#define GN_SPAN(field) gnphase::Span gn_span_##field(gnphase::counters.field)
#else
#define GN_SPAN(field) ((void)0)
#endif
