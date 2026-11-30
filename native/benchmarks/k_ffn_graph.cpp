// Research only: corrected ggml b6000 CPU subgraphs. No filesystem or persistent weight pointer.
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <array>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {
// Single sequential research client, one shared eight-worker team for all four operations.
static ggml_threadpool *workers() {
    static std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool([]{
        auto params=ggml_threadpool_params_default(8);
        return ggml_threadpool_new(&params);
    }(), ggml_threadpool_free);
    return pool.get();
}
struct Plan {
    int rows, cols, k;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx;
    ggml_tensor *weight{}, *input{}, *error{}, *result{};
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<float> residual, first, second;
    std::vector<uint8_t> work;

    Plan(int k_, int r, int c):rows(r),cols(c),k(k_),
        ctx(ggml_init({1<<20, nullptr, true}), ggml_free),
        residual(c),first(r),second(r) {
        if (!ctx || !workers()) throw std::bad_alloc();
        auto *g=ctx.get();
        graph=ggml_new_graph_custom(g,16,false);
        input=ggml_new_tensor_1d(g,GGML_TYPE_F32,c);
        error=ggml_new_tensor_1d(g,GGML_TYPE_F32,c);
        if (k) {
            weight=ggml_new_tensor_2d(g,k==4?GGML_TYPE_Q4_K:GGML_TYPE_Q6_K,c,r);
            auto *a=ggml_mul_mat(g,weight,input);
            auto *b=ggml_mul_mat(g,weight,error);
            a->data=first.data(); b->data=second.data();
            result=ggml_add(g,a,b);
        } else {
            auto *a=ggml_silu(g,input);
            a->data=first.data();
            result=ggml_mul(g,a,error);
        }
        ggml_build_forward_expand(graph,result);
        plan=ggml_graph_plan(graph,8,workers());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
};
}

extern "C" void *hq_ffn_plan(int k,int rows,int cols) {
    if ((k!=4 && k!=6 && k!=0) || rows<=0 || rows>65536 || cols<=0 || cols>16384 ||
        cols%256 || (!k && rows!=cols)) return nullptr;
    try {ggml_cpu_init(); return new Plan(k,rows,cols);} catch (...) {return nullptr;}
}
extern "C" void hq_ffn_free(void *handle) {delete static_cast<Plan*>(handle);}

// The second input is either one admitted weight projection or the private FFN up activation.
extern "C" int hq_ffn_eval(void *handle,const float *x,const void *data,size_t bytes,float *y) {
    auto *p=static_cast<Plan*>(handle);
    if (!p || !x || !data || !y || bytes!=(p->k?ggml_nbytes(p->weight):sizeof(float)*p->cols)) return 1;
    if (p->k) {
        alignas(64) std::array<block_q8_K,64> q;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,q.data(),p->cols);
        for (int j=0;j<p->cols;++j) p->residual[j]=x[j]-q[j/256].d*float(q[j/256].qs[j%256]);
        p->error->data=p->residual.data();
        p->weight->data=const_cast<void*>(data);
    } else p->error->data=const_cast<void*>(data);
    p->input->data=const_cast<float*>(x); p->result->data=y;
    auto status=ggml_graph_compute(p->graph,&p->plan);
    if (p->weight) p->weight->data=nullptr;
    p->input->data=p->error->data=p->result->data=nullptr;
    return status==GGML_STATUS_SUCCESS ? 0 : 2;
}
