#include "../src/one_read.hpp"
#include <atomic>
#include <future>
#include <stdexcept>
int main(){
    std::atomic<int> count{0};
    {
        gn::OneRead worker;
        std::promise<void> started,release;
        auto gate=release.get_future();
        worker.submit([&]{started.set_value();gate.wait();++count;});
        started.get_future().wait();
        bool rejected=false;
        try{worker.submit([]{});}catch(const std::logic_error&){rejected=true;}
        release.set_value();worker.finish();
        if(!rejected||count!=1)return 1;
        worker.submit([]{throw std::runtime_error("short read");});
        try{worker.finish();return 2;}catch(const std::runtime_error&){}
        worker.submit([&]{++count;});
    }
    return count==2?0:3;
}
