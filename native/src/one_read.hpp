// One producer, one persistent I/O thread; completion errors are never retried.
#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace gn {
class OneRead {
    std::mutex mutex;
    std::condition_variable changed;
    std::function<void()> task;
    std::exception_ptr error;
    bool issued=false,done=false,stop=false;
    std::thread worker;
    void loop(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            changed.wait(lock,[&]{return stop||bool(task);});
            if(!task)return;
            std::function<void()> run;run.swap(task);
            lock.unlock();
            std::exception_ptr failure;
            try{run();}catch(...){failure=std::current_exception();}
            lock.lock();error=failure;done=true;changed.notify_one();
        }
    }
public:
    OneRead():worker([this]{loop();}){}
    ~OneRead(){
        {std::lock_guard<std::mutex> lock(mutex);stop=true;}
        changed.notify_one();worker.join();
    }
    void submit(std::function<void()> run){
        std::lock_guard<std::mutex> lock(mutex);
        if(issued||!run)throw std::logic_error("read slot unavailable");
        task=std::move(run);issued=true;done=false;changed.notify_one();
    }
    void finish(){
        std::unique_lock<std::mutex> lock(mutex);
        if(!issued)throw std::logic_error("no issued read");
        changed.wait(lock,[&]{return done;});issued=false;
        if(error)std::rethrow_exception(error);
    }
};
}
