// A request owns its authenticated compact prefixes; only the placement outlives KV.
struct PrefixCache {
    struct Slot {
        gn::Parents parents{};
        std::unique_ptr<U[]> ram;
        U* gpu=nullptr;
        ~Slot(){if(gpu)cudaFree(gpu);}
    };
    std::vector<U> placement;
    std::map<int,Slot> slots;
    size_t owned[2]{};
    PrefixCache(const char* path,const char* pin):placement(gn::small(path,768,pin)){
        need(placement.size()==768,"cache map size");
        bool zero=std::all_of(placement.begin(),placement.end(),[](U v){return v==0;});
        const int g=zero?0:(HARPQ_GRANITE_CAP_MIB==288?1:2);
        for(int l=0;l<24;++l){
            auto it=placement.begin()+32*l;
            need(std::count(it,it+32,0)==32-3*g && std::count(it,it+32,1)==g
                 && std::count(it,it+32,2)==2*g,"cache placement quota");
        }
    }
    void clear(){slots.clear();owned[0]=owned[1]=0;}
    struct Fetch {U* body;int actual,prior;size_t file,h2d;};
    int held_depth(int l,int e)const{
        int key=2*(32*l+e);
        bool held=slots.count(key)!=0;
        need(held==(slots.count(key+1)!=0),"unmatched resident projection pair");
        return held?3:0;
    }
    void begin_pair(gn::Reader& reader,int l,int e,int depth){
        int start=held_depth(l,e);
        if(start<depth)reader.begin_pair(l,e,start,depth);
    }
    Fetch fetch(gn::Reader& reader,int l,int e,int p,int depth,U* staging){
        need(depth==3||depth==4,"cache supports only W6/W8 requests");
        const int key=(32*l+e)*2+p,tier=placement.at(key/2);
        const size_t base=8*104*(p?512:1024);
        auto it=slots.find(key);
        if(it==slots.end()){
            auto v=reader.load(l,e,p,depth);
            send(staging,v.body.data(),v.body.size());
            if(tier && v.depth>=3){
                need(v.body.size()>=base,"short W6 prefix");
                auto& slot=slots[key];slot.parents=v.w6;
                if(tier==1){
                    slot.gpu=alloc<U>(base);
                    cudaok(cudaMemcpy(slot.gpu,staging,base,cudaMemcpyDeviceToDevice));
                }else{
                    slot.ram=std::make_unique<U[]>(base);
                    std::copy_n(v.body.data(),base,slot.ram.get());
                }
                owned[tier-1]+=base;
            }
            return {staging,v.depth,0,v.file,v.body.size()};
        }
        auto& slot=it->second;
        gn::Projection suffix;suffix.depth=3;
        if(depth==4)suffix=reader.extend_w6(l,e,p,slot.parents);
        if(tier==1 && suffix.body.empty())return {slot.gpu,suffix.depth,1,suffix.file,0};
        if(tier==1)cudaok(cudaMemcpy(staging,slot.gpu,base,cudaMemcpyDeviceToDevice));
        else send(staging,slot.ram.get(),base);
        if(!suffix.body.empty())send(staging+base,suffix.body.data(),suffix.body.size());
        return {staging,suffix.depth,tier,suffix.file,(tier==2?base:0)+suffix.body.size()};
    }
};
