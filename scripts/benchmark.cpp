#include <crsim/sim_capi_v2.h>
#include <chrono>
#include <random>
#include <vector>
using Clock=std::chrono::steady_clock;
extern "C" int run(CrSimV2VecEnv* env, CrSimV2StepMetaBuffers* meta, CrSimV4Out* out, int warm, int steps, double* res) {
    const int n=out->n_env;
    std::mt19937 gen(8100);
    std::vector<int32_t> s(2*n),t(2*n);
    Clock::time_point start;
    for(int k=-warm;k<steps;++k) {
        if(!k) start=Clock::now();
        for(int r=0;r<2*n;r++) {
            auto w=out->packed_u32+r*3712;
            s[r]=t[r]=0;
            unsigned flags=w[176], mask=flags&15;
            if(!mask || gen()%16) continue;
            int p=gen()%__builtin_popcount(mask);
            while(p--) mask&=mask-1;
            int h=__builtin_ctz(mask);
            int tiles[576], count=0;
            for(int j=0;j<18;j++){
                unsigned m=w[104+18*h+j];
                for(;m;m&=m-1) {
                    int u=j*32+__builtin_ctz(m);
                    if(!(flags&(256<<h)) || (u>=18 && u%18)) tiles[count++]=u;
                }
            }
            if(!count) return -20;
            s[r]=h+1;t[r]=tiles[gen()%count];
            if(k>=0) res[2]++;
        }
        auto before=Clock::now();
        int rc=crsim_v2_vecenv_step_v4(env,s.data(),t.data(),s.data()+n,t.data()+n,meta,out);
        auto after=Clock::now();
        if(rc) return rc;
        if(k>=0) res[0]+=std::chrono::duration<double>(after-before).count();
        for(int i=0;i<n;i++){
            if(out->fault[i]) return -100-int(out->fault[i]);
            if(!out->accepted[2*i] || !out->accepted[2*i+1]) return -21;
            if(k>=0 && meta->done[i]) res[3]++;
        }
    }
    res[1]=std::chrono::duration<double>(Clock::now()-start).count();
    return 0;
}
