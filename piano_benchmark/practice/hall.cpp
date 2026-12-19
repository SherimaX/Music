// Full arrival, bridge and late-field calculation. Overlap-save at arbitrary
// hops no larger than N - filter_length + 1. All audio remains at 48 kHz.
// The caller supplies single-precision real FFT plans and the eleven spectra.
// Each worker has its own plan, work area and an exclusive output interval.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
#ifdef _WIN32
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C" __attribute__((visibility("default")))
#endif
namespace {
struct Pair{float l,r;};
struct FFT {
    void (*forward)(void*,float*,float*);
    void (*backward)(void*,float*,float*);
};
using Clock=std::chrono::steady_clock;
inline __m256 multiply(__m256 a,__m256 b){
    return _mm256_fmaddsub_ps(_mm256_moveldup_ps(a),b,_mm256_mul_ps(_mm256_movehdup_ps(a),_mm256_permute_ps(b,0xb1)));
}
inline void one(float* o,const float* a,const float* q,int n){
    for(int j=0;j<n;j+=8)_mm256_storeu_ps(o+j,multiply(_mm256_loadu_ps(a+j),_mm256_loadu_ps(q+j)));
}
inline void two(float* o,const float* a,const float* q,const float* b,const float* r,int n){
    for(int j=0;j<n;j+=8){
        __m256 y=multiply(_mm256_loadu_ps(a+j),_mm256_loadu_ps(q+j));
        __m256 z=multiply(_mm256_loadu_ps(b+j),_mm256_loadu_ps(r+j));
        _mm256_storeu_ps(o+j,_mm256_add_ps(y,z));
    }
}
inline double timer(Clock::time_point st){return std::chrono::duration<double>(Clock::now()-st).count();}
inline float rmsratio(double a,double b){return float(std::sqrt(a/(b+1.e-26)));}
inline float pp(const float* pd,int np,int i){
    int j=i/48;
    if(j+1>=np||i<0)return 0.f;
    float a=pd[j];return a+(pd[j+1]-a)*float(i%48)*(1.f/48.f);
}
inline double power(float a,float b){return double(a)*a+double(b)*b;}
}
PUBLIC int hall48(FFT* calls,void** plans,int n,int workers,const float* spectra,float* scratch,
        const Pair* dry,const float* pd,int np,int frames,Pair* out,Pair* early,Pair* late,
        float nearDb,float farDb,double* timings,double* stats) {
    int width=n+16,hop=n-131072,stride=6*width;
    if(n<196608 || n%16 || workers<1 || frames<=0 || !calls->forward || !calls->backward)return -1;
    int bins=(frames+hop-1)/hop;
    std::vector<double> energy(5*bins,0.);
    auto start=Clock::now();
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(int j=0;j<bins;j++){
        int worker=omp_get_thread_num(),base=j*hop,take=std::min(hop,frames-base);
        void* fwd=plans[2*worker];void* inv=plans[2*worker+1];
        float* x=scratch+worker*stride;float* y=x+width;
        float* L=y+width;float* F=L+width;float* z=F+width;
        double orig=0.,sym=0.;
        int st=base-(n-hop),i0=std::max(-st,0);
        std::fill_n(x,i0,0.f);std::fill(x+n-hop+take,x+n,0.f);
        float last=-100.f,g=1.f;
        for(int i=i0;i<n-hop+take;i++){
            int k=i+st;float a=dry[k].l,b=dry[k].r;
            float p=pp(pd,np,k);
            if(p!=last){g=std::pow(.14f+.86f*p,.79f);last=p;}
            x[i]=.5f*(a+b)*g;
            if(k>=base)orig+=power(1.075f*a-.075f*b,1.075f*b-.075f*a);
        }
        calls->forward(fwd,x,L);
        one(F,L,spectra,n+2);calls->backward(inv,F,y);
        one(F,L,spectra+width,n+2);calls->backward(inv,F,z);
        for(int i=0;i<take;++i){
            float a=y[n-hop+i],b=z[n-hop+i];early[base+i]={a,b};sym+=power(a,b);
        }
        energy[j]=orig;energy[bins+j]=sym;
    }
    double orig=0.,sym=0.;
    for(int j=0;j<bins;j++){orig+=energy[j];sym+=energy[bins+j];}
    float g=.976f*std::exp2(-22.f*.166096404744368f)*rmsratio(orig,sym);
    timings[0]=timer(start);start=Clock::now();
    // A separate pass is essential. Future strips still need the previous
    // bridge history when the earlier output area is reused for room sound.
    #pragma omp parallel for schedule(static) num_threads(workers)
    for(int j=0;j<bins;j++){
        int base=j*hop,end=std::min(base+hop,frames);
        float last=-100.f,w=1.f;
        for(int k=base;k<end;++k){
            float p=pp(pd,np,k);
            if(p!=last){w=g*std::min(1.f,.28f+.88f*std::pow(p,.63f));last=p;}
            float a=dry[k].l,b=dry[k].r;
            out[k]={1.075f*a-.075f*b+w*early[k].l,1.075f*b-.075f*a+w*early[k].r};
        }
    }
    timings[1]=timer(start);start=Clock::now();
    // Read complete overlapping input blocks before writing any result to out.
    // 'direct' is a caller-owned spare stereo block in the workspace.
    Pair* direct=reinterpret_cast<Pair*>(scratch+size_t(workers)*stride);
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(int j=0;j<bins;j++){
        int worker=omp_get_thread_num(),base=j*hop,take=std::min(hop,frames-base);
        void* fwd=plans[2*worker];void* inv=plans[2*worker+1];
        float* x=scratch+worker*stride;float* y=x+width;
        float* L=y+width;float* R=L+width;float* F=R+width;
        int st=base-(n-hop),i0=std::max(-st,0);
        std::fill_n(x,i0,0.f);std::fill_n(y,i0,0.f);
        std::fill(x+n-hop+take,x+n,0.f);std::fill(y+n-hop+take,y+n,0.f);
        for(int i=i0;i<n-hop+take;++i){x[i]=out[i+st].l;y[i]=out[i+st].r;}
        calls->forward(fwd,x,L);calls->forward(fwd,y,R);
        for(int h=0;h<3;h++){
            const float* Q=spectra+(h==0?2:(h==1?3:7))*width;
            if(h==0)one(F,L,Q,n+2);else two(F,L,Q,R,Q+2*width,n+2);
            calls->backward(inv,F,x);
            if(h==0)one(F,R,Q,n+2);else two(F,L,Q+width,R,Q+3*width,n+2);
            calls->backward(inv,F,y);
            Pair* d=(h==0?direct:(h==1?early:late))+base;
            double sum=0.;
            for(int i=0;i<take;++i){
                float a=x[n-hop+i],b=y[n-hop+i];d[i]={a,b};sum+=power(a,b);
            }
            energy[(h+2)*bins+j]=sum;
        }
    }
    stats[0]=orig;stats[1]=sym;
    for(int h=2;h<5;++h){
        double sum=0.;for(int j=0;j<bins;++j)sum+=energy[h*bins+j];
        stats[h]=sum;
    }
    float a=std::exp2(nearDb*.166096404744368f)*rmsratio(stats[2],stats[3]);
    float b=std::exp2(farDb*.166096404744368f)*rmsratio(stats[2],stats[4]);
    timings[2]=timer(start);start=Clock::now();
    #pragma omp parallel for schedule(static) num_threads(workers)
    for(int i=0;i<frames;++i){
        float ramp=std::max(0.f,1.f-(frames-i)*(1.f/std::min(720000,frames)));
        float v=b*(1.f+.22f*ramp);
        out[i]={direct[i].l+(a*early[i].l+v*late[i].l),direct[i].r+(a*early[i].r+v*late[i].r)};
    }
    timings[3]=timer(start);
    return 0;
}
