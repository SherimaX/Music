// Short, uniform overlap-save for all 11 time-invariant acoustic paths.
// The history wraps independently for each contiguous packet of blocks.
// Only the valid second half of a transform contributes to stereo PCM.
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
inline double timer(Clock::time_point st){return std::chrono::duration<double>(Clock::now()-st).count();}
inline float rmsratio(double a,double b){return float(std::sqrt(a/(b+1.e-26)));}
inline float pp(const float* pd,int np,int i){
    int j=i/48;
    if(j+1>=np||i<0)return 0.f;
    float a=pd[j];return a+(pd[j+1]-a)*float(i%48)*(1.f/48.f);
}
inline double power(float a,float b){return double(a)*a+double(b)*b;}
}

namespace {
inline __m256 load8(const float* p){return _mm256_loadu_ps(p);}
inline void put8(float* p,__m256 x){_mm256_storeu_ps(p,x);}
inline __m256 mac(__m256 z,__m256 a,__m256 b){
    const __m256 rp=_mm256_moveldup_ps(a), ip=_mm256_movehdup_ps(a);
    const __m256 ib=_mm256_permute_ps(b,0xb1);
    const __m256 s=_mm256_setr_ps(-0.f,0.f,-0.f,0.f,-0.f,0.f,-0.f,0.f);
    return _mm256_fmadd_ps(rp,b,_mm256_fmadd_ps(_mm256_xor_ps(ip,s),ib,z));
}
inline void deinterleave(const Pair* p,float* l,float* r,int count) {
    int i=0;
    for(;i+8<=count;i+=8){
        const auto a=load8(&p[i].l),b=load8(&p[i+4].l);
        const auto x=_mm256_permute2f128_ps(a,b,0x20),y=_mm256_permute2f128_ps(a,b,0x31);
        put8(l+i,_mm256_shuffle_ps(x,y,_MM_SHUFFLE(2,0,2,0)));
        put8(r+i,_mm256_shuffle_ps(x,y,_MM_SHUFFLE(3,1,3,1)));
    }
    for(;i<count;i++){l[i]=p[i].l;r[i]=p[i].r;}
}
inline double storepower(Pair* out,const float* a,const float* b,int count) {
    __m256d A=_mm256_setzero_pd(),B=A;
    int i=0;
    for(;i+8<=count;i+=8){
        const auto x=load8(a+i),y=load8(b+i);
        const auto u=_mm256_unpacklo_ps(x,y),v=_mm256_unpackhi_ps(x,y);
        put8(&out[i].l,_mm256_permute2f128_ps(u,v,0x20));
        put8(&out[i+4].l,_mm256_permute2f128_ps(u,v,0x31));
        const auto ul=_mm256_cvtps_pd(_mm256_castps256_ps128(u)),uh=_mm256_cvtps_pd(_mm256_extractf128_ps(u,1));
        const auto vl=_mm256_cvtps_pd(_mm256_castps256_ps128(v)),vh=_mm256_cvtps_pd(_mm256_extractf128_ps(v,1));
        A=_mm256_fmadd_pd(ul,ul,_mm256_fmadd_pd(uh,uh,A));B=_mm256_fmadd_pd(vl,vl,_mm256_fmadd_pd(vh,vh,B));
    }
    double q[4];_mm256_storeu_pd(q,_mm256_add_pd(A,B));
    double sum=q[0]+q[1]+q[2]+q[3];
    for(;i<count;i++){out[i]={a[i],b[i]};sum+=power(a[i],b[i]);}
    return sum;
}
// One pass over each fresh input hop. The preceding hop lives in
// the unused half of the spectral scratch during the bridge solve.
// Held pedal positions cover long equal-gain stretches. Preserve the
// original per-sample power law on the moving part of every stroke.
inline void mono(const Pair* src,float* dst,int n,float gain){
    const auto w=_mm256_set1_ps(.5f*gain);
    int i=0;
    for(;i+8<=n;i+=8){
        const auto a=load8(&src[i].l),b=load8(&src[i+4].l);
        auto z=_mm256_hadd_ps(a,b);
        z=_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(z),0xd8));
        put8(dst+i,_mm256_mul_ps(z,w));
    }
    for(;i<n;i++)dst[i]=.5f*(src[i].l+src[i].r)*gain;
}
inline void excite(const Pair* src,float* dst,int base,int n,const float* pd,int np) {
    const int end=base+n;
    for(int k=base;k<end;){
        int t=k/48,stop=std::min(end,(t+1)*48);
        if(t+1>=np){
            mono(src+k,dst+(k-base),end-k,std::pow(.14f,.79f));
            break;
        }
        if(pd[t]==pd[t+1]){
            for(int i=t+1;i+1<np && stop<end && pd[i]==pd[i+1];++i)stop=std::min(end,stop+48);
            mono(src+k,dst+(k-base),stop-k,std::pow(.14f+.86f*pd[t],.79f));
            k=stop;
        }else{
            for(;k<stop;k++){
                float w=std::pow(.14f+.86f*pp(pd,np,k),.79f);
                dst[k-base]=.5f*(src[k].l+src[k].r)*w;
            }
        }
    }
}
inline double widePower(const Pair* src,int n){
    __m256d a=_mm256_setzero_pd(),b=a;
    const auto p=_mm256_set1_ps(1.075f),q=_mm256_set1_ps(.075f);
    int i=0;
    for(;i+4<=n;i+=4){
        const auto x=load8(&src[i].l),y=_mm256_permute_ps(x,0xb1);
        const auto z=_mm256_sub_ps(_mm256_mul_ps(x,p),_mm256_mul_ps(y,q));
        const auto l=_mm256_cvtps_pd(_mm256_castps256_ps128(z)),r=_mm256_cvtps_pd(_mm256_extractf128_ps(z,1));
        a=_mm256_fmadd_pd(l,l,a);b=_mm256_fmadd_pd(r,r,b);
    }
    double t[4];_mm256_storeu_pd(t,_mm256_add_pd(a,b));
    double s=t[0]+t[1]+t[2]+t[3];
    for(;i<n;++i)s+=power(1.075f*src[i].l-.075f*src[i].r,1.075f*src[i].r-.075f*src[i].l);
    return s;
}
inline void wetPart(const Pair* dry,const Pair* wet,Pair* out,float w,int count){
    int i=0;
    const auto p=_mm256_set1_ps(1.075f),q=_mm256_set1_ps(.075f),v=_mm256_set1_ps(w);
    for(;i+4<=count;i+=4){
        const auto x=load8(&dry[i].l),y=_mm256_permute_ps(x,0xb1);
        auto z=_mm256_sub_ps(_mm256_mul_ps(x,p),_mm256_mul_ps(y,q));
        put8(&out[i].l,_mm256_add_ps(z,_mm256_mul_ps(load8(&wet[i].l),v)));
    }
    for(;i<count;++i){
        float a=dry[i].l,b=dry[i].r;
        out[i]={1.075f*a-.075f*b+w*wet[i].l,1.075f*b-.075f*a+w*wet[i].r};
    }
}
inline void bridge(float* l,float* r,float** hist,const float* filt,int bins,int stride,int parts){
    const float* rf=filt+parts*stride;
    for(int i=0;i<bins;i+=8){
        __m256 x=_mm256_setzero_ps(),y=x;
        for(int a=0;a<parts;a++){
            __m256 z=load8(hist[a]+i);int j=a*stride+i;
            x=mac(x,z,load8(filt+j));y=mac(y,z,load8(rf+j));
        }
        put8(l+i,x);put8(r+i,y);
    }
}
inline void field(float* l,float* r,float** L,float** R,const float* filt,int bins,int stride,int parts,bool eq){
    if(eq && parts==1){
        for(int i=0;i<bins;i+=8){
            auto h=load8(filt+i);
            put8(l+i,multiply(load8(L[0]+i),h));put8(r+i,multiply(load8(R[0]+i),h));
        }
        return;
    }
    if(eq){
        for(int i=0;i<bins;i+=8){
            auto x=_mm256_setzero_ps(),y=x;
            for(int a=0;a<parts;a++){
                auto h=load8(filt+a*stride+i);x=mac(x,load8(L[a]+i),h);y=mac(y,load8(R[a]+i),h);
            }
            put8(l+i,x);put8(r+i,y);
        }
        return;
    }
    const int step=parts*stride;
    for(int i=0;i<bins;i+=8){
        auto x=_mm256_setzero_ps(),y=x;
        for(int a=0;a<parts;a++){
            auto h=load8(L[a]+i),k=load8(R[a]+i);
            const auto f=filt+a*stride+i;
            x=mac(x,h,load8(f));y=mac(y,h,load8(f+step));
            x=mac(x,k,load8(f+2*step));y=mac(y,k,load8(f+3*step));
        }
        put8(l+i,x);put8(r+i,y);
    }
}
}
PUBLIC int studio48(FFT* calls,void** plans,int n,int workers,const float* spectra,float* scratch,
        const Pair* dry,const float* pd,int np,int frames,Pair* out,Pair* early,Pair* late,
        float nearDb,float farDb,double* timings,double* stats,const int* parts,int packet) {
    if(n<8192||n%16||workers<1||frames<=0||packet<1||!calls->forward||!calls->backward)return -1;
    const int m=parts[0],p=parts[3];
    for(int k=0;k<4;k++)if(parts[k]<1||parts[k]>p||parts[k]>32)return -1;
    const int width=n+16,hop=n/2,stride=(4+2*p)*width;
    const int taps[3]={2*m,2*m+parts[1],2*m+parts[1]+4*parts[2]};
    const int bins=(frames+hop-1)/hop, blocks=(bins+packet-1)/packet;
    Pair* direct=reinterpret_cast<Pair*>(scratch+size_t(workers)*stride);
    std::vector<double> energy(5*bins,0.);
    auto start=Clock::now();
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(int chunk=0;chunk<blocks;chunk++){
        const int worker=omp_get_thread_num(),first=chunk*packet,end=std::min(bins,first+packet);
        void* fwd=plans[2*worker];void* inv=plans[2*worker+1];
        float* x=scratch+size_t(worker)*stride;float* y=x+width;
        float* A=y+width;float* B=A+width;float* data=B+width;
        float* history[32]={};float* previous=data+m*width;
        bool have=false;
        for(int a=0;a<m;a++)history[a]=data+a*width;
        for(int j=first-m+1;j<end;++j){
            float* h=history[m-1];
            for(int k=m-1;k>0;k--)history[k]=history[k-1];history[0]=h;
            if(j<0){std::fill_n(h,width,0.f);continue;}
            int base=j*hop,take=std::min(hop,frames-base);
            if(have)std::copy_n(previous,hop,x);
            else if(base>=hop)excite(dry,x,base-hop,hop,pd,np);
            else std::fill_n(x,hop,0.f);
            excite(dry,x+hop,base,take,pd,np);
            if(take<hop)std::fill(x+hop+take,x+n,0.f);
            if(j+1<end){std::copy_n(x+hop,hop,previous);have=true;}
            calls->forward(fwd,x,h);
            if(j<first)continue;
            energy[j]=widePower(dry+base,take);
            bridge(A,B,history,spectra,n+2,width,m);
            calls->backward(inv,A,x);calls->backward(inv,B,y);
            energy[bins+j]=storepower(early+base,x+hop,y+hop,take);
        }
    }
    double orig=0.,sym=0.;
    for(int j=0;j<bins;j++){orig+=energy[j];sym+=energy[bins+j];}
    float g=.976f*std::exp2(-22.f*.166096404744368f)*rmsratio(orig,sym);
    timings[0]=timer(start);start=Clock::now();
    #pragma omp parallel for schedule(dynamic,4) num_threads(workers)
    for(int j=0;j<bins;j++){
        int base=j*hop,end=std::min(base+hop,frames);
        for(int k=base;k<end;){
            int t=k/48,stop=std::min(end,(t+1)*48);
            if(t+1>=np || pd[t]==pd[t+1]){
                if(t+1>=np)stop=end;
                else for(int i=t+1;i+1<np && stop<end && pd[i]==pd[i+1];++i)stop=std::min(end,stop+48);
                float w=g*std::min(1.f,.28f+.88f*std::pow(pp(pd,np,k),.63f));
                wetPart(dry+k,early+k,out+k,w,stop-k);
                k=stop;
            }else for(;k<stop;k++){
                float w=g*std::min(1.f,.28f+.88f*std::pow(pp(pd,np,k),.63f));
                float a=dry[k].l,b=dry[k].r;
                out[k]={1.075f*a-.075f*b+w*early[k].l,1.075f*b-.075f*a+w*early[k].r};
            }
        }
    }
    timings[1]=timer(start);start=Clock::now();
    #pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(int chunk=0;chunk<blocks;chunk++){
        const int worker=omp_get_thread_num(),first=chunk*packet,end=std::min(bins,first+packet);
        void* fwd=plans[2*worker];void* inv=plans[2*worker+1];
        float* x=scratch+size_t(worker)*stride;float* y=x+width;
        float* A=y+width;float* B=A+width;float* data=B+width;
        float* L[32]={},*R[32]={};
        for(int a=0;a<p;a++){L[a]=data+a*width;R[a]=L[a]+p*width;}
        for(int j=first-p+1;j<end;++j){
            float* l=L[p-1];float* r=R[p-1];
            for(int k=p-1;k>0;k--){L[k]=L[k-1];R[k]=R[k-1];}L[0]=l;R[0]=r;
            if(j<0){std::fill_n(l,width,0.f);std::fill_n(r,width,0.f);continue;}
            int base=j*hop,take=std::min(hop,frames-base),from=base-hop,Q=std::max(-from,0);
            if(Q){std::fill_n(x,Q,0.f);std::fill_n(y,Q,0.f);}
            if(take<hop){std::fill(x+hop+take,x+n,0.f);std::fill(y+hop+take,y+n,0.f);}
            deinterleave(out+(from+Q),x+Q,y+Q,hop+take-Q);
            calls->forward(fwd,x,l);calls->forward(fwd,y,r);
            if(j<first)continue;
            for(int h=0;h<3;h++){
                field(A,B,L,R,spectra+taps[h]*width,n+2,width,parts[1+h],h==0);
                calls->backward(inv,A,x);calls->backward(inv,B,y);
                Pair* dst=(h==0?direct:(h==1?early:late))+base;
                energy[(h+2)*bins+j]=storepower(dst,x+hop,y+hop,take);
            }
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
    #pragma omp parallel for schedule(dynamic,32768) num_threads(workers)
    for(int i=0;i<frames;++i){
        float ramp=std::max(0.f,1.f-(frames-i)*(1.f/std::min(720000,frames)));
        float v=b*(1.f+.22f*ramp);
        out[i]={direct[i].l+(a*early[i].l+v*late[i].l),direct[i].r+(a*early[i].r+v*late[i].r)};
    }
    timings[3]=timer(start);
    return 0;
}
