// Compare the real tuned dispatch against the original BXD v0.1.1 Q8 kernel.
#include "kern/gpu_dense_ops.cuh"
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess) {fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(e)); std::exit(2);} } while(0)
using namespace axd::kern::gpu;
constexpr int H=32, KV=2, D=128, CAP=260000+64, ROWS=32, RING=3072;

template<class T> T* device(const std::vector<T>& data) {
  T *ptr=nullptr; CK(cudaMalloc(&ptr, data.size()*sizeof(T))); CK(cudaMemcpy(ptr, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice)); return ptr;
}
struct Fixture {
  int rows, len; bool slide, tree, graph, has_slots;
  float *q, *out; int8_t *k,*v; __half *ks,*vs;
  int32_t *positions,*slots,*prefix; uint32_t *mask;
  Fixture() {
    std::mt19937 rng(31337);
    std::vector<int8_t> buf(CAP*KV*D);
    for(auto& x:buf) x=int(rng()%255)-127; k=device(buf);
    for(auto& x:buf) x=int(rng()%255)-127; v=device(buf);
    std::vector<__half> scale(CAP*KV);
    for(auto& x:scale)x=__float2half((1+int(rng()%99))*0.00024f);ks=device(scale);
    for(auto& x:scale)x=__float2half((1+int(rng()%99))*0.00033f);vs=device(scale);
    std::vector<float> query(ROWS*H*D);
    for(auto& x:query)x=(int(rng()%201)-100)*0.02f;
    std::fill_n(query.begin(),D,0.f);q=device(query);out=device(query);
    positions=device(std::vector<int32_t>(ROWS));slots=device(std::vector<int32_t>(ROWS));prefix=device(std::vector<int32_t>(1));mask=device(std::vector<uint32_t>(ROWS));
  }
  void setup(int m,int n,bool s,bool tr,bool gp,bool slotted){
    rows=m;len=n;slide=s;tree=tr;graph=gp;has_slots=slotted;
    int32_t ps[ROWS],sl[ROWS];uint32_t masks[ROWS];
    for(int j=0;j<m;j++) {ps[j]=n+(tr?(j+1)/2:j);sl[j]=s?RING+j:n+m-j-1;masks[j]=1u|(1u<<j)|(j>1?1u<<(j-2):0u);}
    CK(cudaMemcpy(positions,ps,m*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(slots,sl,m*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(mask,masks,m*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(prefix,&n,4,cudaMemcpyHostToDevice));
  }
  void launch(bool tuned){
    if(tuned) launch_flash_attention<true>(nullptr,q,k,v,rows,graph?0:len,H,KV,D,0.08838834765f,0.f,slide,2048,slide?RING:CAP,positions,has_slots?slots:nullptr,tree?mask:nullptr,out,ks,vs,graph?prefix:nullptr);
    else k_flash_tree_attention_d128<true><<<dim3(H,rows),256>>>(q,k,v,rows,graph?0:len,H,KV,0.08838834765f,0.f,slide,2048,slide?RING:CAP,positions,has_slots?slots:nullptr,tree?mask:nullptr,out,ks,vs,graph?prefix:nullptr);
  }
  float measure(bool tuned,int reps){
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));std::array<float,5> times{};
    for(auto& us:times){CK(cudaEventRecord(a));for(int r=0;r<reps;r++)launch(tuned);CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));CK(cudaEventElapsedTime(&us,a,b));us*=1000.f/reps;}
    std::sort(times.begin(),times.end());CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));return times[2];
  }
  void test(int reps) {
    std::vector<float> ref(rows*H*D),result(ref.size());launch(false);CK(cudaGetLastError());CK(cudaMemcpy(ref.data(),out,ref.size()*4,cudaMemcpyDeviceToHost));
    for(float f:ref)if(!std::isfinite(f))std::exit(4);
    CK(cudaMemset(out,0xff,ref.size()*4));launch(true);CK(cudaGetLastError());
    CK(cudaMemcpy(result.data(),out,ref.size()*4,cudaMemcpyDeviceToHost));
    if(memcmp(ref.data(),result.data(),ref.size()*4)) {int bad=0;float err=0;for(size_t i=0;i<ref.size();i++){if(ref[i]!=result[i])bad++;err=std::max(err,std::abs(ref[i]-result[i]));} printf(" mismatch len=%d M=%d swa=%d tree=%d graph=%d slots=%d %d maxerr %g\n",len,rows,slide,tree,graph,has_slots,bad,err);std::exit(3);}
    if(!reps)return;
    float a=measure(false,reps), b=measure(true,reps);
    printf("ctx=%d M=%d swa=%d stock=%.1fus candidate=%.1fus speedup=%.3fx\n",len,rows,slide,a,b,a/b);fflush(stdout);
  }
};
int main(){
 if(!use_muse_q8_grouped())return 5;
 Fixture f;int cases=0;
 for(int len:{0,1,7,8,15,16,31,32,63,64,65,123,255,256,2047,2048,3071,3072,3073,4095,4096,4097,7911,131055,199968,258588,259967})for(int rows:{1,2,3,4,5,7,8,12,13,15,16,21,32})for(int j=0;j<6;j++){
   // Unmasked prompt chunks >=16 use the independent prefill path, not decode.
   if(j==0 && rows>=16)continue;
   f.setup(rows,len,j==3||j==4||j==5,j>=1 && j<=4,j>=2 && j!=4,j==1||j==2||j==3||j==5);f.test(0);cases++;
 }
 printf("%d shapes passed, bitwise.\n",cases);fflush(stdout);
 for(int n:{512,2048,8192,32768,101777,118588,198588,258588})for(int m:{1,4,5,8,12,13,16}) {f.setup(m,n,n==2048,true,true,true);f.test(n>=32768?3:25);}
 puts("PASS");
}
