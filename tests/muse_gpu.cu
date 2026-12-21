// Deterministic SM120 tests for the optimized Q8 prefill and hybrid KV paths.
#include "kern/gpu_dense_ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace axd::kern::gpu;
#define CK(f) do { cudaError_t e=(f); if(e!=cudaSuccess) {std::fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(e));std::exit(2);} } while(0)
constexpr int cap=10000, ring=4096, width=256, batch=512;
template<class T> T* device(size_t n) {T* p; CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void upload(T* p,const std::vector<T>& v) {CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
int main(){
  std::mt19937 rng(718); std::vector<int8_t> x(cap*width),y(x.size());
  std::vector<__half> a(cap*2),b(a.size()); std::vector<float> q(batch*4096);
  for(auto& t:x)t=int(rng()%255)-127;
  for(auto& t:y)t=int(rng()%255)-127;
  for(auto& t:a)t=__float2half(float(1+rng()%80)*.00031f);
  for(auto& t:b)t=__float2half(float(1+rng()%80)*.00021f);
  for(auto& t:q)t=(int(rng()%201)-100)*.018f;
  auto k=device<int8_t>(x.size()),v=device<int8_t>(x.size()),hk=device<int8_t>(x.size()),hv=device<int8_t>(x.size());
  auto ks=device<__half>(a.size()),vs=device<__half>(a.size()),hks=device<__half>(a.size()),hvs=device<__half>(a.size());
  auto query=device<float>(q.size()),out=device<float>(q.size());upload(query,q);
  auto pos=device<int32_t>(batch),slots=device<int32_t>(batch),prefix=device<int32_t>(1);auto mask=device<uint32_t>(batch);
  ColdView cold{device<ColdPair>(cap*2),2048,ring};int cases=0;
  for(int n:{0,2047,2303,2304,4096,6221,9011})for(int rows:{1,8,16,31,32,63,256,512}) {
    const int cut=cold.cutoff(n);
    // Populate original rows in chunks smaller than the ring, exactly as if evicted by the engine.
    for(int start=0;start<cut;start+=256){
      int p=start%ring;
      CK(cudaMemcpy(hk+p*width,x.data()+start*width,256*width,cudaMemcpyHostToDevice));
      CK(cudaMemcpy(hv+p*width,y.data()+start*width,256*width,cudaMemcpyHostToDevice));
      CK(cudaMemcpy(hks+p*2,a.data()+start*2,256*4,cudaMemcpyHostToDevice));
      CK(cudaMemcpy(hvs+p*2,b.data()+start*2,256*4,cudaMemcpyHostToDevice));
      pack_cold_rows<<<64,256>>>(cold,start,start+256,hk,hv,hks,hvs);
    }
    auto xd=x, yd=y;
    for(auto* seq : {&xd,&yd})for(int j=0;j<cut*width;j+=32){
      int peak=0;for(int u=0;u<32;++u)peak=std::max(peak,std::abs(int((*seq)[j+u])));
      int step=std::max(1,(peak+3)/7);
      for(int u=0;u<32;++u){auto& val=(*seq)[j+u];val=int8_t(std::clamp(int(std::nearbyint(float(val)/step)),-7,7)*step);}
    }
    upload(k,xd);upload(v,yd);upload(ks,a);upload(vs,b);
    for(bool tree:{false,true}){
      if(tree && rows>32) continue;
      std::vector<int32_t> ps(rows),ds(rows),cs(rows);std::vector<uint32_t> ms(rows);
      for(int i=0;i<rows;++i){ps[i]=n+(tree?i/2:i);ds[i]=n+i;cs[i]=ring+i;ms[i]=tree?1u|(1u<<i):0;}
      upload(pos,ps);upload(mask,ms);CK(cudaMemcpy(prefix,&n,4,cudaMemcpyHostToDevice));
      std::vector<int8_t> xx((ring+32)*width),yy(xx.size());std::vector<__half> aa((ring+32)*2),bb(aa.size());
      for(int i=cut;i<n+rows;++i){int dst=(tree&&i>=n)?ring+i-n:i%ring;
        std::copy_n(x.data()+i*width,width,xx.data()+dst*width);std::copy_n(y.data()+i*width,width,yy.data()+dst*width);
        std::copy_n(a.data()+2*i,2,aa.data()+2*dst);std::copy_n(b.data()+2*i,2,bb.data()+2*dst);
      }
      upload(hk,xx);upload(hv,yy);upload(hks,aa);upload(hvs,bb);
      auto launch=[&](bool hybrid,bool sliding,bool fast){
        if(tree)upload(slots,hybrid?cs:ds);
        launch_flash_attention<true>(nullptr,query,hybrid?hk:k,hybrid?hv:v,rows,tree?0:n,32,2,128,.08838834765f,0.f,
          sliding,2048,(hybrid||sliding)?ring:cap,pos,tree?slots:nullptr,tree?mask:nullptr,out,hybrid?hks:ks,hybrid?hvs:vs,
          tree?prefix:nullptr,hybrid?cold:ColdView{},fast);
        std::vector<float> result(rows*4096);CK(cudaMemcpy(result.data(),out,result.size()*sizeof(float),cudaMemcpyDeviceToHost));return result;
      };
      auto check=[&](const std::vector<float>& base,const std::vector<float>& actual,const char* path){
        if(base!=actual){std::fprintf(stderr,"FAIL %s n=%d rows=%d tree=%d\n",path,n,rows,int(tree));std::exit(1);}++cases;};
      const auto base=launch(false,false,false);check(base,launch(true,false,false),"hybrid");
      if(!tree && rows>=16){check(base,launch(false,false,true),"prefill-global");check(launch(false,true,false),launch(false,true,true),"prefill-swa");}
    }
  }
  std::printf("PASS: %d SM120 comparisons (cold INT4 vs CPU requantization, prefill and tree attention)\n",cases);
}
