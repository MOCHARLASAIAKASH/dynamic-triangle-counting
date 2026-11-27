#include "csr.hpp"

// One GPU thread processes one undirected edge.
__global__ void staticNaiveKernel(const int* rows,const int* cols,
                                  const int* eu,const int* ev,int m,Count* total){
    size_t id=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=(size_t)m) return;
    int u=eu[id],v=ev[id],a=u,b=v;
    if(rows[a+1]-rows[a]>rows[b+1]-rows[b]){a=v;b=u;}
    Count count=0;
    for(int i=rows[a];i<rows[a+1];++i){
        int w=cols[i];
        if(w>v && deviceHas(rows,cols,b,w)) ++count;
    }
    atomicAdd(total,count);
}

GPUResult gpuStaticNaive(const CSR& c,const std::vector<Edge>& edges){
    if(edges.empty()) return {0,0};
    DeviceGraph g(c); DeviceEdges e(edges); DeviceBuffer<Count> total(1);
    cudaCheck(cudaMemset(total.ptr,0,sizeof(Count)));
    Event start,stop;
    constexpr int threads=256;
    int blocks=(e.size-1)/threads+1;
    cudaCheck(cudaEventRecord(start.handle));
    staticNaiveKernel<<<blocks,threads>>>(g.rows.ptr,g.cols.ptr,e.u.ptr,e.v.ptr,e.size,total.ptr);
    double ms=finishTiming(start,stop);
    Count count=0;
    cudaCheck(cudaMemcpy(&count,total.ptr,sizeof(count),cudaMemcpyDeviceToHost));
    return {count,ms};
}
int main(){
    try {
        Graph g=readGraph();
        cudaCheck(cudaFree(nullptr)); // Initialize CUDA outside timing.
        auto start=Clock::now();
        auto result=gpuStaticNaive(buildCSR(g),edgesOf(g));
        double ms=elapsed(start);
        std::cout<<"GPU_naive kernel_ms="<<result.kernel_ms<<" end_to_end_ms="<<ms<<'\n';
        printCheck(result.count,countStaticAdj(g));
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
