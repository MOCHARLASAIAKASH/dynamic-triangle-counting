#include "csr.hpp"

// staticWarpKernel and gpuStaticWarp are in csr.hpp so gpu_dynamic.cu
// can reuse them for its initial triangle count.
int main(){
    try {
        Graph g=readGraph();
        cudaCheck(cudaFree(nullptr));
        auto start=Clock::now();
        auto result=gpuStaticWarp(buildCSR(g),edgesOf(g));
        double ms=elapsed(start);
        std::cout<<"GPU_warp kernel_ms="<<result.kernel_ms<<" end_to_end_ms="<<ms<<'\n';
        printCheck(result.count,countStaticAdj(g));
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
