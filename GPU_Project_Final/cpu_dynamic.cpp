#include "csr.hpp"

int main(){
    try {
        Graph g=readGraph();
        Count total=countStaticAdj(g);
        std::cout<<"Initial triangles="<<total<<'\n';
        int batches=readBatchCount();
        for(int b=1;b<=batches;++b){
            auto batch=readBatch(g);
            auto start=Clock::now();
            Count created=0,destroyed=0;
            for(const auto& x:batch){
                int u=x.u,v=x.v;
                if(x.op=='+' && !hasEdge(g,u,v)){
                    Count delta=commonNeighbours(g,u,v);
                    total+=delta; created+=delta;
                    addEdge(g,u,v);
                } else if(x.op=='-' && hasEdge(g,u,v)){
                    Count delta=commonNeighbours(g,u,v);
                    total-=delta; destroyed+=delta;
                    removeEdge(g,u,v);
                }
            }
            double ms=elapsed(start);
            std::cout<<"Batch "<<b<<" requests="<<batch.size()<<" created="<<created
                     <<" destroyed="<<destroyed<<" CPU_update_ms="<<ms<<'\n';
            printCheck(total,countStaticAdj(g));
        }
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
