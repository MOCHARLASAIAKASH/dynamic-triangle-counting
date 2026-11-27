#include "csr.hpp"

int main() {
    try {
        Graph g=readGraph();
        auto start=Clock::now();
        Count adj_count=countStaticAdj(g);
        double adj_ms=elapsed(start);
        start=Clock::now();
        CSR csr=buildCSR(g);
        double csr_build_ms=elapsed(start);
        start=Clock::now();
        Count csr_count=countStaticCSR(csr);
        double csr_ms=elapsed(start);
        std::cout << "CPU adjacency_ms=" << adj_ms << " CSR_build_ms=" << csr_build_ms
                  << " CSR_count_ms=" << csr_ms << '\n';
        printCheck(csr_count,adj_count);
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
