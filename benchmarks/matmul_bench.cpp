#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <vector>
#include <numeric>
#include <cmath>

#include "nn/tensor.hpp" 


struct metrics{
    double mean_ms;
    double median_ms;
    double stddev;
};

template <class F>
metrics benchmark(F f, int reps){
    using clock = std::chrono::steady_clock;
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(reps));
    double samples_squared_sum = 0;

    for (int i=0; i<reps; i++){
        const auto t0 = clock::now();
        f();
        const auto t1 = clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1-t0).count());
        samples_squared_sum += samples.back()*samples.back();
    }
    std::sort(samples.begin(), samples.end());
    
    
    double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<int>(samples.size());
    double variance = samples_squared_sum / static_cast<double>(samples.size()) - mean*mean;
    return metrics{
        .mean_ms=mean,
        .median_ms=samples[samples.size()/2], 
        .stddev=std::sqrt(variance)
    };
}

int main(){
    std::vector<int> sizes = {64, 128, 256, 512};
    constexpr int reps = 20;

    std::printf("%6s %12s %12s %12s %12s\n",
                "N", "mean_ms", "median_ms", "stddev", "GFLOPS");
    
    for (const std::size_t n : sizes){
        const nn::Tensor a(n, n, 1.0f);
        const nn::Tensor b(n, n, 1.0f);
        
        nn::Tensor out;
        auto work = [&a, &b, &out]() { out = a*b; };

        benchmark(work, 3);
        const metrics m = benchmark(work, reps);

        const double dn = static_cast<double>(n);
        const double gflops = 2.0 * dn * dn * dn / (m.mean_ms * 1e-3) / 1e9;
        
        std::printf("%6zu %12.3f %12.3f %12.3f %12.2f\n",
                    n, m.mean_ms, m.median_ms, m.stddev, gflops);
    }


    return 0;
}