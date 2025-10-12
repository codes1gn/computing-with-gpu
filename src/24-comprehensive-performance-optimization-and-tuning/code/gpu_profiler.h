// File: gpu_profiler.h
// Description: Custom GPU Profiling Library
// Chapter: 24 - Comprehensive Performance Optimization and Tuning
//
// This header provides a lightweight, easy-to-use profiling library for GPU code.
// Features:
// - Hierarchical timing regions
// - Automatic statistical analysis
// - RAII-based scope timing
// - Low overhead

#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <map>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>

class GPUProfiler {
private:
    struct TimingRecord {
        std::string name;
        float time_ms;
        int depth;  // Nesting depth
    };
    
    struct TimingStats {
        std::vector<float> times;
        float min_time;
        float max_time;
        float mean_time;
        float stddev;
        int count;
        int depth;
    };
    
    std::vector<TimingRecord> records_;
    std::map<std::string, TimingStats> stats_;
    std::vector<std::string> region_stack_;  // Track nesting
    bool enabled_;
    
public:
    GPUProfiler() : enabled_(true) {}
    
    void enable() { enabled_ = true; }
    void disable() { enabled_ = false; }
    bool is_enabled() const { return enabled_; }
    
    // RAII-based scoped timer
    class ScopedTimer {
    private:
        GPUProfiler* profiler_;
        std::string name_;
        cudaEvent_t start_, stop_;
        bool valid_;
        
    public:
        ScopedTimer(GPUProfiler* profiler, const std::string& name)
            : profiler_(profiler), name_(name), valid_(false) {
            if (!profiler_->enabled_) return;
            
            cudaEventCreate(&start_);
            cudaEventCreate(&stop_);
            cudaEventRecord(start_);
            profiler_->region_stack_.push_back(name);
            valid_ = true;
        }
        
        ~ScopedTimer() {
            if (!valid_) return;
            
            cudaEventRecord(stop_);
            cudaEventSynchronize(stop_);
            
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start_, stop_);
            
            int depth = profiler_->region_stack_.size() - 1;
            profiler_->records_.push_back({name_, milliseconds, depth});
            profiler_->region_stack_.pop_back();
            
            cudaEventDestroy(start_);
            cudaEventDestroy(stop_);
        }
        
        // Prevent copying
        ScopedTimer(const ScopedTimer&) = delete;
        ScopedTimer& operator=(const ScopedTimer&) = delete;
    };
    
    // Compute statistics from recorded timings
    void compute_statistics() {
        stats_.clear();
        
        for (const auto& record : records_) {
            auto& stat = stats_[record.name];
            stat.times.push_back(record.time_ms);
            stat.depth = record.depth;
        }
        
        for (auto& pair : stats_) {
            auto& stat = pair.second;
            stat.count = stat.times.size();
            
            if (stat.count == 0) continue;
            
            // Calculate min, max, mean
            stat.min_time = *std::min_element(stat.times.begin(), stat.times.end());
            stat.max_time = *std::max_element(stat.times.begin(), stat.times.end());
            
            float sum = 0.0f;
            for (float t : stat.times) {
                sum += t;
            }
            stat.mean_time = sum / stat.count;
            
            // Calculate standard deviation
            float variance = 0.0f;
            for (float t : stat.times) {
                variance += (t - stat.mean_time) * (t - stat.mean_time);
            }
            variance /= stat.count;
            stat.stddev = std::sqrt(variance);
        }
    }
    
    // Generate profiling report
    void report(std::ostream& os = std::cout) {
        compute_statistics();
        
        os << "\n";
        os << "========================================\n";
        os << "GPU Profiling Report\n";
        os << "========================================\n";
        os << std::fixed << std::setprecision(3);
        
        // Sort by depth and name
        std::vector<std::pair<std::string, TimingStats>> sorted_stats(
            stats_.begin(), stats_.end());
        std::sort(sorted_stats.begin(), sorted_stats.end(),
            [](const auto& a, const auto& b) {
                if (a.second.depth != b.second.depth) {
                    return a.second.depth < b.second.depth;
                }
                return a.first < b.first;
            });
        
        for (const auto& pair : sorted_stats) {
            const std::string& name = pair.first;
            const TimingStats& stat = pair.second;
            
            // Add indentation based on depth
            std::string indent(stat.depth * 2, ' ');
            
            os << indent << name << ":\n";
            os << indent << "  Count:  " << stat.count << "\n";
            os << indent << "  Mean:   " << stat.mean_time << " ms\n";
            os << indent << "  Min:    " << stat.min_time << " ms\n";
            os << indent << "  Max:    " << stat.max_time << " ms\n";
            os << indent << "  Stddev: " << stat.stddev << " ms";
            
            // Add warning if variation is high
            if (stat.count > 1 && stat.stddev / stat.mean_time > 0.05) {
                os << " (HIGH VARIATION!)";
            }
            os << "\n";
            
            os << indent << "  Total:  " << (stat.mean_time * stat.count) << " ms\n";
            os << "\n";
        }
        
        os << "========================================\n";
    }
    
    // Get statistics for a specific region
    bool get_stats(const std::string& name, TimingStats& stats) {
        compute_statistics();
        auto it = stats_.find(name);
        if (it == stats_.end()) {
            return false;
        }
        stats = it->second;
        return true;
    }
    
    // Clear all recorded data
    void reset() {
        records_.clear();
        stats_.clear();
        region_stack_.clear();
    }
    
    // Get number of recorded timings
    size_t size() const {
        return records_.size();
    }
};

// Global profiler instance
static GPUProfiler g_profiler;

// Convenience macros
#define GPU_PROFILE_SCOPE(name) \
    GPUProfiler::ScopedTimer _gpu_timer_##__LINE__(&g_profiler, name)

#define GPU_PROFILE_REPORT() g_profiler.report()
#define GPU_PROFILE_RESET() g_profiler.reset()
#define GPU_PROFILE_ENABLE() g_profiler.enable()
#define GPU_PROFILE_DISABLE() g_profiler.disable()

// Example usage:
/*
void my_function() {
    GPU_PROFILE_SCOPE("My Function");
    
    {
        GPU_PROFILE_SCOPE("Preprocessing");
        // ... preprocessing code ...
    }
    
    {
        GPU_PROFILE_SCOPE("Kernel Execution");
        my_kernel<<<grid, block>>>();
    }
    
    {
        GPU_PROFILE_SCOPE("Postprocessing");
        // ... postprocessing code ...
    }
}

int main() {
    for (int i = 0; i < 10; i++) {
        my_function();
    }
    
    GPU_PROFILE_REPORT();
    return 0;
}
*/

