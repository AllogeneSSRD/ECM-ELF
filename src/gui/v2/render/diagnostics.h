#pragma once
#include "vulkan_context.h"
#include <cstdio>

namespace ecmgui_v2 {
// Opt-in call-boundary evidence. No polling thread and no altered Vulkan semantics.
class CallTrace {
    struct Span {
        const char* name; ULONGLONG start=GetTickCount64();
        explicit Span(const char* value):name(value){std::fprintf(owner_->log_,"render_call: begin ticks=%llu op=%s\n",start,name);std::fflush(owner_->log_);}
        ~Span(){std::fprintf(owner_->log_,"render_call: end ticks=%llu op=%s ms=%llu\n",GetTickCount64(),name,GetTickCount64()-start);std::fflush(owner_->log_);}
    };
    FILE* log_;bool enabled_;
    inline static CallTrace* owner_=nullptr;
#define ECM_TRACE_CALL(name,params,args) \
    PFN_##name saved_##name=nullptr; \
    static VKAPI_ATTR VkResult VKAPI_CALL hook_##name params {Span span(#name);return owner_->saved_##name args;}
    ECM_TRACE_CALL(vkAcquireNextImageKHR,(VkDevice d,VkSwapchainKHR s,uint64_t t,VkSemaphore a,VkFence f,uint32_t* i),(d,s,t,a,f,i))
    ECM_TRACE_CALL(vkWaitForFences,(VkDevice d,uint32_t n,const VkFence* f,VkBool32 all,uint64_t t),(d,n,f,all,t))
    ECM_TRACE_CALL(vkQueueSubmit,(VkQueue q,uint32_t n,const VkSubmitInfo* i,VkFence f),(q,n,i,f))
    ECM_TRACE_CALL(vkQueuePresentKHR,(VkQueue q,const VkPresentInfoKHR* i),(q,i))
    ECM_TRACE_CALL(vkQueueWaitIdle,(VkQueue q),(q))
    ECM_TRACE_CALL(vkDeviceWaitIdle,(VkDevice d),(d))
    ECM_TRACE_CALL(vkCreateSwapchainKHR,(VkDevice d,const VkSwapchainCreateInfoKHR* i,const VkAllocationCallbacks* a,VkSwapchainKHR* s),(d,i,a,s))
#undef ECM_TRACE_CALL
public:
    CallTrace(FILE* log,bool enabled):log_(log),enabled_(enabled){
        if(!enabled_)return;owner_=this;
#define ECM_TRACE_HOOK(name) saved_##name=name;name=hook_##name;
        ECM_TRACE_HOOK(vkAcquireNextImageKHR) ECM_TRACE_HOOK(vkWaitForFences) ECM_TRACE_HOOK(vkQueueSubmit)
        ECM_TRACE_HOOK(vkQueuePresentKHR) ECM_TRACE_HOOK(vkQueueWaitIdle) ECM_TRACE_HOOK(vkDeviceWaitIdle) ECM_TRACE_HOOK(vkCreateSwapchainKHR)
#undef ECM_TRACE_HOOK
    }
    ~CallTrace(){
        if(!enabled_)return;
#define ECM_TRACE_RESTORE(name) name=saved_##name;
        ECM_TRACE_RESTORE(vkAcquireNextImageKHR) ECM_TRACE_RESTORE(vkWaitForFences) ECM_TRACE_RESTORE(vkQueueSubmit)
        ECM_TRACE_RESTORE(vkQueuePresentKHR) ECM_TRACE_RESTORE(vkQueueWaitIdle) ECM_TRACE_RESTORE(vkDeviceWaitIdle) ECM_TRACE_RESTORE(vkCreateSwapchainKHR)
#undef ECM_TRACE_RESTORE
        owner_=nullptr;
    }
    CallTrace(const CallTrace&)=delete;CallTrace& operator=(const CallTrace&)=delete;
};
}

#include <unordered_map>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace ecmgui_v2 {
// Optional acceptance probe for this process's explicit VkDeviceMemory allocations.
// This is not total GPU/driver memory. The single-window renderer owns one UI thread.
class MemoryAudit {
public:
    explicit MemoryAudit(bool enabled) : enabled_(enabled) {
        if (!enabled_) return;
        if (owner_) throw std::runtime_error("Only one Vulkan allocation audit may be active");
        allocate_ = vkAllocateMemory; free_ = vkFreeMemory; owner_ = this;
        vkAllocateMemory = allocate; vkFreeMemory = release;
    }
    ~MemoryAudit() {
        if (!enabled_) return;
        vkAllocateMemory = allocate_; vkFreeMemory = free_; owner_ = nullptr;
    }
    MemoryAudit(const MemoryAudit&) = delete;
    MemoryAudit& operator=(const MemoryAudit&) = delete;
    VkDeviceSize bytes() const { return bytes_; }
    size_t allocations() const { return memory_.size(); }
    void describe(FILE* log) const {
        std::vector<VkDeviceSize> blocks;
        for (const auto& block : memory_) blocks.push_back(block.second);
        std::sort(blocks.begin(), blocks.end());
        std::fprintf(log, "gpu_blocks:");
        for (const auto size : blocks) std::fprintf(log, " %llu", static_cast<unsigned long long>(size));
        std::fprintf(log, "\n");
    }
private:
    bool enabled_;
    VkDeviceSize bytes_ = 0;
    std::unordered_map<VkDeviceMemory, VkDeviceSize> memory_;
    PFN_vkAllocateMemory allocate_ = nullptr;
    PFN_vkFreeMemory free_ = nullptr;
    inline static MemoryAudit* owner_ = nullptr;
    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device, const VkMemoryAllocateInfo* info,
        const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory) {
        auto& self = *owner_;
        const auto result = self.allocate_(device, info, callbacks, memory);
        if (result == VK_SUCCESS) {
            try { self.memory_.emplace(*memory, info->allocationSize); }
            catch (...) { self.free_(device, *memory, callbacks); *memory = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
            self.bytes_ += info->allocationSize;
        }
        return result;
    }
    static VKAPI_ATTR void VKAPI_CALL release(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* callbacks) {
        auto& self = *owner_;
        const auto found = self.memory_.find(memory);
        if (found != self.memory_.end()) { self.bytes_ -= found->second; self.memory_.erase(found); }
        self.free_(device, memory, callbacks);
    }
};
}
