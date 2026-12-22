// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// not precomp.hpp: in a build with CUDA too it brings in CUDA's runtime headers, whose vector
// types clash with HIP's
#include "cvconfig.h"
#include "accel_impl.hpp"

#ifdef HAVE_HIP

#define CV_ACCEL_GPU_HIP
#include "gpu/backend.impl.hpp"

#include <set>

namespace cv { namespace accel { namespace hip_impl {

namespace {

class HipBackend CV_FINAL : public GpuBackend
{
public:
    HipBackend() : tuning_(std::make_shared<KernelTuning>())
    {
        tuning_->add(flipTunable());
        tuning_->addPolicy("heuristic", &createHeuristicPolicy);
        for (size_t i = 0; i < devs_.size(); i++)
        {
            GpuDevice& d = *devs_[i];
            d.shared = d.prop.integrated && d.prop.canMapHostMemory;
            tuning_->setDevice(describeDevice((int)i, d.prop));
        }
    }

    String name() const CV_OVERRIDE { return "hip"; }

    Ptr<Stream> createStream(int device) CV_OVERRIDE
    {
        Ptr<GpuStream> stream = makePtr<GpuStream>(device, eventFlags(device), devs_[device]->prop.sharedMemPerBlock,
                                                   devs_[device]->jit);
        stream->tuning_ = tuning_;
        return stream;
    }

    void setTuning(const String& spec) CV_OVERRIDE
    {
        tuning_->setManual(spec);
    }

    void setSelectionPolicy(const String& name, const String& config) CV_OVERRIDE
    {
        tuning_->setPolicy(name, config);
    }

private:
    const std::shared_ptr<KernelTuning> tuning_;
    void* importDmaBuf(int device, int fd, size_t size, bool& shared) CV_OVERRIDE
    {
        DeviceGuard g(device);
        hipExternalMemoryHandleDesc desc;
        memset(&desc, 0, sizeof(desc));
        desc.type = hipExternalMemoryHandleTypeOpaqueFd;
        desc.handle.fd = fd;
        desc.size = size;
        hipExternalMemory_t mem = 0;
        if (hipImportExternalMemory(&mem, &desc) != hipSuccess)
        {
            (void)hipGetLastError();
            return 0;
        }
        hipExternalMemoryBufferDesc buf;
        memset(&buf, 0, sizeof(buf));
        buf.size = size;
        void* p = 0;
        if (hipExternalMemoryGetMappedBuffer(&p, mem, &buf) != hipSuccess)
        {
            (void)hipGetLastError();
            (void)hipDestroyExternalMemory(mem);
            return 0;
        }
        std::lock_guard<std::mutex> lock(importsMutex_);
        imports_[p] = mem;
        shared = false;     // a device pointer, not a CPU address: the CPU goes through copies
        return p;
    }

    void deallocate(int device, void* handle) CV_OVERRIDE
    {
        hipExternalMemory_t mem = 0;
        bool moved = false;
        {
            std::lock_guard<std::mutex> lock(importsMutex_);
            std::map<void*, hipExternalMemory_t>::iterator it = imports_.find(handle);
            if (it != imports_.end())
            {
                mem = it->second;
                imports_.erase(it);
            }
            else
                moved = moved_.erase(handle) != 0;
        }
        if (moved)
        {
            const hipError_t r = hipFree(handle);
            if (r != hipSuccess)
            {
                (void)hipGetLastError();
                CV_LOG_WARNING(NULL, "accel(hip): freeing exported memory failed: " << hipGetErrorString(r));
            }
            return;
        }
        if (!mem)
        {
            GpuBackend::deallocate(device, handle);
            return;
        }
        // called while UMats are released: report failures, never throw; both calls work from any device
        hipError_t r = hipFree(handle);
        if (r == hipSuccess)
            r = hipDestroyExternalMemory(mem);
        if (r != hipSuccess)
        {
            (void)hipGetLastError();
            CV_LOG_WARNING(NULL, "accel(hip): releasing a dma-buf import failed: " << hipGetErrorString(r));
        }
    }

    int exportDmaBuf(int device, void*& handle, size_t size) CV_OVERRIDE
    {
        DeviceGuard g(device);
        int fd = exportRange(handle, size);
        if (fd >= 0)
            return fd;
        {
            std::lock_guard<std::mutex> lock(importsMutex_);
            if (imports_.count(handle))
                return -1;  // someone else's memory never moves
        }
        // pool memory is a slice of a larger block, which neither HIP nor ROCr exports: copy it to a block of its own
        void* p = 0;
        if (hipMalloc(&p, size) != hipSuccess)
        {
            (void)hipGetLastError();
            return -1;
        }
        if (hipMemcpy(p, handle, size, hipMemcpyDeviceToDevice) == hipSuccess &&
            hipStreamSynchronize(0) == hipSuccess)  // done before OpenCV frees the old memory
            fd = exportRange(p, size);
        if (fd < 0)
        {
            (void)hipGetLastError();
            (void)hipFree(p);
            return -1;
        }
        std::lock_guard<std::mutex> lock(importsMutex_);
        moved_.insert(p);
        handle = p;
        return fd;
    }

private:
    //! a dma-buf fd of [p, p + size), -1 when HIP cannot export it
    static int exportRange(void* p, size_t size)
    {
        int fd = -1;
        if (hipMemGetHandleForAddressRange(&fd, (hipDeviceptr_t)p, size, hipMemRangeHandleTypeDmaBufFd, 0) != hipSuccess)
        {
            (void)hipGetLastError();
            return -1;
        }
        return fd;
    }

    std::mutex importsMutex_;
    std::map<void*, hipExternalMemory_t> imports_;     // device pointers of dma-buf imports
    std::set<void*> moved_;                             // blocks of their own that exportDmaBuf() copied memory to
};

} // namespace

Ptr<Backend> createHipBackend()
{
    return makePtr<HipBackend>();
}

}}} // namespace cv::accel::hip_impl

#endif // HAVE_HIP
