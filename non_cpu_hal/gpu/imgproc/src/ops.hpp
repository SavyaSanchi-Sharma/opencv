// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
#define OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP

// Non-CPU HAL, GPU, imgproc: what its operations share, then the operations, one mixin per family, combined into the
// module's operations.

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! bounds on image sides and row element counts keep kernel positions and offsets within int
const int MAX_IMAGE_SIDE = 1 << 30;

//! a 2-D image with up to 4 channels, bounded row and column counts, and no live Mat view
bool usableImage(const UMat& m)
{
    const int channels = m.channels();
    return m.dims == 2 && channels <= 4 && m.rows <= MAX_IMAGE_SIDE &&
           m.cols <= MAX_IMAGE_SIDE / channels && m.u->refcount == 0;
}

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#include "smooth.ops.hpp"
#include "warp.ops.hpp"
#include "box.ops.hpp"
#include "bilateral.ops.hpp"
#include "resize.ops.hpp"

namespace cv { namespace accel { namespace CV_GPU_NS {

namespace {

//! the imgproc operations: one mixin per family
class GpuImgprocOps CV_FINAL :
    public GpuResizeOps<GpuBilateralOps<GpuBoxOps<GpuWarpOps<GpuSmoothOps<ImgprocOps> > > > > {};

} // namespace

}}} // namespace cv::accel::CV_GPU_NS

#endif // OPENCV_NON_CPU_HAL_GPU_IMGPROC_OPS_HPP
