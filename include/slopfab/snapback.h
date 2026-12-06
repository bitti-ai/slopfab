#pragma once
#include "slopfab/image.h"
#include "slopfab/pixel_buffer.h"

namespace slopfab {
struct GenerateRequest;

// Restore unchanged pixels using Ideogram's 15/8/60 change-threshold/blur/
// feather defaults and Lab shade matching. No-op if dimensions differ.
// Input/output are planar floats [0,1]; snapback operates on rounded RGB8.
void snapback_image(PixelBuffer&, int width, int height, const RGBImage& reference);

// Shared still-image finishing: optional snapback, then explicit edit-mask
// compositing. Crops lattice padding for explicit edits, updates dimensions.
// The first reference may be supplied by a caller that already loaded it.
void finish_image_edit(const GenerateRequest&, PixelBuffer&, int& width, int& height,
                       bool default_snapback = false, const RGBImage* first_reference = nullptr);
}
