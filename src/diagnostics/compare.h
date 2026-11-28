#pragma once
// ttyd-tool compare: image comparison with masks and tolerances (DESIGN.txt sections 6 and 8), and the reference catalogue.
//
//   compare --reference <png> --candidate <png> [options]     one pair
//   compare --catalogue [--runs <dir>]                          every entry of knowledge/references.json against the run's screenshots
//   compare --selftest                                          synthetic images only
//
// What it allows for (a reference is a frame from a YouTube video, a candidate is a frame the game rendered):
//  - compression and scaling: both images are compared after a Gaussian blur (--blur <sigma>, default 1.0 pixel; 0 turns it off) and, with --downscale <k>, after a k-fold box downscale;
//    images of different sizes are resampled to the reference's size (area average down, bilinear up);
//  - colour range: a reference whose levels sit in 16 to 235 (limited range) is expanded to 0 to 255 before the comparison. --range auto (the default) does so when the reference's
//    0.5th to 99.5th percentile levels all lie in 14 to 237 and the expanded reference is closer to the candidate than the unexpanded one by more than one level of mean error; --range full
//    and --range limited force the choice, --candidate-range does the same for the candidate (default full);
//  - a small global shift and scale: the candidate is read at (x + dx, y + dy) after a scale about the centre that changes its width by `scale_px` pixels, with dx, dy and scale_px
//    searched in -max_shift to +max_shift pixels (default 2; 0 turns the search off) on blurred, downscaled grey images; the pair with the smallest error wins and is reported.
//    A candidate shifted right by one pixel reports dx = +1 (the reference pixel is found one pixel to the right in the candidate);
//  - regions that animate on their own: rectangles in the catalogue (fractions of the frame, x0 y0 x1 y1) and/or a mask PNG (a pixel at least 128 in its red channel is ignored). A band at the
//    frame's border as wide as the search plus the blur is ignored too.
//
// What it reports (JSON, also in data/local/reports/compare.json; the exit code is 0 when the pair passes, 1 when it fails): the mean and the largest absolute error per channel (0 to 255), the
// share of compared pixels whose largest channel error is over the threshold (--threshold, default 32), a PSNR over all compared channels, the transform it chose, the range it used,
// the share masked, and pass or fail against the tolerances (--tolerance-mean 6, --tolerance-bad 0.02, --tolerance-psnr 26: starting points, to be calibrated by comparing the same scene from
// two independent videos). A heat map of the error (black no error, red, yellow, white; blue-grey masked or border) is written to data/local/reports/compare/<name>.png.
//
// The catalogue, knowledge/references.json (only an empty one is committed: the references are local, in screenshots/):
//   { "format": 1, "references": [ { ... } ] }
// An entry:
//   "id"         unique name, also the heat map's file name                                        (required)
//   "file"       the reference image, a PNG under screenshots/, relative to the project root       (required)
//   "url"        the video's URL;  "timestamp" where in it (h:mm:ss.s);  "resolution" the uploaded size "1920x1080"
//   "mode"       "docked" or "handheld" where known;  "scene" a short description
//   "save"       the save (a folder under tests/ or a name) that reaches the view;  "inputs" the input script (a file under tests/) or a text
//   "present"    the number of the present whose screenshot (data/local/runs/latest/frames/frame-NNNNNN.png, or --runs <dir>) is the candidate
//   "scenario"   a scenario of tests/ that produces the candidate (instead of "present"; not run by this command: such an entry is listed as having no screenshot)
//   "masks"      [[x0, y0, x1, y1], ...] fractions of the frame to ignore;  "mask_file" a mask PNG
//   "tolerance"  { "mean_error", "bad_pixel_share", "psnr_min", "threshold", "blur", "max_shift", "range" }: overrides of the defaults above for this entry
// An entry whose reference file or screenshot does not exist is listed as missing (not as a failure).

#include <array>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "common/file.h"
#include "common/json.h"
#include "install/install.h"

namespace ttyd {

struct CompareImage {
    u32 width = 0, height = 0;
    std::vector<float> rgb;  // 3 floats per pixel, 0 to 255, row by row from the top
};

struct CompareOptions {
    double blur = 1.0;           // Gaussian sigma in pixels of the comparison size
    u32 downscale = 1;           // box downscale factor applied to both images first
    std::string range = "auto";  // the reference's levels: auto, full or limited
    std::string candidate_range = "full";
    u32 max_shift = 2;           // search window of the shift, and of the scale in pixels of width
    double threshold = 32;       // a pixel is bad when its largest channel error is over this
    double tolerance_mean = 6, tolerance_bad = 0.02, tolerance_psnr = 26;
    std::vector<std::array<double, 4>> mask_rects;  // fractions of the frame: x0 y0 x1 y1
    CompareImage mask;           // a mask image (empty: none): a pixel with red at least 128 is ignored
};

struct CompareResult {
    u32 width = 0, height = 0;                    // the comparison size
    u32 reference_width = 0, reference_height = 0, candidate_width = 0, candidate_height = 0;
    std::string range;                             // what was done about the reference's levels
    double shift_x = 0, shift_y = 0, scale_px = 0;  // the transform the candidate was read with
    double masked_share = 0;                       // of the frame: masks and the border band
    double mean_error[3] = {}, max_error[3] = {};
    double bad_share = 0, psnr = 0, mean_of_means = 0;
    bool pass = false;
    std::vector<std::string> notes;
    std::vector<u8> heat_rgb;                      // width x height x 3, the error picture
};

// The heat map is made when `want_heat`. Pure computation on the images (no files).
CompareResult compare_images(const CompareImage& reference, const CompareImage& candidate, const CompareOptions& options, bool want_heat);
bool compare_load_png(const fs::path& path, CompareImage& out, std::string& error);

struct CompareCommand {
    fs::path reference, candidate, mask_file, heatmap, runs;
    CompareOptions options;
    bool catalogue = false, selftest = false;
};

int command_compare(const InstallPaths& paths, const CompareCommand& command, JsonWriter& result);

// Synthetic images only: calls check(name, ok) for each case.
void compare_selftest(const std::function<void(std::string_view, bool)>& check);

}  // namespace ttyd
