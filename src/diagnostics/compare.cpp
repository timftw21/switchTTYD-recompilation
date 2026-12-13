// ttyd-tool compare (compare.h).

#include "diagnostics/compare.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>

#include "common/json_read.h"
#include "graphics/vk_png.h"

namespace ttyd {

namespace {

using Img = CompareImage;

Img make_image(u32 w, u32 h) {
    Img i;
    i.width = w;
    i.height = h;
    i.rgb.assign(size_t{w} * h * 3, 0.0f);
    return i;
}

float pixel_at(const Img& im, u32 x, u32 y, u32 c) { return im.rgb[(size_t{y} * im.width + x) * 3 + c]; }

float bilinear(const Img& im, float x, float y, u32 c) {
    x = std::clamp(x, 0.0f, static_cast<float>(im.width - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(im.height - 1));
    const u32 x0 = static_cast<u32>(x), y0 = static_cast<u32>(y), x1 = std::min(x0 + 1, im.width - 1), y1 = std::min(y0 + 1, im.height - 1);
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    const float top = pixel_at(im, x0, y0, c) * (1 - fx) + pixel_at(im, x1, y0, c) * fx;
    const float bottom = pixel_at(im, x0, y1, c) * (1 - fx) + pixel_at(im, x1, y1, c) * fx;
    return top * (1 - fy) + bottom * fy;
}

// ---- resampling ------------------------------------------------------------------------------------------------------------------------------

struct Tap {
    u32 index;
    float weight;
};

// The taps of one axis: bilinear when the output is at least as fine as the input, an area average when it is coarser.
std::vector<std::vector<Tap>> make_taps(u32 in_length, u32 out_length) {
    std::vector<std::vector<Tap>> taps(out_length);
    const double scale = static_cast<double>(in_length) / out_length;
    for (u32 t = 0; t < out_length; ++t) {
        if (scale <= 1.0) {
            const double position = (t + 0.5) * scale - 0.5;
            const double clamped = std::clamp(position, 0.0, static_cast<double>(in_length - 1));
            const u32 i0 = static_cast<u32>(clamped), i1 = std::min(i0 + 1, in_length - 1);
            const float f = static_cast<float>(clamped - i0);
            taps[t] = {{i0, 1 - f}, {i1, f}};
        } else {
            const double lo = t * scale, hi = (t + 1) * scale;
            for (u32 i = static_cast<u32>(lo); i < in_length && i < static_cast<u32>(std::ceil(hi)); ++i) {
                const double w = std::min<double>(i + 1, hi) - std::max<double>(i, lo);
                if (w > 0) taps[t].push_back({i, static_cast<float>(w / scale)});
            }
        }
    }
    return taps;
}

Img resize(const Img& src, u32 w, u32 h) {
    if (src.width == w && src.height == h) return src;
    const auto tx = make_taps(src.width, w), ty = make_taps(src.height, h);
    Img mid = make_image(w, src.height);
    for (u32 y = 0; y < src.height; ++y)
        for (u32 x = 0; x < w; ++x)
            for (u32 c = 0; c < 3; ++c) {
                float sum = 0;
                for (const Tap& t : tx[x]) sum += t.weight * pixel_at(src, t.index, y, c);
                mid.rgb[(size_t{y} * w + x) * 3 + c] = sum;
            }
    Img out = make_image(w, h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x)
            for (u32 c = 0; c < 3; ++c) {
                float sum = 0;
                for (const Tap& t : ty[y]) sum += t.weight * pixel_at(mid, x, t.index, c);
                out.rgb[(size_t{y} * w + x) * 3 + c] = sum;
            }
    return out;
}

Img box_down(const Img& src, u32 k) {
    if (k <= 1) return src;
    return resize(src, std::max(1u, src.width / k), std::max(1u, src.height / k));
}

Img gaussian_blur(const Img& src, double sigma) {
    if (sigma <= 0.01) return src;
    const int radius = std::max(1, static_cast<int>(std::ceil(3 * sigma)));
    std::vector<float> kernel(2 * radius + 1);
    float total = 0;
    for (int i = -radius; i <= radius; ++i) total += kernel[i + radius] = std::exp(static_cast<float>(-static_cast<double>(i) * i / (2 * sigma * sigma)));
    for (float& k : kernel) k /= total;
    Img mid = make_image(src.width, src.height), out = make_image(src.width, src.height);
    for (u32 y = 0; y < src.height; ++y)
        for (u32 x = 0; x < src.width; ++x)
            for (u32 c = 0; c < 3; ++c) {
                float sum = 0;
                for (int i = -radius; i <= radius; ++i) sum += kernel[i + radius] * pixel_at(src, static_cast<u32>(std::clamp<int>(static_cast<int>(x) + i, 0, static_cast<int>(src.width) - 1)), y, c);
                mid.rgb[(size_t{y} * src.width + x) * 3 + c] = sum;
            }
    for (u32 y = 0; y < src.height; ++y)
        for (u32 x = 0; x < src.width; ++x)
            for (u32 c = 0; c < 3; ++c) {
                float sum = 0;
                for (int i = -radius; i <= radius; ++i) sum += kernel[i + radius] * pixel_at(mid, x, static_cast<u32>(std::clamp<int>(static_cast<int>(y) + i, 0, static_cast<int>(src.height) - 1)), c);
                out.rgb[(size_t{y} * src.width + x) * 3 + c] = sum;
            }
    return out;
}

Img to_gray(const Img& src) {
    Img g = make_image(src.width, src.height);
    for (size_t i = 0; i < size_t{src.width} * src.height; ++i) {
        const float v = 0.299f * src.rgb[i * 3] + 0.587f * src.rgb[i * 3 + 1] + 0.114f * src.rgb[i * 3 + 2];
        g.rgb[i * 3] = g.rgb[i * 3 + 1] = g.rgb[i * 3 + 2] = v;
    }
    return g;
}

// ---- colour range ------------------------------------------------------------------------------------------------------------------------------

// Limited range to full: 16 to 235 becomes 0 to 255.
Img expand_range(const Img& src) {
    Img out = src;
    for (float& v : out.rgb) v = std::clamp((v - 16.0f) * (255.0f / 219.0f), 0.0f, 255.0f);
    return out;
}

// The level below which `fraction` of a channel's pixels lie.
double percentile(const Img& im, u32 channel, double fraction) {
    std::array<u64, 256> histogram{};
    for (size_t i = 0; i < size_t{im.width} * im.height; ++i) ++histogram[static_cast<size_t>(std::clamp(std::lround(im.rgb[i * 3 + channel]), 0l, 255l))];
    const double want = fraction * static_cast<double>(size_t{im.width} * im.height);
    double seen = 0;
    for (u32 level = 0; level < 256; ++level) {
        seen += static_cast<double>(histogram[level]);
        if (seen >= want) return level;
    }
    return 255;
}

// ---- the comparison ----------------------------------------------------------------------------------------------------------------------------

struct Transform {
    double dx = 0, dy = 0, scale_px = 0;
};

// The position in the candidate that the reference pixel (x, y) is read from.
void source_position(const Transform& t, u32 width, u32 height, double x, double y, double& sx, double& sy) {
    const double s = (width + t.scale_px) / width;
    sx = (x + 0.5 - width / 2.0) * s + width / 2.0 - 0.5 + t.dx;
    sy = (y + 0.5 - height / 2.0) * s + height / 2.0 - 0.5 + t.dy;
}

// The mean absolute difference of two grey pictures (at 1/f of the comparison size) with the candidate read through `t`, over the pixels that are not ignored.
double coarse_score(const Img& reference, const Img& candidate, const std::vector<u8>& ignore, u32 f, u32 full_width, u32 full_height, const Transform& t) {
    double sum = 0;
    u64 count = 0;
    for (u32 y = 0; y < reference.height; ++y)
        for (u32 x = 0; x < reference.width; ++x) {
            if (ignore[size_t{y} * reference.width + x]) continue;
            double sx, sy;
            source_position(t, full_width, full_height, (x + 0.5) * f - 0.5, (y + 0.5) * f - 0.5, sx, sy);
            const float v = bilinear(candidate, static_cast<float>((sx + 0.5) / f - 0.5), static_cast<float>((sy + 0.5) / f - 0.5), 0);
            sum += std::fabs(static_cast<double>(pixel_at(reference, x, y, 0)) - v);
            ++count;
        }
    return count ? sum / static_cast<double>(count) : 1e9;
}

}  // namespace

CompareResult compare_images(const CompareImage& reference_in, const CompareImage& candidate_in, const CompareOptions& options, bool want_heat) {
    CompareResult res;
    res.reference_width = reference_in.width;
    res.reference_height = reference_in.height;
    res.candidate_width = candidate_in.width;
    res.candidate_height = candidate_in.height;
    if (!reference_in.width || !reference_in.height || !candidate_in.width || !candidate_in.height) {
        res.notes.push_back("an image is empty");
        return res;
    }
    Img r = reference_in, c = candidate_in;
    if (options.downscale > 1) r = box_down(r, options.downscale);
    if (c.width != r.width || c.height != r.height) {
        const double ar_r = static_cast<double>(r.width) / r.height, ar_c = static_cast<double>(c.width) / c.height;
        if (std::fabs(ar_r / ar_c - 1.0) > 0.01) res.notes.push_back(std::format("the aspect ratios differ ({}x{} against {}x{}): the candidate is stretched", reference_in.width, reference_in.height, candidate_in.width, candidate_in.height));
        else res.notes.push_back(std::format("the candidate ({}x{}) was resampled to the reference's size", candidate_in.width, candidate_in.height));
        c = resize(c, r.width, r.height);
    }
    const u32 w = r.width, h = r.height;
    res.width = w;
    res.height = h;

    // what is ignored: masks, then the border band
    const double margin = options.max_shift + std::ceil(3 * options.blur) + 1;
    if (2 * margin >= std::min(w, h)) {
        res.masked_share = 1;
        res.notes.push_back("the border band covers the entire image");
        return res;
    }
    const u32 band = static_cast<u32>(margin);
    std::vector<u8> ignore(size_t{w} * h, 0);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            bool skip = x < band || y < band || x + band >= w || y + band >= h;
            const double fx = (x + 0.5) / w, fy = (y + 0.5) / h;
            for (const auto& rect : options.mask_rects) skip |= fx >= rect[0] && fx < rect[2] && fy >= rect[1] && fy < rect[3];
            if (options.mask.width && options.mask.height) {
                const u32 mx = std::min(options.mask.width - 1, static_cast<u32>(fx * options.mask.width)), my = std::min(options.mask.height - 1, static_cast<u32>(fy * options.mask.height));
                skip |= pixel_at(options.mask, mx, my, 0) >= 128.0f;
            }
            ignore[size_t{y} * w + x] = skip ? 1 : 0;
        }
    u64 ignored = 0;
    for (const u8 v : ignore) ignored += v;
    res.masked_share = static_cast<double>(ignored) / (static_cast<double>(w) * h);

    // the coarse grey pictures the range and the transform are searched on
    const u32 f = std::max(1u, std::min(w, h) / 160);
    const auto coarse = [&](const Img& im) { return gaussian_blur(to_gray(box_down(im, f)), 1.0); };
    std::vector<u8> coarse_ignore;
    {
        const u32 cw = std::max(1u, w / f), ch = std::max(1u, h / f);
        coarse_ignore.assign(size_t{cw} * ch, 0);
        for (u32 y = 0; y < ch; ++y)
            for (u32 x = 0; x < cw; ++x) coarse_ignore[size_t{y} * cw + x] = ignore[std::min<size_t>(size_t{std::min(h - 1, y * f + f / 2)} * w + std::min(w - 1, x * f + f / 2), ignore.size() - 1)];
    }

    // the colour range
    if (options.candidate_range == "limited") c = expand_range(c);
    const bool force_limited = options.range == "limited", force_full = options.range == "full";
    if (force_limited) {
        r = expand_range(r);
        res.range = "limited (set)";
    } else if (force_full) {
        res.range = "full (set)";
    } else {
        bool inside = true;
        for (u32 channel = 0; channel < 3; ++channel) inside &= percentile(r, channel, 0.005) >= 14 && percentile(r, channel, 0.995) <= 237;
        if (!inside) {
            res.range = "full (the reference's levels reach outside 14 to 237)";
        } else {
            const Img expanded = expand_range(r);
            const Img cg = coarse(c);
            const double plain = coarse_score(coarse(r), cg, coarse_ignore, f, w, h, {}), wide = coarse_score(coarse(expanded), cg, coarse_ignore, f, w, h, {});
            if (wide + 1.0 < plain) {
                r = expanded;
                res.range = std::format("limited (detected: the expanded reference is closer by {:.1f} levels)", plain - wide);
            } else {
                res.range = "full (the reference's levels fit 14 to 237 but expanding them does not bring it closer)";
            }
        }
    }

    // the global shift and scale
    Transform best;
    if (options.max_shift > 0) {
        const Img rg = coarse(r), cg = coarse(c);
        struct Candidate {
            Transform t;
            double norm;
        };
        std::vector<Candidate> candidates;
        const int n = static_cast<int>(options.max_shift);
        for (int dy = -n; dy <= n; ++dy)
            for (int dx = -n; dx <= n; ++dx)
                for (int ds = -n; ds <= n; ++ds) candidates.push_back({{static_cast<double>(dx), static_cast<double>(dy), static_cast<double>(ds)}, std::fabs(1.0 * dx) + std::fabs(1.0 * dy) + std::fabs(1.0 * ds)});
        std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.norm < b.norm; });
        double best_score = 1e18;
        for (const Candidate& cand : candidates) {
            const double score = coarse_score(rg, cg, coarse_ignore, f, w, h, cand.t);
            if (score < best_score - 1e-4) {
                best_score = score;
                best = cand.t;
            }
        }
    }
    res.shift_x = best.dx;
    res.shift_y = best.dy;
    res.scale_px = best.scale_px;

    // the candidate read through the transform, then both blurred
    Img aligned = make_image(w, h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            double sx, sy;
            source_position(best, w, h, x, y, sx, sy);
            for (u32 ch = 0; ch < 3; ++ch) aligned.rgb[(size_t{y} * w + x) * 3 + ch] = bilinear(c, static_cast<float>(sx), static_cast<float>(sy), ch);
        }
    const Img rb = gaussian_blur(r, options.blur), cb = gaussian_blur(aligned, options.blur);

    // the errors
    double sum[3] = {}, squares = 0;
    u64 compared = 0, bad = 0;
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            if (ignore[size_t{y} * w + x]) continue;
            double worst = 0;
            for (u32 ch = 0; ch < 3; ++ch) {
                const double e = std::fabs(static_cast<double>(pixel_at(rb, x, y, ch)) - pixel_at(cb, x, y, ch));
                sum[ch] += e;
                squares += e * e;
                res.max_error[ch] = std::max(res.max_error[ch], e);
                worst = std::max(worst, e);
            }
            if (worst > options.threshold) ++bad;
            ++compared;
        }
    if (!compared) {
        res.notes.push_back("every pixel is masked or in the border band: nothing was compared");
        return res;
    }
    for (u32 ch = 0; ch < 3; ++ch) res.mean_error[ch] = sum[ch] / static_cast<double>(compared);
    res.mean_of_means = std::max({res.mean_error[0], res.mean_error[1], res.mean_error[2]});
    res.bad_share = static_cast<double>(bad) / static_cast<double>(compared);
    const double mse = squares / (3.0 * static_cast<double>(compared));
    res.psnr = mse <= 0 ? 99.0 : std::min(99.0, 10 * std::log10(255.0 * 255.0 / mse));
    res.pass = res.mean_of_means <= options.tolerance_mean && res.bad_share <= options.tolerance_bad && res.psnr >= options.tolerance_psnr;

    if (want_heat) {
        res.heat_rgb.assign(size_t{w} * h * 3, 0);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                u8* out = &res.heat_rgb[(size_t{y} * w + x) * 3];
                if (ignore[size_t{y} * w + x]) {
                    out[0] = 40, out[1] = 50, out[2] = 90;
                    continue;
                }
                double worst = 0;
                for (u32 ch = 0; ch < 3; ++ch) worst = std::max(worst, std::fabs(static_cast<double>(pixel_at(rb, x, y, ch)) - pixel_at(cb, x, y, ch)));
                const double t = std::min(1.0, worst * 4.0 / 255.0);
                out[0] = static_cast<u8>(255 * std::min(1.0, 3 * t));
                out[1] = static_cast<u8>(255 * std::clamp(3 * t - 1, 0.0, 1.0));
                out[2] = static_cast<u8>(255 * std::clamp(3 * t - 2, 0.0, 1.0));
            }
    }
    return res;
}

bool compare_load_png(const fs::path& path, CompareImage& out, std::string& error) {
    u32 w = 0, h = 0;
    std::vector<u8> rgb;
    if (!fs::exists(path)) {
        error = "the file does not exist: " + display(path);
        return false;
    }
    if (!vk_png_read(path, w, h, rgb) || !w || !h) {
        error = "not a PNG that can be read: " + display(path);
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.resize(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) out.rgb[i] = rgb[i];
    return true;
}

namespace {

void write_result(JsonWriter& json, const CompareResult& r, const CompareOptions& options) {
    json.field("pass", r.pass);
    json.key("reference_size").begin_array().value(r.reference_width).value(r.reference_height).end_array();
    json.key("candidate_size").begin_array().value(r.candidate_width).value(r.candidate_height).end_array();
    json.key("compared_size").begin_array().value(r.width).value(r.height).end_array();
    json.field("range", r.range);
    json.key("transform").begin_object().field("shift_x", r.shift_x).field("shift_y", r.shift_y).field("scale_px", r.scale_px).end_object();
    json.field("masked_share", r.masked_share);
    json.key("mean_error_rgb").begin_array().value(r.mean_error[0]).value(r.mean_error[1]).value(r.mean_error[2]).end_array();
    json.key("max_error_rgb").begin_array().value(r.max_error[0]).value(r.max_error[1]).value(r.max_error[2]).end_array();
    json.field("bad_pixel_share", r.bad_share).field("psnr_db", r.psnr);
    json.key("used").begin_object().field("blur", options.blur).field("downscale", options.downscale).field("max_shift", options.max_shift).field("threshold", options.threshold);
    json.field("tolerance_mean_error", options.tolerance_mean).field("tolerance_bad_pixel_share", options.tolerance_bad).field("tolerance_psnr_db", options.tolerance_psnr).end_object();
    json.key("notes").begin_array();
    for (const std::string& n : r.notes) json.value(n);
    json.end_array();
}

std::string sanitize(const std::string& id) {
    std::string out;
    for (const char c : id) out += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') ? c : '_';
    return out.empty() ? "unnamed" : out;
}

// An entry's tolerance overrides and masks into options.
bool apply_entry(const JsonValue& entry, CompareOptions& options, std::string& error) {
    if (const auto* p = entry.find("present"); p && (!p->is_number() || p->number < 1 || p->number > UINT32_MAX || p->number != std::floor(p->number))) {
        error = "present must be a positive frame number";
        return false;
    }
    if (const JsonValue* t = entry.find("tolerance")) {
        if (!t->is_object()) {
            error = "tolerance must be an object";
            return false;
        }
        for (const char* key : {"mean_error", "bad_pixel_share", "psnr_min", "threshold", "blur", "max_shift"}) {
            if (const auto* v = t->find(key); v && (!v->is_number() || !std::isfinite(v->number) || v->number < 0)) {
                error = std::format("tolerance.{} must be a nonnegative number", key);
                return false;
            }
        }
        options.tolerance_mean = t->number_or("mean_error", options.tolerance_mean);
        options.tolerance_bad = t->number_or("bad_pixel_share", options.tolerance_bad);
        options.tolerance_psnr = t->number_or("psnr_min", options.tolerance_psnr);
        options.threshold = t->number_or("threshold", options.threshold);
        options.blur = t->number_or("blur", options.blur);
        const double shift = t->number_or("max_shift", options.max_shift);
        if (shift > 8 || shift != std::floor(shift) || options.tolerance_bad > 1) {
            error = "max_shift must be an integer from 0 to 8 and bad_pixel_share a fraction from 0 to 1";
            return false;
        }
        options.max_shift = static_cast<u32>(shift);
        options.range = t->string_or("range", options.range);
        if ((t->find("range") && !t->find("range")->is_string()) || (options.range != "auto" && options.range != "full" && options.range != "limited")) {
            error = "tolerance.range is auto, full or limited";
            return false;
        }
    }
    if (const JsonValue* m = entry.find("masks")) {
        if (!m->is_array()) {
            error = "masks must be an array of rectangles";
            return false;
        }
        for (const JsonValue& rect : m->array) {
            if (!rect.is_array() || rect.array.size() != 4) {
                error = "a mask is [x0, y0, x1, y1] as fractions of the frame";
                return false;
            }
            std::array<double, 4> a{};
            for (size_t i = 0; i < 4; ++i) {
                if (!rect.array[i].is_number() || rect.array[i].number < 0 || rect.array[i].number > 1) {
                    error = "a mask coordinate is a fraction from 0 to 1";
                    return false;
                }
                a[i] = rect.array[i].number;
            }
            if (a[0] > a[2] || a[1] > a[3]) {
                error = "mask coordinates are reversed";
                return false;
            }
            options.mask_rects.push_back(a);
        }
    }
    return true;
}

int run_catalogue(const InstallPaths& paths, const CompareCommand& command, JsonWriter& result) {
    const fs::path file = paths.knowledge / "references.json";
    const fs::path runs = command.runs.empty() ? paths.local / "runs" / "latest" / "frames" : command.runs;
    result.field("catalogue", display(file)).field("runs", display(runs));
    if (!fs::exists(file)) {
        result.field("ok", false).field("error", "there is no catalogue (knowledge/references.json)");
        return 1;
    }
    JsonValue root;
    std::string error;
    const std::vector<u8> bytes = read_file(file);
    if (!json_parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), root, error) || !root.is_object()) {
        result.field("ok", false).field("error", "the catalogue is not valid JSON: " + error);
        return 1;
    }
    const JsonValue* list = root.find("references");
    if (!list || !list->is_array()) {
        result.field("ok", false).field("error", "the catalogue has no \"references\" array");
        return 1;
    }
    std::error_code ignored;
    fs::create_directories(paths.local / "reports" / "compare", ignored);
    u32 compared = 0, passed = 0, failed = 0, missing = 0, invalid = 0;
    std::vector<std::string> ids;
    result.key("entries").begin_array();
    for (const JsonValue& entry : list->array) {
        const std::string id = entry.string_or("id"), file_name = entry.string_or("file");
        result.begin_object().field("id", id);
        std::string problem;
        if (!entry.is_object() || id.empty() || file_name.empty()) problem = "an entry needs an \"id\" and a \"file\"";
        else if (std::find(ids.begin(), ids.end(), id) != ids.end()) problem = "the id is used twice";
        ids.push_back(id);
        const std::string mode = entry.string_or("mode");
        if (problem.empty() && !mode.empty() && mode != "docked" && mode != "handheld") problem = "\"mode\" is docked or handheld";
        CompareOptions options = command.options;
        if (problem.empty()) apply_entry(entry, options, problem);
        if (!problem.empty()) {
            ++invalid;
            result.field("status", "invalid").field("error", problem).end_object();
            continue;
        }
        const fs::path reference_path = utf8_path(file_name);
        fs::path candidate_path;
        std::string no_candidate;
        if (const JsonValue* present = entry.find("present"); present && present->is_number() && present->number >= 1) {
            char name[40];
            std::snprintf(name, sizeof name, "frame-%06u.png", static_cast<unsigned>(present->number));
            candidate_path = runs / name;
        } else if (entry.find("scenario")) {
            no_candidate = "the entry names a scenario, which this command does not run: no screenshot to compare";
        } else {
            no_candidate = "the entry has no \"present\" (the run screenshot to compare) and no scenario";
        }
        if (!fs::exists(reference_path)) {
            ++missing;
            result.field("status", "missing_reference").field("file", file_name).end_object();
            continue;
        }
        if (!no_candidate.empty() || !fs::exists(candidate_path)) {
            ++missing;
            result.field("status", "missing_candidate").field("candidate", no_candidate.empty() ? display(candidate_path) : no_candidate).end_object();
            continue;
        }
        CompareImage ref, cand;
        std::string load_error;
        if (!compare_load_png(reference_path, ref, load_error) || !compare_load_png(candidate_path, cand, load_error)) {
            ++invalid;
            result.field("status", "invalid").field("error", load_error).end_object();
            continue;
        }
        if (const std::string mask_name = entry.string_or("mask_file"); !mask_name.empty() && !compare_load_png(utf8_path(mask_name), options.mask, load_error)) {
            ++invalid;
            result.field("status", "invalid").field("error", "the mask: " + load_error).end_object();
            continue;
        }
        const CompareResult r = compare_images(ref, cand, options, true);
        const fs::path heat = paths.local / "reports" / "compare" / (sanitize(id) + ".png");
        if (!r.heat_rgb.empty() && !vk_png_write(heat, r.width, r.height, r.heat_rgb)) {
            ++invalid;
            result.field("status", "invalid").field("error", "could not write " + display(heat)).end_object();
            continue;
        }
        ++compared;
        (r.pass ? passed : failed) += 1;
        result.field("status", r.pass ? "pass" : "fail").field("candidate", display(candidate_path));
        if (!r.heat_rgb.empty()) result.field("heat_map", display(heat));
        write_result(result, r, options);
        result.end_object();
    }
    result.end_array();
    result.key("summary").begin_object().field("entries", static_cast<u64>(list->array.size())).field("compared", compared).field("passed", passed).field("failed", failed).field("missing", missing).field("invalid", invalid).end_object();
    const bool ok = failed == 0 && invalid == 0;
    result.field("ok", ok).field("complete", missing == 0 && invalid == 0);
    return ok ? 0 : 1;
}

}  // namespace

int command_compare(const InstallPaths& paths, const CompareCommand& command, JsonWriter& result) {
    if (command.selftest) {
        int failures = 0, total = 0;
        result.key("tests").begin_array();
        compare_selftest([&](std::string_view name, bool ok) {
            ++total;
            result.begin_object().field("name", name).field("ok", ok).end_object();
            if (!ok) ++failures;
        });
        result.end_array();
        result.field("tests_run", total).field("ok", failures == 0);
        return failures == 0 ? 0 : 1;
    }
    if (command.catalogue) return run_catalogue(paths, command, result);
    CompareImage reference, candidate;
    std::string error;
    if (!compare_load_png(command.reference, reference, error) || !compare_load_png(command.candidate, candidate, error)) {
        result.field("ok", false).field("error", error);
        return 1;
    }
    CompareOptions options = command.options;
    if (!command.mask_file.empty() && !compare_load_png(command.mask_file, options.mask, error)) {
        result.field("ok", false).field("error", "the mask: " + error);
        return 1;
    }
    const CompareResult r = compare_images(reference, candidate, options, true);
    fs::path heat = command.heatmap;
    if (heat.empty()) heat = paths.local / "reports" / "compare" / (sanitize(display(command.candidate.stem())) + ".png");
    result.field("reference", display(command.reference)).field("candidate", display(command.candidate));
    if (!r.heat_rgb.empty()) {
        if (!vk_png_write(heat, r.width, r.height, r.heat_rgb)) {
            result.field("ok", false).field("error", "could not write " + display(heat));
            return 1;
        }
        result.field("heat_map", display(heat));
    }
    write_result(result, r, options);
    result.field("ok", r.pass);
    return r.pass ? 0 : 1;
}

// ---- the self-test: synthetic images only -----------------------------------------------------------------------------------------------------

namespace {

// A picture with gradients, sharp rectangles, a disc and lines: edges in both directions for the shift search, smooth areas for the range.
Img pattern(u32 w, u32 h, int ox = 0, int oy = 0) {
    Img im = make_image(w, h);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            const int px = static_cast<int>(x) - ox, py = static_cast<int>(y) - oy;
            float r = 255.0f * static_cast<float>(std::clamp(px, 0, static_cast<int>(w) - 1)) / static_cast<float>(w - 1);
            float g = 255.0f * static_cast<float>(std::clamp(py, 0, static_cast<int>(h) - 1)) / static_cast<float>(h - 1);
            float b = 128.0f;
            if (px > static_cast<int>(w) / 8 && px < static_cast<int>(w) / 3 && py > static_cast<int>(h) / 6 && py < static_cast<int>(h) / 2) r = 20, g = 200, b = 40;
            const double dx = px - w * 0.65, dy = py - h * 0.6;
            if (dx * dx + dy * dy < (h * 0.2) * (h * 0.2)) r = 240, g = 30, b = 30;
            if ((px / 7 + py / 11) % 2 == 0 && py > static_cast<int>(h) * 3 / 4) b = 230;
            if (std::abs(px - static_cast<int>(w) / 2) < 2) r = g = b = 255;
            const size_t i = (size_t{y} * w + x) * 3;
            im.rgb[i] = r, im.rgb[i + 1] = g, im.rgb[i + 2] = b;
        }
    return im;
}

void add_noise(Img& im, double amplitude, u64 seed) {
    u64 s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (float& v : im.rgb) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const double u = static_cast<double>(s >> 11) / static_cast<double>(1ull << 53);
        v = static_cast<float>(std::clamp(v + (u - 0.5) * 2 * amplitude, 0.0, 255.0));
    }
}

bool close(double a, double b, double tolerance) { return std::fabs(a - b) <= tolerance; }

}  // namespace

void compare_selftest(const std::function<void(std::string_view, bool)>& check) {
    const u32 w = 320, h = 180;
    const Img a = pattern(w, h);
    CompareOptions defaults;
    {
        const CompareResult r = compare_images(a, a, defaults, false);
        check("compare: an image against itself has no error and passes", r.pass && r.mean_of_means == 0 && r.bad_share == 0 && r.psnr >= 90 && r.shift_x == 0 && r.shift_y == 0);
    }
    {
        const fs::path dir = fs::temp_directory_path() / "ttyd-compare-selftest";
        std::error_code ignored;
        fs::create_directories(dir, ignored);
        std::vector<u8> bytes(a.rgb.size());
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(std::lround(a.rgb[i]));
        CompareImage loaded;
        std::string error;
        const bool written = vk_png_write(dir / "a.png", w, h, bytes), read = compare_load_png(dir / "a.png", loaded, error);
        bool same = read && loaded.width == w && loaded.height == h;
        for (size_t i = 0; same && i < bytes.size(); ++i) same = loaded.rgb[i] == static_cast<float>(bytes[i]);
        check("compare: a PNG written with stb reads back as the same pixels", written && same);
        fs::remove_all(dir, ignored);
    }
    {
        Img mild = a, strong = a;
        add_noise(mild, 4, 1);
        add_noise(strong, 70, 2);
        const CompareResult m = compare_images(a, mild, defaults, false), s = compare_images(a, strong, defaults, false);
        check("compare: light noise passes, heavy noise fails, and the PSNR orders them", m.pass && !s.pass && m.psnr > s.psnr + 10);
    }
    {
        Img limited = a;
        for (float& v : limited.rgb) v = std::round(16.0f + v * 219.0f / 255.0f);
        const CompareResult detected = compare_images(limited, a, defaults, false);
        CompareOptions forced_full = defaults;
        forced_full.range = "full";
        CompareOptions forced_limited = defaults;
        forced_limited.range = "limited";
        const CompareResult plain = compare_images(limited, a, forced_full, false), expanded = compare_images(limited, a, forced_limited, false);
        check("compare: a limited-range reference is detected and expanded (and fails when the range is forced to full)",
              detected.pass && detected.range.starts_with("limited (detected") && !plain.pass && expanded.pass && plain.mean_of_means > 10 * std::max(detected.mean_of_means, 0.1));
    }
    {
        Img full_range_ref = a;  // a reference that really is full range is left alone
        const CompareResult r = compare_images(full_range_ref, a, defaults, false);
        check("compare: a full-range reference is not expanded", r.range.starts_with("full"));
    }
    {
        const Img soft = gaussian_blur(a, 1.5);
        CompareOptions sharp = defaults;
        sharp.blur = 0;
        const CompareResult with_blur = compare_images(a, soft, defaults, false), without = compare_images(a, soft, sharp, false);
        check("compare: a blurred copy (compression) passes with the default blur, which also lowers its error", with_blur.pass && with_blur.mean_of_means < without.mean_of_means && with_blur.bad_share <= without.bad_share);
    }
    {
        const Img shifted = pattern(w, h, 1, 1);  // the content moved right and down by one pixel
        CompareOptions none = defaults;
        none.max_shift = 0;
        const CompareResult searched = compare_images(a, shifted, defaults, false), fixed = compare_images(a, shifted, none, false);
        check("compare: a one-pixel shift is found (dx and dy are +1: the reference pixel is one right and down in the candidate) and the search lowers the error",
              searched.pass && searched.shift_x == 1 && searched.shift_y == 1 && searched.mean_of_means < fixed.mean_of_means);
    }
    {
        // the candidate is the reference scaled about its centre to be two pixels wider
        Img wider = make_image(w, h);
        const double s = static_cast<double>(w + 2) / w;
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x)
                for (u32 c = 0; c < 3; ++c) wider.rgb[(size_t{y} * w + x) * 3 + c] = bilinear(a, static_cast<float>((x + 0.5 - w / 2.0) / s + w / 2.0 - 0.5), static_cast<float>((y + 0.5 - h / 2.0) / s + h / 2.0 - 0.5), c);
        CompareOptions none = defaults;
        none.max_shift = 0;
        const CompareResult searched = compare_images(a, wider, defaults, false), fixed = compare_images(a, wider, none, false);
        check("compare: a scale of two pixels of width is found and the search lowers the error", searched.scale_px == 2 && searched.mean_of_means < fixed.mean_of_means && close(searched.shift_x, 0, 1) && close(searched.shift_y, 0, 1));
    }
    {
        Img overlay = a;
        for (u32 y = h / 8; y < h / 8 + h / 3; ++y)
            for (u32 x = w / 20; x < w / 20 + w / 3; ++x)
                for (u32 c = 0; c < 3; ++c) overlay.rgb[(size_t{y} * w + x) * 3 + c] = 255.0f - overlay.rgb[(size_t{y} * w + x) * 3 + c];
        CompareOptions rect = defaults;
        rect.mask_rects.push_back({0.0, 0.1, 0.5, 0.6});
        CompareOptions with_png = defaults;
        with_png.mask = make_image(w / 2, h / 2);  // a mask at half size: white where the overlay is
        for (u32 y = 0; y < h / 2; ++y)
            for (u32 x = 0; x < w / 2; ++x)
                if (x >= w / 40 - 1 && x < w / 40 + w / 6 + 2 && y >= h / 16 - 1 && y < h / 16 + h / 6 + 2)
                    with_png.mask.rgb[(size_t{y} * (w / 2) + x) * 3] = with_png.mask.rgb[(size_t{y} * (w / 2) + x) * 3 + 1] = with_png.mask.rgb[(size_t{y} * (w / 2) + x) * 3 + 2] = 255.0f;
        const CompareResult plain = compare_images(a, overlay, defaults, false), by_rect = compare_images(a, overlay, rect, false), by_png = compare_images(a, overlay, with_png, false);
        check("compare: a changed region fails the comparison and passes when masked by a rectangle or by a mask image", !plain.pass && by_rect.pass && by_png.pass && by_rect.masked_share > 0.2 && by_png.masked_share > 0.04);
    }
    {
        const Img small = box_down(a, 2);
        const CompareResult r = compare_images(a, small, defaults, false);
        check("compare: an image of half the size is resampled and passes", r.pass && r.width == w && r.height == h && !r.notes.empty());
    }
    {
        const CompareResult r = compare_images(a, resize(a, w * 2, h * 2), defaults, false);
        check("compare: an image of twice the size is resampled and passes", r.pass && r.width == w && r.height == h);
    }
    {
        Img different = pattern(w, h, 60, 40);  // the same shapes, far away: a real difference
        const CompareResult r = compare_images(a, different, defaults, false);
        check("compare: a large displacement is a failure, not a shift to search for", !r.pass);
    }
    {
        const CompareResult r = compare_images(a, a, defaults, true);
        bool heat_ok = r.heat_rgb.size() == size_t{w} * h * 3;
        const size_t centre = (size_t{h / 2} * w + w / 2) * 3;
        heat_ok = heat_ok && r.heat_rgb[centre] == 0 && r.heat_rgb[centre + 1] == 0 && r.heat_rgb[centre + 2] == 0 && r.heat_rgb[2] == 90;  // no error is black; the border band is blue-grey
        Img different = a;
        for (size_t i = 0; i < size_t{40} * 3; ++i) different.rgb[(size_t{h / 2} * w + w / 2 - 20) * 3 + i] = 0;
        const CompareResult d = compare_images(a, different, defaults, true);
        check("compare: the heat map is black where there is no error, blue-grey in the border band and brighter where the images differ", heat_ok && (d.heat_rgb[centre] > 0));
    }
    {
        // the catalogue
        const fs::path dir = fs::temp_directory_path() / "ttyd-compare-selftest-catalogue";
        std::error_code ignored;
        fs::remove_all(dir, ignored);
        fs::create_directories(dir / "frames", ignored);
        fs::create_directories(dir / "knowledge", ignored);
        fs::create_directories(dir / "shots", ignored);
        auto rgb_bytes = [](const Img& im) {
            std::vector<u8> bytes(im.rgb.size());
            for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<u8>(std::lround(im.rgb[i]));
            return bytes;
        };
        Img broken = a;
        for (size_t i = 0; i < broken.rgb.size(); i += 3) broken.rgb[i] = 255.0f - broken.rgb[i];
        vk_png_write(dir / "shots" / "same.png", w, h, rgb_bytes(a));
        vk_png_write(dir / "shots" / "other.png", w, h, rgb_bytes(a));
        vk_png_write(dir / "frames" / "frame-000001.png", w, h, rgb_bytes(a));
        vk_png_write(dir / "frames" / "frame-000002.png", w, h, rgb_bytes(broken));
        const std::string shots = display(dir / "shots");
        auto entry = [&](const std::string& id, const std::string& file, const std::string& extra) { return "{\"id\":\"" + id + "\",\"file\":\"" + file + "\"" + extra + "}"; };
        const std::string catalogue = "{\"format\":1,\"references\":[" + entry("pass", shots + "/same.png", ",\"present\":1,\"mode\":\"docked\"") + "," + entry("fail", shots + "/other.png", ",\"present\":2") + "," +
                                      entry("no-file", shots + "/absent.png", ",\"present\":1") + "," + entry("no-frame", shots + "/same.png", ",\"present\":99") + "," + entry("scenario", shots + "/same.png", ",\"scenario\":\"tests/x\"") + "," +
                                      entry("bad-mode", shots + "/same.png", ",\"present\":1,\"mode\":\"tv\"") + "]}";
        std::string text = catalogue;
        for (size_t at = 0; (at = text.find('\\', at)) != std::string::npos; at += 2) text.insert(at, "\\");  // Windows paths in JSON strings
        write_text(dir / "knowledge" / "references.json", text);
        InstallPaths paths{{}, {}, dir / "local", dir / "knowledge"};
        CompareCommand command;
        command.catalogue = true;
        command.runs = dir / "frames";
        JsonWriter json;
        json.begin_object();
        const int code = command_compare(paths, command, json);
        json.end_object();
        JsonValue parsed;
        std::string error;
        const bool parsed_ok = json_parse(json.text(), parsed, error);
        const JsonValue* summary = parsed_ok ? parsed.find("summary") : nullptr;
        const bool counts = summary && summary->number_or("compared", -1) == 2 && summary->number_or("passed", -1) == 1 && summary->number_or("failed", -1) == 1 && summary->number_or("missing", -1) == 3 &&
                            summary->number_or("invalid", -1) == 1;
        check("compare: the catalogue compares the entries that have a reference and a screenshot, lists the missing ones, flags an invalid one and fails on a failing one", parsed_ok && counts && code == 1);
        write_text(dir / "knowledge" / "references.json", "{\"format\":1,\"references\":[]}");
        JsonWriter empty;
        empty.begin_object();
        const int empty_code = command_compare(paths, command, empty);
        empty.end_object();
        JsonValue empty_parsed;
        const bool empty_ok = json_parse(empty.text(), empty_parsed, error) && empty_parsed.find("summary") && empty_parsed.find("summary")->number_or("entries", -1) == 0;
        check("compare: an empty catalogue compares nothing and passes", empty_ok && empty_code == 0);
        fs::remove_all(dir, ignored);
    }
    {
        JsonValue v;
        std::string error;
        const bool ok = json_parse("{\"a\":[1,2.5,{\"b\":\"x\\u00e9\\n\"}],\"c\":true,\"d\":null}", v, error);
        const JsonValue* a2 = ok ? v.find("a") : nullptr;
        const bool shape = a2 && a2->array.size() == 3 && a2->array[1].number == 2.5 && a2->array[2].string_or("b") == "x\xC3\xA9\n" && v.bool_or("c", false);
        JsonValue bad;
        check("compare: the JSON reader reads nested values and escapes and rejects broken text", ok && shape && !json_parse("{\"a\":}", bad, error) && !json_parse("[1,2", bad, error) && !json_parse("{} x", bad, error));
    }
}

}  // namespace ttyd
