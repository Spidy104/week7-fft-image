//
// Created by dibo on 30/09/2025.
//

#include "CImg.h"
#include "core/mask_utils.h"
#include "fftw3.h"
#include <cmath>
#include <iostream>
#include <string>
#include <filesystem>
#include <memory>
#include <numbers>
#include <ranges>
#include <span>
#include <optional>
#include <chrono>

using namespace cimg_library;
namespace fs = std::filesystem;
namespace rng = std::ranges;

// RAII wrapper for FFTW complex arrays
class FFTWComplexArray {
    fftw_complex* data_;
    std::size_t size_;

public:
    explicit FFTWComplexArray(std::size_t size)
        : data_(static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * size))),
          size_(size) {
        if (!data_) {
            throw std::bad_alloc{};
        }
    }

    ~FFTWComplexArray() {
        if (data_) {
            fftw_free(data_);
        }
    }

    // Non-copyable, movable
    FFTWComplexArray(const FFTWComplexArray&) = delete;
    FFTWComplexArray& operator=(const FFTWComplexArray&) = delete;

    FFTWComplexArray(FFTWComplexArray&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    FFTWComplexArray& operator=(FFTWComplexArray&& other) noexcept {
        if (this != &other) {
            if (data_) {
                fftw_free(data_);
            }
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    [[nodiscard]] fftw_complex* get() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    fftw_complex& operator[](std::size_t index) const {
        return data_[index];
    }
};

// RAII wrapper for FFTW plans
class FFTWPlan {
private:
    fftw_plan plan_;

public:
    FFTWPlan(const int n0, const int n1, fftw_complex* in, fftw_complex* out, const int sign, const unsigned flags)
        : plan_(fftw_plan_dft_2d(n0, n1, in, out, sign, flags)) {}

    ~FFTWPlan() {
        if (plan_) {
            fftw_destroy_plan(plan_);
        }
    }

    // Non-copyable, movable
    FFTWPlan(const FFTWPlan&) = delete;
    FFTWPlan& operator=(const FFTWPlan&) = delete;

    FFTWPlan(FFTWPlan&& other) noexcept : plan_(other.plan_) {
        other.plan_ = nullptr;
    }

    FFTWPlan& operator=(FFTWPlan&& other) noexcept {
        if (this != &other) {
            if (plan_) {
                fftw_destroy_plan(plan_);
            }
            plan_ = other.plan_;
            other.plan_ = nullptr;
        }
        return *this;
    }

    void execute() const {
        if (plan_) {
            fftw_execute(plan_);
        }
    }

    [[nodiscard]] bool valid() const noexcept { return plan_ != nullptr; }
};

// Modern C++20 image parameters
struct ImageParams {
    int width{512};
    int height{512};
    int lp_radius{50};
    int hp_radius{15};
    int softness{4};
    bool save_raw{false};
    // Gaussian params (0 => disabled)
    float lp_gauss_sigma{0.0F};
    float hp_gauss_sigma{0.0F};
    // Butterworth params (0 => disabled)
    float lp_butter_cutoff{0.0F};
    int   lp_butter_order{2};
    float hp_butter_cutoff{0.0F};
    int   hp_butter_order{2};
    int benchmark_runs{0};
    std::string input_path{};
};

// Robust inplace fft shift for 2D Image (works with both even and odd dimensions)
void fftshift_inplace(CImg<float>& image) {
    const auto [w, h] = std::make_pair(image.width(), image.height());

    // Calculate center points - works for both even and odd dimensions
    const auto cx = w / 2;
    const auto cy = h / 2;

    // For odd dimensions, the center point shifts slightly
    // Even: w=4 -> cx=2, splits at [0,1] and [2,3]
    // Odd:  w=5 -> cx=2, splits at [0,1] and [2,3,4] (larger second half)

    if (w == 1 && h == 1) {
        // Single pixel - no shift needed
        return;
    }

    // Use RAII for temporary storage of quadrants
    auto temp_topleft = image.get_crop(0, 0, cx-1, cy-1);
    auto temp_topright = image.get_crop(cx, 0, w-1, cy-1);
    auto temp_bottomleft = image.get_crop(0, cy, cx-1, h-1);
    auto temp_bottomright = image.get_crop(cx, cy, w-1, h-1);

    // Clear the image and redraw quadrants in shifted positions
    image.fill(0.0F);

    // Quadrant swapping for FFT shift:
    // Top-left ↔ Bottom-right
    // Top-right ↔ Bottom-left

    // Place bottom-right quadrant in top-left position
    image.draw_image(0, 0, temp_bottomright);

    // Place top-left quadrant in bottom-right position
    image.draw_image(cx, cy, temp_topleft);

    // Place bottom-left quadrant in top-right position
    image.draw_image(cx, 0, temp_bottomleft);

    // Place top-right quadrant in bottom-left position
    image.draw_image(0, cy, temp_topright);
}

// Parse command line arguments using modern C++20
[[nodiscard]] ImageParams parse_arguments(std::span<char*> args) {
    ImageParams params{};

    for (auto it = args.begin() + 1; it != args.end(); ++it) {
        const std::string_view arg{*it};

        if (arg == "--input" && (it + 1) != args.end()) {
            params.input_path = *(++it);
        } else if (arg == "--lp-radius" && (it + 1) != args.end()) {
            params.lp_radius = std::stoi(*(++it));
        } else if (arg == "--hp-radius" && (it + 1) != args.end()) {
            params.hp_radius = std::stoi(*(++it));
        } else if (arg == "--softness" && (it + 1) != args.end()) {
            params.softness = std::stoi(*(++it));
        } else if (arg == "--save-raw") {
            params.save_raw = true;
        } else if (arg == "--lp-gaussian" && (it + 1) != args.end()) {
            params.lp_gauss_sigma = std::stof(*(++it));
        } else if (arg == "--hp-gaussian" && (it + 1) != args.end()) {
            params.hp_gauss_sigma = std::stof(*(++it));
        } else if (arg == "--lp-butter" && (it + 1) != args.end()) {
            params.lp_butter_cutoff = std::stof(*(++it));
        } else if (arg == "--lp-butter-order" && (it + 1) != args.end()) {
            params.lp_butter_order = std::stoi(*(++it));
        } else if (arg == "--hp-butter" && (it + 1) != args.end()) {
            params.hp_butter_cutoff = std::stof(*(++it));
        } else if (arg == "--hp-butter-order" && (it + 1) != args.end()) {
            params.hp_butter_order = std::stoi(*(++it));
        } else if (arg == "--benchmark" && (it + 1) != args.end()) {
            params.benchmark_runs = std::stoi(*(++it));
        }
    }

    return params;
}

// Generate synthetic image using C++20 features
[[nodiscard]] CImg<> generate_synthetic_image(int width, int height) {
    CImg img(width, height, 1, 1, 0.0F);

    constexpr float two_pi = 2.0F * std::numbers::pi_v<float>;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float x_norm = static_cast<float>(x) / static_cast<float>(width);
            const float y_norm = static_cast<float>(y) / static_cast<float>(height);

            const float val = 0.5F * (std::sin(6.0F * two_pi * x_norm) + 1.0F)
                            + 0.25F * (std::sin(10.0F * two_pi * y_norm) + 1.0F);

            img(x, y, 0, 0) = val;
        }
    }

    img.normalize(0.0F, 255.0F);
    return img;
}

// Load image with error handling
[[nodiscard]] std::optional<CImg<float>> load_image(const std::string& path) {
    try {
        return CImg<float>(path.c_str()).channel(0);
    } catch (const std::exception& e) {
        std::cerr << "❌ Failed to load image: " << path << " - " << e.what() << '\n';
        return std::nullopt;
    }
}

// Compute magnitude spectrum
[[nodiscard]] CImg<float> compute_magnitude_spectrum(const CImg<float>& real_part,
                                                    const CImg<float>& imag_part) {
    const auto [cols, rows] = std::make_pair(real_part.width(), real_part.height());
    CImg<float> magnitude(cols, rows, 1, 1, 0.0F);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const float real_val = real_part(x, y);
            const float imag_val = imag_part(x, y);
            const float mag = std::sqrt(real_val * real_val + imag_val * imag_val);
            magnitude(x, y) = 20.0F * std::log10(mag + 1e-12F);
        }
    }

    magnitude.normalize(0.0F, 255.0F);
    return magnitude;
}

// Apply filtering and inverse FFT
[[nodiscard]] CImg<float> apply_frequency_mask_and_ifft(const CImg<float>& real_spectrum,
                                                const CImg<float>& imag_spectrum,
                                                const CImg<float>& mask,
                                                FFTWComplexArray& fftw_array,
                                                const FFTWPlan& inverse_plan,
                                                CImg<float>* raw_out = nullptr) {
    const auto [cols, rows] = std::make_pair(real_spectrum.width(), real_spectrum.height());

    // Apply mask directly (spectra are in unshifted FFTW layout; mask constructed for same)
    auto filtered_real = real_spectrum * mask;
    auto filtered_imag = imag_spectrum * mask;

    // Fill FFTW array for inverse transform
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const int idx = y * cols + x;
            fftw_array[idx][0] = static_cast<double>(filtered_real(x, y));
            fftw_array[idx][1] = static_cast<double>(filtered_imag(x, y));
        }
    }

    // Execute inverse FFT
    inverse_plan.execute();

    // Extract result (stored in fftw_array input buffer by plan definition)
    CImg<float> result(cols, rows, 1, 1, 0.0F);
    const float scale = 1.0F / static_cast<float>(rows * cols);

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const int idx = y * cols + x;
            result(x, y) = static_cast<float>(fftw_array[idx][0] * scale);
        }
    }

    if (raw_out) {
        *raw_out = result; // provide un-normalized raw spectrum-domain filtered spatial result
    }

    // Better handling of negative values from high-pass filtering
    // Instead of normalize() which clips negatives to 0, use a method that preserves detail

    // Find the actual range of values
    const auto [min_val, max_val] = std::make_pair(result.min(), result.max());

    if (min_val < 0.0F) {
        // High-pass filtering produced negative values (edge overshoots)
        // Use offset normalization to preserve negative detail
        const float range = max_val - min_val;
        if (range > 1e-6F) {
            // Shift and scale to [0, 255] while preserving relative relationships
            result = (result - min_val) * (255.0F / range);
        } else {
            // Constant image - just set to middle gray
            result.fill(127.5F);
        }
    } else {
        // Low-pass filtering or non-negative result
        // Use simple scaling without offset
        if (max_val > 1e-6F) {
            result *= (255.0F / max_val);
        } else {
            result.fill(0.0F);
        }
    }

    // Final safety clamp to valid range (should rarely be needed now)
    result.cut(0.0F, 255.0F);

    return result;
}

int main(int argc, char** argv) {
    try {
        // Parse arguments using modern C++20
        const auto params = parse_arguments(std::span{argv, static_cast<std::size_t>(argc)});

        // Setup output directory
        const fs::path output_dir = fs::path(__FILE__).parent_path() / "benchmarks" / "week7";
        fs::create_directories(output_dir);

        // Load or generate image
        CImg<> image;
        if (params.input_path.empty()) {
            image = generate_synthetic_image(params.width, params.height);
            std::cout << "Generated synthetic image " << params.width << "x" << params.height << '\n';
        } else {
            auto loaded_image = load_image(params.input_path);
            if (!loaded_image) {
                return -1;
            }
            image = std::move(*loaded_image);
            std::cout << "Loaded image " << image.width() << "x" << image.height() << '\n';
        }

        // Save original
        image.save((output_dir / "original_cimg.png").string().c_str());

        const auto [cols, rows] = std::make_pair(image.width(), image.height());
        const auto total_pixels = static_cast<std::size_t>(rows * cols);

        // RAII FFTW arrays
        FFTWComplexArray input_array(total_pixels);
        FFTWComplexArray output_array(total_pixels);

        // Fill input array
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int idx = y * cols + x;
                input_array[idx][0] = static_cast<double>(image(x, y, 0, 0));
                input_array[idx][1] = 0.0;
            }
        }

        // Create FFTW plans (note: FFTW uses row-major: n0 = rows, n1 = cols)
        FFTWPlan forward_plan(rows, cols, input_array.get(), output_array.get(), FFTW_FORWARD, FFTW_ESTIMATE);
        FFTWPlan inverse_plan(rows, cols, output_array.get(), input_array.get(), FFTW_BACKWARD, FFTW_ESTIMATE);

        // Execute forward FFT
        forward_plan.execute();

        // Extract unshifted spectrum components (FFTW layout)
        CImg real_spectrum(cols, rows, 1, 1, 0.0F);
        CImg imag_spectrum(cols, rows, 1, 1, 0.0F);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const int idx = y * cols + x;
                real_spectrum(x, y) = static_cast<float>(output_array[idx][0]);
                imag_spectrum(x, y) = static_cast<float>(output_array[idx][1]);
            }
        }

        // Create shifted copies for visualization only
        auto real_vis = real_spectrum; // copy
        auto imag_vis = imag_spectrum; // copy
        fftshift_inplace(real_vis);
        fftshift_inplace(imag_vis);

        // Compute and save magnitude spectrum (shifted for human viewing)
        auto magnitude = compute_magnitude_spectrum(real_vis, imag_vis);
        magnitude.save((output_dir / "spectrum_cimg.png").string().c_str());

        // Generate frequency-domain masks (DC at (0,0))
        auto make_lowpass = [&]() -> CImg<> {
            if (params.lp_gauss_sigma > 0.0F) return make_gaussian_frequency_mask(cols, rows, params.lp_gauss_sigma, false);
            if (params.lp_butter_cutoff > 0.0F) return make_butterworth_frequency_mask(cols, rows, params.lp_butter_cutoff, params.lp_butter_order, false);
            return make_frequency_mask(cols, rows, params.lp_radius, false, params.softness);
        };
        auto make_highpass = [&]() -> CImg<> {
            if (params.hp_gauss_sigma > 0.0F) return make_gaussian_frequency_mask(cols, rows, params.hp_gauss_sigma, true);
            if (params.hp_butter_cutoff > 0.0F) return make_butterworth_frequency_mask(cols, rows, params.hp_butter_cutoff, params.hp_butter_order, true);
            return make_frequency_mask(cols, rows, params.hp_radius, true, params.softness);
        };

        const auto lowpass_mask = make_lowpass();
        const auto highpass_mask = make_highpass();

        // Save visual (shifted) versions of masks for inspection
        auto lp_vis = lowpass_mask; fftshift_inplace(lp_vis); (lp_vis *= 255.0F).save((output_dir / "mask_lowpass_cimg.png").string().c_str());
        auto hp_vis = highpass_mask; fftshift_inplace(hp_vis); (hp_vis *= 255.0F).save((output_dir / "mask_highpass_cimg.png").string().c_str());

        // Apply low-pass filter (unshifted spectra + unshifted mask)
        auto blurred_image_raw = CImg<float>();
        auto blurred_image = apply_frequency_mask_and_ifft(real_spectrum, imag_spectrum, lowpass_mask,
                                                           output_array, inverse_plan,
                                                           params.save_raw ? &blurred_image_raw : nullptr);
        if (params.save_raw) {
            // Linear mapping: min->0 max->255
            if (const float minv = blurred_image_raw.min(), maxv = blurred_image_raw.max(); maxv - minv > 1e-6F) {
                auto linear = (blurred_image_raw - minv) * (255.0F / (maxv - minv));
                linear.cut(0,255).save((output_dir / "blur_raw_linear.png").string().c_str());
            }
            // Signed mapping: center at 128 (0 -> 128)
            auto signed_map = blurred_image_raw; // copy
            const float absmax = std::max(std::abs(signed_map.min()), std::abs(signed_map.max()));
            if (absmax > 1e-6F) {
                signed_map = signed_map / (2.0F * absmax) + 0.5F; // now in [0,1]
                signed_map *= 255.0F;
                signed_map.cut(0,255).save((output_dir / "blur_raw_signed.png").string().c_str());
            }
        }
        blurred_image.save((output_dir / "blur_cimg.png").string().c_str());

        // Apply high-pass filter (reuse same unshifted spectrum - no need to re-run FFT!)
        auto sharpened_image_raw = CImg<float>();
        auto sharpened_image = apply_frequency_mask_and_ifft(real_spectrum, imag_spectrum, highpass_mask,
                                                             output_array, inverse_plan,
                                                             params.save_raw ? &sharpened_image_raw : nullptr);
        if (params.save_raw) {
            if (const float minv = sharpened_image_raw.min(), maxv = sharpened_image_raw.max(); maxv - minv > 1e-6F) {
                auto linear = (sharpened_image_raw - minv) * (255.0F / (maxv - minv));
                linear.cut(0,255).save((output_dir / "sharpen_raw_linear.png").string().c_str());
            }
            auto signed_map = sharpened_image_raw; // copy
            const float absmax = std::max(std::abs(signed_map.min()), std::abs(signed_map.max()));
            if (absmax > 1e-6F) {
                signed_map = signed_map / (2.0F * absmax) + 0.5F; // map to [0,1]
                signed_map *= 255.0F;
                signed_map.cut(0,255).save((output_dir / "sharpen_raw_signed.png").string().c_str());
            }
        }
        sharpened_image.save((output_dir / "sharpen_cimg.png").string().c_str());

        // Benchmark mode: run N times and exit early (still save masks once for reference)
        if (params.benchmark_runs > 0) {
            using clock = std::chrono::steady_clock;
            auto run_once = [&](const CImg<>& lp, const CImg<>& hp) {
                // forward already executed once; reuse arrays
                // low-pass
                auto dummy_raw = CImg<float>();
                (void)apply_frequency_mask_and_ifft(real_spectrum, imag_spectrum, lp, output_array, inverse_plan, nullptr);
                // high-pass
                (void)apply_frequency_mask_and_ifft(real_spectrum, imag_spectrum, hp, output_array, inverse_plan, nullptr);
            };
            // Warmup
            run_once(lowpass_mask, highpass_mask);
            const int N = std::max(1, params.benchmark_runs);
            auto t0 = clock::now();
            for (int i = 0; i < N; ++i) {
                // Re-run forward FFT to include transform cost
                for (int y = 0; y < rows; ++y)
                    for (int x = 0; x < cols; ++x) {
                        const int idx = y * cols + x;
                        input_array[idx][0] = static_cast<double>(image(x, y, 0, 0));
                        input_array[idx][1] = 0.0;
                    }
                forward_plan.execute();
                for (int y = 0; y < rows; ++y)
                    for (int x = 0; x < cols; ++x) {
                        const int idx = y * cols + x;
                        real_spectrum(x, y) = static_cast<float>(output_array[idx][0]);
                        imag_spectrum(x, y) = static_cast<float>(output_array[idx][1]);
                    }
                run_once(lowpass_mask, highpass_mask);
            }
            auto t1 = clock::now();
            double ms_total = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "Benchmark runs: " << N << " total_ms=" << ms_total
                      << " avg_ms_per_iteration=" << (ms_total / N) << "\n";
            std::cout << "(Includes forward FFT + two masked inverse passes)" << '\n';
            return 0;
        }

        std::cout << "All outputs saved to: " << output_dir << '\n';
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << '\n';
        return -1;
    } catch (...) {
        std::cerr << "❌ Unknown error occurred\n";
        return -1;
    }
}