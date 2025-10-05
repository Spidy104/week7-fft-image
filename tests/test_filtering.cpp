//
// Created by dibo on 30/09/2025.
//

#include "gtest/gtest.h"
#include "core/mask_utils.h"
#include "fftw3.h"
#include <memory>
#include <ranges>

// RAII wrapper for FFTW plans
class FftwPlan {
public:
    explicit FftwPlan(fftw_plan plan) : plan_(plan) {}
    ~FftwPlan() { if (plan_) fftw_destroy_plan(plan_); }

    FftwPlan(const FftwPlan&) = delete;
    FftwPlan& operator=(const FftwPlan&) = delete;
    FftwPlan(FftwPlan&& other) noexcept : plan_(std::exchange(other.plan_, nullptr)) {}
    FftwPlan& operator=(FftwPlan&& other) noexcept {
        if (this != &other) {
            if (plan_) fftw_destroy_plan(plan_);
            plan_ = std::exchange(other.plan_, nullptr);
        }
        return *this;
    }

    void execute() const { fftw_execute(plan_); }

private:
    fftw_plan plan_;
};

// RAII wrapper for FFTW memory
template<typename T>
class FftwArray {
public:
    explicit FftwArray(std::size_t size)
        : ptr_(static_cast<T*>(fftw_malloc(sizeof(T) * size))), size_(size) {}

    ~FftwArray() { if (ptr_) fftw_free(ptr_); }

    FftwArray(const FftwArray&) = delete;
    FftwArray& operator=(const FftwArray&) = delete;
    FftwArray(FftwArray&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    FftwArray& operator=(FftwArray&& other) noexcept {
        if (this != &other) {
            if (ptr_) fftw_free(ptr_);
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    [[nodiscard]] T* get() const noexcept { return ptr_; }
    [[nodiscard]] T& operator[](std::size_t idx) const noexcept { return ptr_[idx]; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    T* ptr_;
    std::size_t size_;
};

TEST(FilteringTest, LowPassReducesVariance) {
    constexpr int W = 64, H = 64;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg<float> img(W, H, 1, 1, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            img(x, y) = ((x / 4) % 2 == (y / 4) % 2) ? 255.0f : 0.0f;
        }
    }

    const auto orig_var = img.variance();

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 5, false, 0);  // W=width, H=height (matches CImg constructor)
    cimg_library::CImg<double> realP(W, H), imagP(W, H);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            realP(x, y) = out[idx][0];
            imagP(x, y) = out[idx][1];
        }
    }

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] = realP(x, y) * mask_val;
            out[idx][1] = imagP(x, y) * mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg<float> blurred(W, H);
    for (int i = 0; i < N; ++i) {
        blurred.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    const auto blurred_var = blurred.variance();
    EXPECT_LT(blurred_var, orig_var * 0.5f);
}

TEST(FilteringTest, HighPassPreservesVarianceOnSmooth) {
    constexpr int W = 64, H = 64;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg<float> img(W, H, 1, 1, 128.0f);
    const auto orig_var = img.variance();

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 5, true, 0); // high-pass with correct frequency domain mask
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    const auto filtered_var = filtered.variance();
    EXPECT_NEAR(filtered_var, orig_var, 1e-5f);
}

TEST(FilteringTest, SoftMaskIntermediateVariance) {
    constexpr int W = 64, H = 64;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg<float> img(W, H, 1, 1, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            img(x, y) = ((x / 4) % 2 == (y / 4) % 2) ? 255.0f : 0.0f;
        }
    }

    const auto orig_var = img.variance();

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 15, false, 10);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg<float> filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    const auto filtered_var = filtered.variance();
    EXPECT_GT(filtered_var, orig_var * 0.1f);
    EXPECT_LT(filtered_var, orig_var * 0.9f);
}

TEST(FilteringTest, DifferentRadiiEffect) {
    constexpr int W = 64, H = 64;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg<float> img(W, H, 1, 1, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            img(x, y) = ((x / 4) % 2 == (y / 4) % 2) ? 255.0f : 0.0f;
        }
    }

    const auto orig_var = img.variance();

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask_small = make_frequency_mask(W, H, 2, false, 0);  // Use frequency mask
    const auto mask_large = make_frequency_mask(W, H, 20, false, 0);  // Use frequency mask

    // Small radius
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask_small(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg<float> filtered_small(W, H);
    for (int i = 0; i < N; ++i) {
        filtered_small.data()[i] = static_cast<float>(in[i][0] * scale);
    }
    const auto var_small = filtered_small.variance();

    // Large radius - reset data
    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }
    fwd.execute();

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask_large(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }
    inv.execute();

    cimg_library::CImg<float> filtered_large(W, H);
    for (int i = 0; i < N; ++i) {
        filtered_large.data()[i] = static_cast<float>(in[i][0] * scale);
    }
    const auto var_large = filtered_large.variance();

    EXPECT_LT(var_small, var_large);
    EXPECT_LT(var_large, orig_var);
}

TEST(FilteringTest, ImpulseResponseSpread) {
    constexpr int W = 32, H = 32;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg<float> img(W, H, 1, 1, 0.0f);
    img(W/2, H/2) = 255.0f;

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 5, false, 0);  // Use frequency mask for FFTW data
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    // Count nonzero pixels using ranges (C++20)
    const auto nonzero_count = std::ranges::count_if(
        std::ranges::subrange(filtered.data(), filtered.data() + N),
        [](const float val) { return val > 1.0f; }
    );

    EXPECT_GT(nonzero_count, 1);
}

TEST(FilteringTest, ConstantImageRemainsConstant) {
    constexpr int W = 32, H = 32;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);
    constexpr float expected_value = 42.0f;

    cimg_library::CImg img(W, H, 1, 1, expected_value);

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 5, false, 0);  // Use frequency mask for FFTW data
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    // Check all values using ranges (C++20)
    const auto all_correct = std::ranges::all_of(
        std::ranges::subrange(filtered.data(), filtered.data() + N),
        [expected_value](float val) { return std::abs(val - expected_value) < 1e-3f; }
    );

    EXPECT_TRUE(all_correct);
}

TEST(FilteringTest, NonSquareImageFiltering) {
    constexpr int W = 32, H = 16;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg img(W, H, 1, 1, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            img(x, y) = ((x / 4) % 2 == (y / 4) % 2) ? 255.0f : 0.0f;
        }
    }

    const auto orig_var = img.variance();

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 2, false, 0);  // Use smaller radius for non-square image
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg<float> filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    const auto filtered_var = filtered.variance();
    EXPECT_LT(filtered_var, orig_var * 0.8f);  // More reasonable expectation for non-square images
}

TEST(FilteringTest, AllZerosImageRemainsZero) {
    constexpr int W = 32, H = 32;
    constexpr int N = W * H;
    constexpr float scale = 1.0f / static_cast<float>(N);

    cimg_library::CImg img(W, H, 1, 1, 0.0f);

    FftwArray<fftw_complex> in(N);
    FftwArray<fftw_complex> out(N);

    for (int i = 0; i < N; ++i) {
        in[i][0] = static_cast<double>(img.data()[i]);
        in[i][1] = 0.0;
    }

    const FftwPlan fwd(fftw_plan_dft_2d(H, W, in.get(), out.get(), FFTW_FORWARD, FFTW_ESTIMATE));
    fwd.execute();

    const auto mask = make_frequency_mask(W, H, 5, false, 0);  // Use frequency mask for FFTW data
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const auto idx = y * W + x;
            const auto mask_val = static_cast<double>(mask(x, y));
            out[idx][0] *= mask_val;
            out[idx][1] *= mask_val;
        }
    }

    const FftwPlan inv(fftw_plan_dft_2d(H, W, out.get(), in.get(), FFTW_BACKWARD, FFTW_ESTIMATE));
    inv.execute();

    cimg_library::CImg filtered(W, H);
    for (int i = 0; i < N; ++i) {
        filtered.data()[i] = static_cast<float>(in[i][0] * scale);
    }

    // Check all values are zero using ranges (C++20)
    const auto all_zero = std::ranges::all_of(
        std::ranges::subrange(filtered.data(), filtered.data() + N),
        [](const float val) { return std::abs(val) < 1e-6f; }
    );

    EXPECT_TRUE(all_zero);
}
