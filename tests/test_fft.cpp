//
// Created by dibo on 30/09/2025.
//

#include "gtest/gtest.h"
#include "CImg.h"
#include "fftw3.h"
#include <random>

TEST(FFTTest, RoundTripIdentity) {
    constexpr int W = 64, H = 64;
    cimg_library::CImg<> img(W, H, 1, 1, 0);
    for (int i = 0; i < W * H; ++i) img.data()[i] = static_cast<float>(i % 256);

    constexpr int N = W * H;
    const auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    const auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));

    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            in[y * W + x][0] = img(x, y);
            in[y * W + x][1] = 0.0;
        }

    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);

    constexpr double scale = 1.0 / (W * H);
    for (int i = 0; i < N; ++i) {
        const auto recovered = static_cast<float>(in[i][0] * scale);
        EXPECT_NEAR(img.data()[i], recovered, 1e-3f);
    }

    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, AllZerosInput) {
    constexpr int W = 32, H = 32;
    cimg_library::CImg<> img(W, H, 1, 1, 0);
    constexpr int N = W * H;
    const auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    const auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int i = 0; i < N; ++i) {
        in[i][0] = 0.0;
        in[i][1] = 0.0;
    }
    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int i = 0; i < N; ++i) {
        EXPECT_NEAR(in[i][0] * scale, 0.0, 1e-6);
        EXPECT_NEAR(in[i][1] * scale, 0.0, 1e-6);
    }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, ConstantInput) {
    constexpr int W = 16, H = 16;
    cimg_library::CImg<> img(W, H, 1, 1, 5.0f);
    constexpr int N = W * H;
    auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int i = 0; i < N; ++i) {
        in[i][0] = 5.0;
        in[i][1] = 0.0;
    }
    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int i = 0; i < N; ++i) {
        EXPECT_NEAR(in[i][0] * scale, 5.0, 1e-3);
        EXPECT_NEAR(in[i][1] * scale, 0.0, 1e-3);
    }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, ImpulseInput) {
    constexpr int W = 8, H = 8;
    cimg_library::CImg<> img(W, H, 1, 1, 0);
    img(3, 4) = 1.0f;
    constexpr int N = W * H;
    const auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    const auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            in[y * W + x][0] = img(x, y);
            in[y * W + x][1] = 0.0;
        }
    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int idx = y * W + x;
            EXPECT_NEAR(in[idx][0] * scale, img(x, y), 1e-3);
        }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, NonSquareInput) {
    constexpr int W = 16, H = 8;
    cimg_library::CImg<> img(W, H, 1, 1, 2.0f);
    constexpr int N = W * H;
    auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int i = 0; i < N; ++i) {
        in[i][0] = 2.0;
        in[i][1] = 0.0;
    }
    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int i = 0; i < N; ++i) {
        EXPECT_NEAR(in[i][0] * scale, 2.0, 1e-3);
        EXPECT_NEAR(in[i][1] * scale, 0.0, 1e-3);
    }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, NegativeValuesInput) {
    constexpr int W = 8, H = 8;
    cimg_library::CImg<> img(W, H, 1, 1, 0);
    for (int i = 0; i < W * H; ++i) img.data()[i] = -static_cast<float>(i % 10);
    constexpr int N = W * H;
    const auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    const auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int i = 0; i < N; ++i) {
        in[i][0] = img.data()[i];
        in[i][1] = 0.0;
    }
    fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int i = 0; i < N; ++i) {
        EXPECT_NEAR(in[i][0] * scale, img.data()[i], 1e-3);
    }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}

TEST(FFTTest, RandomInput) {
    constexpr int W = 16, H = 16;
    cimg_library::CImg<> img(W, H, 1, 1, 0);
    std::mt19937 gen(42); // fixed seed for reproducibility
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < W * H; ++i) img.data()[i] = dist(gen);
    constexpr int N = W * H;
    const auto in = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    const auto out = static_cast<fftw_complex *>(fftw_malloc(sizeof(fftw_complex) * N));
    for (int i = 0; i < N; ++i) {
        in[i][0] = img.data()[i];
        in[i][1] = 0.0;
    }
    const fftw_plan fwd = fftw_plan_dft_2d(H, W, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_execute(fwd);
    const fftw_plan inv = fftw_plan_dft_2d(H, W, out, in, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(inv);
    constexpr double scale = 1.0 / N;
    for (int i = 0; i < N; ++i) {
        EXPECT_NEAR(in[i][0] * scale, img.data()[i], 1e-3);
    }
    fftw_destroy_plan(fwd);
    fftw_destroy_plan(inv);
    fftw_free(in);
    fftw_free(out);
}
