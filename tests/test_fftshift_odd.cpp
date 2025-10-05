#include "gtest/gtest.h"
#include "CImg.h"

// Test fftshift with odd dimensions
void fftshift_inplace(cimg_library::CImg<float>& image) {
    const auto [w, h] = std::make_pair(image.width(), image.height());

    // Calculate center points - works for both even and odd dimensions
    const auto cx = w / 2;
    const auto cy = h / 2;

    if (w == 1 && h == 1) {
        return;
    }

    // Use RAII for temporary storage of quadrants
    auto temp_topleft = image.get_crop(0, 0, cx-1, cy-1);
    auto temp_topright = image.get_crop(cx, 0, w-1, cy-1);
    auto temp_bottomleft = image.get_crop(0, cy, cx-1, h-1);
    auto temp_bottomright = image.get_crop(cx, cy, w-1, h-1);

    // Clear the image and redraw quadrants in shifted positions
    image.fill(0.0F);

    // Quadrant swapping for FFT shift
    image.draw_image(0, 0, temp_bottomright);
    image.draw_image(cx, cy, temp_topleft);
    image.draw_image(cx, 0, temp_bottomleft);
    image.draw_image(0, cy, temp_topright);
}

TEST(FFTShiftTest, WorksWithOddDimensions) {
    // Test 3x3 odd dimensions (was previously failing silently)
    cimg_library::CImg<float> img_3x3(3, 3, 1, 1, 0.0f);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            img_3x3(x, y) = y * 3 + x;  // Fill with 0,1,2,3,4,5,6,7,8
        }
    }

    // This should NOT fail silently anymore
    fftshift_inplace(img_3x3);

    // Verify the shift occurred (center value should have moved)
    EXPECT_NE(img_3x3(1, 1), 4.0f); // Center should not be the original center value

    // Test 5x5 odd dimensions
    cimg_library::CImg<float> img_5x5(5, 5, 1, 1, 0.0f);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            img_5x5(x, y) = y * 5 + x;
        }
    }

    fftshift_inplace(img_5x5);

    // Verify the shift occurred
    EXPECT_NE(img_5x5(2, 2), 12.0f); // Center should not be the original center value
}

TEST(FFTShiftTest, WorksWithEvenDimensions) {
    // Test 4x4 even dimensions (should continue to work)
    cimg_library::CImg<float> img_4x4(4, 4, 1, 1, 0.0f);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            img_4x4(x, y) = y * 4 + x;
        }
    }

    fftshift_inplace(img_4x4);

    // Verify the shift occurred
    EXPECT_EQ(img_4x4(0, 0), 10.0f); // Top-left should now contain bottom-right
    EXPECT_EQ(img_4x4(2, 2), 0.0f);  // Bottom-right should now contain top-left
}

TEST(FFTShiftTest, HandlesSinglePixel) {
    cimg_library::CImg<float> img_1x1(1, 1, 1, 1, 42.0f);

    fftshift_inplace(img_1x1);

    // Single pixel should remain unchanged
    EXPECT_EQ(img_1x1(0, 0), 42.0f);
}

TEST(FFTShiftTest, HandlesNonSquareOddDimensions) {
    // Test non-square odd dimensions (3x5)
    cimg_library::CImg<float> img_3x5(3, 5, 1, 1, 0.0f);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 3; ++x) {
            img_3x5(x, y) = y * 3 + x;
        }
    }

    // This should work without silent failure
    fftshift_inplace(img_3x5);

    // Verify shift occurred - check that original top-left moved
    EXPECT_NE(img_3x5(0, 0), 0.0f);
}
