//
// Created by dibo on 30/09/2025.
//
#include "gtest/gtest.h"
#include "core/mask_utils.h"

TEST(MaskTest, HardLowPassCenter) {
    auto mask = make_circular_mask(5, 5, 2, false, 0);
    EXPECT_FLOAT_EQ(mask(2, 2), 1.0f); // center
    EXPECT_FLOAT_EQ(mask(0, 0), 0.0f); // corner
    EXPECT_FLOAT_EQ(mask(0, 2), 1.0f); // edge
}

TEST(MaskTest, HardHighPassBlocksCenter) {
    auto mask = make_circular_mask(5, 5, 1, true, 0);
    EXPECT_FLOAT_EQ(mask(2, 2), 0.0f); // center blocked
    EXPECT_FLOAT_EQ(mask(0, 2), 1.0f); // edge passes
}

TEST(MaskTest, SoftMaskRamp) {
    auto mask = make_circular_mask(7, 7, 2, false, 1);
    EXPECT_NEAR(mask(3, 3), 1.0f, 1e-5f); // center
    EXPECT_NEAR(mask(3, 0), 0.0f, 1e-5f); // outer edge
}

TEST(MaskTest, OddEvenDimensionsSymmetry) {
    auto mask_odd = make_circular_mask(5, 5, 2, false, 0);
    auto mask_even = make_circular_mask(6, 6, 2, false, 0);
    EXPECT_FLOAT_EQ(mask_odd(2, 2), 1.0f);
    EXPECT_FLOAT_EQ(mask_even(3, 3), 1.0f);
}

TEST(MaskTest, ZeroAndNegativeRadius) {
    auto mask_zero = make_circular_mask(5, 5, 0, false, 0);
    auto mask_neg = make_circular_mask(5, 5, -1, false, 0);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x) {
            EXPECT_FLOAT_EQ(mask_zero(x, y), 0.0f);
            EXPECT_FLOAT_EQ(mask_neg(x, y), 0.0f);
        }
}

TEST(MaskTest, LargeRadiusCoversAll) {
    auto mask = make_circular_mask(5, 5, 10, false, 0);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x)
            EXPECT_FLOAT_EQ(mask(x, y), 1.0f);
}

TEST(MaskTest, LargeSoftnessRamp) {
    auto mask = make_circular_mask(5, 5, 1, false, 5);
    EXPECT_NEAR(mask(2, 2), 1.0f, 1e-5f);
    EXPECT_NEAR(mask(0, 0), 0.0f, 1e-5f);
}

TEST(MaskTest, InversionSoftMask) {
    auto mask = make_circular_mask(5, 5, 2, true, 1);
    EXPECT_NEAR(mask(2, 2), 0.0f, 1e-5f);
    EXPECT_NEAR(mask(0, 2), 0.0f, 1e-5f);
    EXPECT_NEAR(mask(0, 0), 1.0f, 1e-5f);
}

TEST(MaskTest, BoundaryPixelValue) {
    auto mask = make_circular_mask(5, 5, 2, false, 0);
    // Pixel at distance exactly equal to radius
    EXPECT_FLOAT_EQ(mask(4, 2), 1.0f);
}

TEST(MaskTest, NonSquareMask) {
    auto mask = make_circular_mask(3, 5, 1, false, 0);
    EXPECT_FLOAT_EQ(mask(1, 2), 1.0f); // center
    EXPECT_FLOAT_EQ(mask(0, 0), 0.0f); // corner
}
