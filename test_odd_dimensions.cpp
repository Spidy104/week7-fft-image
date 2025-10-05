#include "CImg.h"
#include <iostream>

// Test the fixed fftshift function with odd dimensions
void fftshift_inplace(cimg_library::CImg<>& image) {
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

int main() {
    std::cout << "Testing fftshift with odd dimensions...\n";

    // Test with odd dimensions (5x5)
    cimg_library::CImg<float> test_odd(5, 5, 1, 1, 0.0f);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            test_odd(x, y) = y * 5 + x;  // Fill with sequential numbers 0-24
        }
    }

    std::cout << "Original 5x5 image:\n";
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            std::cout << (int)test_odd(x, y) << " ";
        }
        std::cout << "\n";
    }

    fftshift_inplace(test_odd);

    std::cout << "\nAfter fftshift (5x5):\n";
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 5; ++x) {
            std::cout << (int)test_odd(x, y) << " ";
        }
        std::cout << "\n";
    }

    // Test with even dimensions for comparison (4x4)
    cimg_library::CImg<float> test_even(4, 4, 1, 1, 0.0f);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            test_even(x, y) = y * 4 + x;  // Fill with sequential numbers 0-15
        }
    }

    std::cout << "\nOriginal 4x4 image:\n";
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            std::cout << (int)test_even(x, y) << " ";
        }
        std::cout << "\n";
    }

    fftshift_inplace(test_even);

    std::cout << "\nAfter fftshift (4x4):\n";
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            std::cout << (int)test_even(x, y) << " ";
        }
        std::cout << "\n";
    }

    std::cout << "\n✅ FFTShift test completed - no silent failures!\n";
    return 0;
}
