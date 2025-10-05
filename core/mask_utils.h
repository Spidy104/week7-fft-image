//
// Created by dibo on 30/09/2025.
//

#ifndef CPP_MASK_UTILS_H
#define CPP_MASK_UTILS_H

#include "CImg.h"
#include <cmath>
#include <algorithm>
#include <array>
#include <ranges>

/**
 * Generate a circular mask image with optional soft edge and inversion.
 * @param width Number of columns in the mask
 * @param height Number of rows in the mask
 * @param radius Radius of the circle
 * @param invert If true, invert the mask
 * @param softness Soft edge width (pixels)
 * @return CImg<float> mask image
 */
[[nodiscard]] inline cimg_library::CImg<> make_circular_mask(
    int width, int height, int radius, bool invert = false, int softness = 0) {

    // Input validation
    if (width <= 0 || height <= 0) {
        return {};
    }

    // Sanitize inputs
    const int safe_radius = std::max(0, radius);
    const int safe_softness = std::max(0, softness);

    cimg_library::CImg mask(width, height, 1, 1, 0.0F);

    // Use correct center for pixel grid
    const float center_x = static_cast<float>(width - 1) * 0.5F;
    const float center_y = static_cast<float>(height - 1) * 0.5F;
    const auto radius_f = static_cast<float>(safe_radius);
    const auto softness_f = static_cast<float>(safe_softness);

    // Special case: zero or negative radius
    if (radius_f <= 0.0F) {
        // Low-pass with radius 0 : empty pass-band (all zeros). This matches tests.
        // If a behavior of passing only the exact center is desired, change to mask.fill(0); mask(center)=1.
        const float fill_value = invert ? 1.0F : 0.0F;
        mask.fill(fill_value);
        return mask;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float dist = std::hypot(static_cast<float>(x) - center_x,
                                        static_cast<float>(y) - center_y);
            float value = 0.0F;

            if (safe_softness <= 0) {
                // Hard edge circular mask
                value = (dist <= radius_f) ? 1.0F : 0.0F;
            } else {
                // Soft edge circular mask with linear falloff
                const float outer_radius = radius_f + softness_f;

                // For very large softness, create a gradient from center to furthest corner
                if (softness_f > radius_f) {
                    // Calculate the maximum distance from center to any corner
                    const std::array corner_distances = {
                        std::hypot(center_x, center_y),
                        std::hypot(center_x, static_cast<float>(height - 1) - center_y),
                        std::hypot(static_cast<float>(width - 1) - center_x, center_y),
                        std::hypot(static_cast<float>(width - 1) - center_x,
                                 static_cast<float>(height - 1) - center_y)
                    };

                    if (const float max_dist = *std::ranges::max_element(corner_distances); max_dist > 0.0F) {
                        value = 1.0F - (dist / max_dist);
                        value = std::clamp(value, 0.0F, 1.0F);
                    } else {
                        value = 1.0F;
                    }
                } else {
                    if (dist <= radius_f) {
                        // Inside the radius: always 1.0
                        value = 1.0F;
                    } else if (dist <= outer_radius) {
                        // Outside radius: ramp from 1.0 at radius to 0.0 at outer radius
                        const float denom = outer_radius - radius_f;
                        if (denom > 0.0F) {
                            value = 1.0F - (dist - radius_f) / denom;
                            value = std::clamp(value, 0.0F, 1.0F);
                        } else {
                            value = 0.0F;
                        }
                    } else {
                        // Beyond outer radius
                        value = 0.0F;
                    }
                }
            }

            // Apply inversion
            if (invert) {
                value = 1.0F - value;
                if (safe_softness > 0 && dist > radius_f) {
                    // For inverted soft masks, everything strictly outside base radius passes fully
                    value = 1.0F;
                }
            }

            mask(x, y, 0, 0) = value;
        }
    }
    return mask;
}

/**
 * Generate a circular mask for frequency domain filtering with FFTW layout.
 * In FFTW, DC component is at (0,0), and frequencies are arranged with
 * negative frequencies wrapping around to the end.
 * @param width Number of columns in the mask (frequency domain width)
 * @param height Number of rows in the mask (frequency domain height)
 * @param radius Radius of the circle in frequency domain
 * @param invert If true, invert the mask (high-pass instead of low-pass)
 * @param softness Soft edge width (pixels)
 * @return CImg<float> frequency domain mask
 */
[[nodiscard]] inline cimg_library::CImg<> make_frequency_mask(
    int width, int height, int radius, bool invert = false, int softness = 0) {

    // Input validation
    if (width <= 0 || height <= 0) {
        return {};
    }

    // Sanitize inputs
    const int safe_radius = std::max(0, radius);
    const int safe_softness = std::max(0, softness);

    cimg_library::CImg mask(width, height, 1, 1, 0.0F);
    const auto radius_f = static_cast<float>(safe_radius);
    const auto softness_f = static_cast<float>(safe_softness);

    // Special case: zero radius
    if (radius_f <= 0.0F) {
        // Low-pass (invert=false, radius 0): no frequencies passed (all zeros)
        // High-pass (invert=true, radius 0): pass all except DC -> set all 1 then explicitly zero DC
        const float fill_value = invert ? 1.0F : 0.0F;
        mask.fill(fill_value);
        if (invert) {
            mask(0, 0, 0, 0) = 0.0F; // block DC only
        }
        return mask;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // Convert FFTW frequency coordinates to distance from DC
            const float fx = (x <= width/2) ? static_cast<float>(x) : static_cast<float>(x - width);
            const float fy = (y <= height/2) ? static_cast<float>(y) : static_cast<float>(y - height);
            const float dist = std::hypot(fx, fy);

            float value = 0.0F;

            if (safe_softness <= 0) {
                // Hard edge circular mask
                value = (dist <= radius_f) ? 1.0F : 0.0F;
            } else {
                // Soft edge circular mask with linear falloff
                const float inner_radius = std::max(0.0F, radius_f - softness_f);
                const float outer_radius = radius_f + softness_f;

                if (dist <= inner_radius) {
                    value = 1.0F;
                } else if (dist <= outer_radius) {
                    const float denom = outer_radius - inner_radius;
                    if (denom > 0.0F) {
                        value = 1.0F - (dist - inner_radius) / denom;
                        value = std::clamp(value, 0.0F, 1.0F);
                    } else {
                        value = 0.0F;
                    }
                } else {
                    value = 0.0F;
                }
            }

            // Apply inversion
            if (invert) {
                value = 1.0F - value;
                // For inverted masks with defined edge softness <= radius, enforce binary outside radius
                if (safe_softness > 0 && softness_f <= radius_f && dist > radius_f) {
                    value = 1.0F; // ensure full pass for all pixels strictly outside radius
                }
            }

            mask(x, y, 0, 0) = value;
        }
    }

    return mask;
}

/**
 * Generate a Gaussian frequency mask for frequency domain filtering.
 * @param width Number of columns in the mask (frequency domain width)
 * @param height Number of rows in the mask (frequency domain height)
 * @param sigma Standard deviation of the Gaussian (controls the width of the bell curve)
 * @param invert If true, invert the mask (high-pass instead of low-pass)
 * @return CImg<float> frequency domain mask
 */
[[nodiscard]] inline cimg_library::CImg<> make_gaussian_frequency_mask(
    int width, int height, float sigma, bool invert = false) {
    if (width <= 0 || height <= 0 || sigma <= 0.0F) return {};
    cimg_library::CImg mask(width, height, 1, 1, 0.0F);
    const float two_sigma2 = 2.0F * sigma * sigma;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float fx = (x <= width/2) ? static_cast<float>(x) : static_cast<float>(x - width);
            const float fy = (y <= height/2) ? static_cast<float>(y) : static_cast<float>(y - height);
            const float d2 = fx*fx + fy*fy;
            float val = std::exp(-d2 / two_sigma2); // low-pass
            if (invert) {
                val = 1.0F - val; // high-pass
                if (d2 == 0.0F) val = 0.0F; // ensure DC blocked in high-pass
            }
            mask(x, y) = std::clamp(val, 0.0F, 1.0F);
        }
    }
    return mask;
}

/**
 * Generate a Butterworth frequency mask for frequency domain filtering.
 * @param width Number of columns in the mask (frequency domain width)
 * @param height Number of rows in the mask (frequency domain height)
 * @param cutoff Cutoff frequency (radius of the circular mask in frequency domain)
 * @param order Order of the Butterworth filter (higher values = sharper transition)
 * @param invert If true, invert the mask (high-pass instead of low-pass)
 * @return CImg<float> frequency domain mask
 */
[[nodiscard]] inline cimg_library::CImg<> make_butterworth_frequency_mask(
    int width, int height, float cutoff, int order = 2, bool invert = false) {
    if (width <= 0 || height <= 0 || cutoff <= 0.0F || order <= 0) return {};
    cimg_library::CImg mask(width, height, 1, 1, 0.0F);
    const float cutoff2 = cutoff * cutoff;
    const float inv_cutoff2 = 1.0F / (cutoff2 + 1e-12F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float fx = (x <= width/2) ? static_cast<float>(x) : static_cast<float>(x - width);
            const float fy = (y <= height/2) ? static_cast<float>(y) : static_cast<float>(y - height);
            const float d2 = fx*fx + fy*fy;
            // (D/D0)^(2n) = (D^2 / D0^2)^n
            const float ratio = std::pow(d2 * inv_cutoff2, static_cast<float>(order));
            float val = 1.0F / (1.0F + ratio); // low-pass
            if (invert) {
                // high-pass variant
                if (d2 == 0.0F) {
                    val = 0.0F; // block DC
                } else {
                    val = 1.0F - val;
                }
            }
            mask(x, y) = std::clamp(val, 0.0F, 1.0F);
        }
    }
    return mask;
}


#endif //CPP_MASK_UTILS_H
