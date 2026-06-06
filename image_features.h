/*
 * File: image_features.h
 * Author: Shreyas Raman
 *
 * Summary:
 * Declares reusable feature extraction and distance utilities for the content
 * based image retrieval programs. Supported features include the required 7x7
 * baseline patch, a whole-image r,g chromaticity histogram, a two-region RGB
 * multi-histogram, a combined color plus texture histogram, and custom
 * sunset/banana descriptors.
 */

#ifndef IMAGE_FEATURES_H
#define IMAGE_FEATURES_H

#include <filesystem>
#include <string>
#include <vector>

#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

namespace cbir {

/*
 * Returns true when path has an image extension supported by this project.
 */
bool isSupportedImageFile(const std::filesystem::path &path);

/*
 * Recursively collects supported image files from directory in sorted order.
 */
std::vector<std::filesystem::path> listImageFiles(const std::filesystem::path &directory);

/*
 * Extracts the baseline 7x7 center-square feature from a BGR image.
 */
bool extractBaseline7x7(const cv::Mat &image, std::vector<float> &feature);

/*
 * Extracts a normalized 16x16 r,g chromaticity histogram from the whole image.
 */
bool extractRGChromaticityHistogram(const cv::Mat &image, std::vector<float> &feature);

/*
 * Extracts normalized 8x8x8 RGB histograms for the top and bottom image halves.
 */
bool extractTopBottomRGBHistograms(const cv::Mat &image, std::vector<float> &feature);

/*
 * Extracts a whole-image color histogram plus a Sobel magnitude texture histogram.
 */
bool extractColorTextureHistograms(const cv::Mat &image, std::vector<float> &feature);

/*
 * Extracts a custom feature for sunset-like images.
 */
bool extractSunsetFeature(const cv::Mat &image, std::vector<float> &feature);

/*
 * Extracts a custom feature for banana-like yellow object images.
 */
bool extractBananaFeature(const cv::Mat &image, std::vector<float> &feature);

/*
 * Loads an image and computes the selected feature vector.
 */
bool computeImageFeature(const std::filesystem::path &imagePath,
                         const std::string &featureType,
                         std::vector<float> &feature,
                         std::string &errorMessage);

/*
 * Computes hand-written sum of squared differences between two feature vectors.
 */
double sumSquaredDifference(const std::vector<float> &a, const std::vector<float> &b);

/*
 * Computes histogram intersection as a distance, where 0 means identical.
 */
double histogramIntersectionDistance(const std::vector<float> &a, const std::vector<float> &b);

/*
 * Computes the equal-weighted average of top and bottom histogram distances.
 */
double topBottomHistogramIntersectionDistance(const std::vector<float> &a,
                                              const std::vector<float> &b);

/*
 * Computes the equal-weighted average of color and texture histogram distances.
 */
double colorTextureHistogramIntersectionDistance(const std::vector<float> &a,
                                                 const std::vector<float> &b);

/*
 * Computes a custom weighted sunset distance.
 */
double sunsetDistance(const std::vector<float> &a, const std::vector<float> &b);

/*
 * Computes a custom weighted banana/yellow-blob distance.
 */
double bananaDistance(const std::vector<float> &a, const std::vector<float> &b);

/*
 * Computes the selected distance metric between two feature vectors.
 */
double computeFeatureDistance(const std::vector<float> &a,
                              const std::vector<float> &b,
                              const std::string &distanceMetric);

/*
 * Validates the feature type requested on the command line.
 */
bool isSupportedFeatureType(const std::string &featureType);

/*
 * Validates the distance metric requested on the command line.
 */
bool isSupportedDistanceMetric(const std::string &distanceMetric);

} // namespace cbir

#endif
