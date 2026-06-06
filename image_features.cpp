/*
 * File: image_features.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Implements shared content based image retrieval utilities. The baseline
 * feature stores the 7x7 center patch as a 147-value BGR vector. The histogram
 * feature stores a normalized 16x16 r,g chromaticity histogram over the whole
 * image. The multi-histogram feature stores normalized 8x8x8 RGB histograms
 * for the top and bottom halves of the image. The color-texture feature stores
 * a whole-image color histogram and a Sobel magnitude histogram. The sunset
 * feature combines spatial color histograms and normalized scene statistics.
 * The banana feature combines yellow-blob spatial statistics with chromaticity.
 * Distances are hand-written SSD, histogram intersection, and weighted
 * combinations.
 */

#include "image_features.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace fs = std::filesystem;

namespace cbir {

constexpr int rgHistogramBins = 16;
constexpr int rgHistogramLength = rgHistogramBins * rgHistogramBins;
constexpr int rgbHistogramBins = 8;
constexpr int rgbHistogramLength = rgbHistogramBins * rgbHistogramBins * rgbHistogramBins;
constexpr int textureHistogramBins = 32;
constexpr int colorTextureFeatureLength = rgHistogramLength + textureHistogramBins;
constexpr int sunsetHueBins = 18;
constexpr int sunsetSaturationBins = 8;
constexpr int sunsetSkyHistogramLength = sunsetHueBins * sunsetSaturationBins;
constexpr int sunsetStatsLength = 6;
constexpr int sunsetFeatureLength = sunsetSkyHistogramLength + rgHistogramLength + sunsetStatsLength;
constexpr int bananaStatsLength = 8;
constexpr int bananaFeatureLength = rgHistogramLength + bananaStatsLength;

/*
 * Converts a string to lowercase for case-insensitive command and extension
 * comparisons.
 */
static std::string toLower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value;
}

/*
 * Converts grayscale or BGRA input images to BGR so feature extractors can use
 * one pixel format.
 */
static bool makeBGRImage(const cv::Mat &image, cv::Mat &colorImage) {
  if (image.empty()) {
    return false;
  }

  if (image.channels() == 3) {
    colorImage = image;
  } else if (image.channels() == 1) {
    cv::cvtColor(image, colorImage, cv::COLOR_GRAY2BGR);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, colorImage, cv::COLOR_BGRA2BGR);
  } else {
    return false;
  }

  return true;
}

bool isSupportedImageFile(const fs::path &path) {
  const std::string extension = toLower(path.extension().string());
  return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
         extension == ".bmp" || extension == ".tif" || extension == ".tiff";
}

std::vector<fs::path> listImageFiles(const fs::path &directory) {
  std::vector<fs::path> images;

  if (!fs::exists(directory) || !fs::is_directory(directory)) {
    return images;
  }

  for (const fs::directory_entry &entry : fs::recursive_directory_iterator(directory)) {
    if (entry.is_regular_file() && isSupportedImageFile(entry.path())) {
      images.push_back(entry.path());
    }
  }

  std::sort(images.begin(), images.end());
  return images;
}

bool extractBaseline7x7(const cv::Mat &image, std::vector<float> &feature) {
  constexpr int patchSize = 7;

  if (image.empty() || image.rows < patchSize || image.cols < patchSize) {
    return false;
  }

  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage)) {
    return false;
  }

  const int startRow = (colorImage.rows - patchSize) / 2;
  const int startCol = (colorImage.cols - patchSize) / 2;

  feature.clear();
  feature.reserve(patchSize * patchSize * 3);

  for (int row = startRow; row < startRow + patchSize; ++row) {
    for (int col = startCol; col < startCol + patchSize; ++col) {
      const cv::Vec3b pixel = colorImage.at<cv::Vec3b>(row, col);
      feature.push_back(static_cast<float>(pixel[0]));
      feature.push_back(static_cast<float>(pixel[1]));
      feature.push_back(static_cast<float>(pixel[2]));
    }
  }

  return true;
}

bool extractRGChromaticityHistogram(const cv::Mat &image, std::vector<float> &feature) {
  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage)) {
    return false;
  }

  cv::Mat histogram = cv::Mat::zeros(rgHistogramBins, rgHistogramBins, CV_32F);
  int countedPixels = 0;

  for (int row = 0; row < colorImage.rows; ++row) {
    for (int col = 0; col < colorImage.cols; ++col) {
      const cv::Vec3b pixel = colorImage.at<cv::Vec3b>(row, col);
      const float blue = static_cast<float>(pixel[0]);
      const float green = static_cast<float>(pixel[1]);
      const float red = static_cast<float>(pixel[2]);
      const float total = red + green + blue;

      if (total <= 0.0f) {
        continue;
      }

      const float r = red / total;
      const float g = green / total;
      const int rBin = std::min(static_cast<int>(r * rgHistogramBins), rgHistogramBins - 1);
      const int gBin = std::min(static_cast<int>(g * rgHistogramBins), rgHistogramBins - 1);
      histogram.at<float>(rBin, gBin) += 1.0f;
      ++countedPixels;
    }
  }

  if (countedPixels == 0) {
    return false;
  }

  histogram /= static_cast<float>(countedPixels);

  feature.clear();
  feature.reserve(rgHistogramBins * rgHistogramBins);
  for (int rBin = 0; rBin < rgHistogramBins; ++rBin) {
    for (int gBin = 0; gBin < rgHistogramBins; ++gBin) {
      feature.push_back(histogram.at<float>(rBin, gBin));
    }
  }

  return true;
}

/*
 * Appends one normalized RGB histogram for a rectangular image region.
 */
static bool appendRGBHistogramForRegion(const cv::Mat &colorImage,
                                        const cv::Rect &region,
                                        std::vector<float> &feature) {
  int histogramSizes[] = {rgbHistogramBins, rgbHistogramBins, rgbHistogramBins};
  cv::Mat histogram = cv::Mat::zeros(3, histogramSizes, CV_32F);
  int countedPixels = 0;

  for (int row = region.y; row < region.y + region.height; ++row) {
    for (int col = region.x; col < region.x + region.width; ++col) {
      const cv::Vec3b pixel = colorImage.at<cv::Vec3b>(row, col);
      const int bBin = std::min(static_cast<int>(pixel[0] * rgbHistogramBins / 256),
                                rgbHistogramBins - 1);
      const int gBin = std::min(static_cast<int>(pixel[1] * rgbHistogramBins / 256),
                                rgbHistogramBins - 1);
      const int rBin = std::min(static_cast<int>(pixel[2] * rgbHistogramBins / 256),
                                rgbHistogramBins - 1);
      histogram.at<float>(rBin, gBin, bBin) += 1.0f;
      ++countedPixels;
    }
  }

  if (countedPixels == 0) {
    return false;
  }

  histogram /= static_cast<float>(countedPixels);
  for (int rBin = 0; rBin < rgbHistogramBins; ++rBin) {
    for (int gBin = 0; gBin < rgbHistogramBins; ++gBin) {
      for (int bBin = 0; bBin < rgbHistogramBins; ++bBin) {
        feature.push_back(histogram.at<float>(rBin, gBin, bBin));
      }
    }
  }

  return true;
}

bool extractTopBottomRGBHistograms(const cv::Mat &image, std::vector<float> &feature) {
  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage) || colorImage.rows < 2 || colorImage.cols < 1) {
    return false;
  }

  const int topHeight = colorImage.rows / 2;
  const cv::Rect topRegion(0, 0, colorImage.cols, topHeight);
  const cv::Rect bottomRegion(0, topHeight, colorImage.cols, colorImage.rows - topHeight);

  feature.clear();
  feature.reserve(rgbHistogramLength * 2);
  return appendRGBHistogramForRegion(colorImage, topRegion, feature) &&
         appendRGBHistogramForRegion(colorImage, bottomRegion, feature);
}

/*
 * Appends a normalized Sobel gradient-magnitude histogram to a feature vector.
 */
static bool appendSobelMagnitudeHistogram(const cv::Mat &colorImage,
                                          std::vector<float> &feature) {
  cv::Mat grayImage;
  cv::cvtColor(colorImage, grayImage, cv::COLOR_BGR2GRAY);

  cv::Mat grayFloat;
  grayImage.convertTo(grayFloat, CV_32F);

  cv::Mat gradientX;
  cv::Mat gradientY;
  cv::Sobel(grayFloat, gradientX, CV_32F, 1, 0, 3);
  cv::Sobel(grayFloat, gradientY, CV_32F, 0, 1, 3);

  cv::Mat magnitude;
  cv::magnitude(gradientX, gradientY, magnitude);

  double maxMagnitude = 0.0;
  cv::minMaxLoc(magnitude, nullptr, &maxMagnitude);

  std::vector<float> histogram(textureHistogramBins, 0.0f);
  const int pixelCount = magnitude.rows * magnitude.cols;
  if (pixelCount <= 0) {
    return false;
  }

  for (int row = 0; row < magnitude.rows; ++row) {
    for (int col = 0; col < magnitude.cols; ++col) {
      const float value = magnitude.at<float>(row, col);
      int bin = 0;
      if (maxMagnitude > 0.0) {
        bin = std::min(static_cast<int>((value / maxMagnitude) * textureHistogramBins),
                       textureHistogramBins - 1);
      }
      histogram[bin] += 1.0f;
    }
  }

  for (float &binValue : histogram) {
    binValue /= static_cast<float>(pixelCount);
    feature.push_back(binValue);
  }

  return true;
}

bool extractColorTextureHistograms(const cv::Mat &image, std::vector<float> &feature) {
  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage)) {
    return false;
  }

  feature.clear();
  if (!extractRGChromaticityHistogram(colorImage, feature)) {
    return false;
  }

  return appendSobelMagnitudeHistogram(colorImage, feature);
}

/*
 * Appends a normalized hue-saturation histogram for the top half of the image.
 */
static bool appendTopHalfHSVHistogram(const cv::Mat &colorImage, std::vector<float> &feature) {
  const int topHeight = std::max(1, colorImage.rows / 2);
  cv::Mat topHalf = colorImage(cv::Rect(0, 0, colorImage.cols, topHeight));
  cv::Mat hsvImage;
  cv::cvtColor(topHalf, hsvImage, cv::COLOR_BGR2HSV);

  cv::Mat histogram = cv::Mat::zeros(sunsetHueBins, sunsetSaturationBins, CV_32F);
  const int pixelCount = hsvImage.rows * hsvImage.cols;
  if (pixelCount <= 0) {
    return false;
  }

  for (int row = 0; row < hsvImage.rows; ++row) {
    for (int col = 0; col < hsvImage.cols; ++col) {
      const cv::Vec3b pixel = hsvImage.at<cv::Vec3b>(row, col);
      const int hBin = std::min(static_cast<int>(pixel[0] * sunsetHueBins / 180),
                                sunsetHueBins - 1);
      const int sBin = std::min(static_cast<int>(pixel[1] * sunsetSaturationBins / 256),
                                sunsetSaturationBins - 1);
      histogram.at<float>(hBin, sBin) += 1.0f;
    }
  }

  histogram /= static_cast<float>(pixelCount);
  for (int hBin = 0; hBin < sunsetHueBins; ++hBin) {
    for (int sBin = 0; sBin < sunsetSaturationBins; ++sBin) {
      feature.push_back(histogram.at<float>(hBin, sBin));
    }
  }

  return true;
}

/*
 * Appends normalized scalar statistics that are useful for sunset retrieval.
 */
static bool appendSunsetStats(const cv::Mat &colorImage, std::vector<float> &feature) {
  cv::Mat hsvImage;
  cv::cvtColor(colorImage, hsvImage, cv::COLOR_BGR2HSV);

  int warmPixels = 0;
  int highSaturationWarmPixels = 0;
  int lowerDarkPixels = 0;
  double saturationSum = 0.0;
  double valueSum = 0.0;
  double topValueSum = 0.0;
  double bottomValueSum = 0.0;

  const int topHeight = std::max(1, hsvImage.rows / 2);
  const int bottomHeight = hsvImage.rows - topHeight;
  const int pixelCount = hsvImage.rows * hsvImage.cols;
  if (pixelCount <= 0 || bottomHeight <= 0) {
    return false;
  }

  for (int row = 0; row < hsvImage.rows; ++row) {
    for (int col = 0; col < hsvImage.cols; ++col) {
      const cv::Vec3b pixel = hsvImage.at<cv::Vec3b>(row, col);
      const int hue = pixel[0];
      const int saturation = pixel[1];
      const int value = pixel[2];

      const bool warmHue = hue <= 25 || hue >= 165;
      if (warmHue) {
        ++warmPixels;
        if (saturation >= 80) {
          ++highSaturationWarmPixels;
        }
      }
      if (row >= topHeight && value < 80) {
        ++lowerDarkPixels;
      }

      saturationSum += saturation;
      valueSum += value;
      if (row < topHeight) {
        topValueSum += value;
      } else {
        bottomValueSum += value;
      }
    }
  }

  const double topPixels = static_cast<double>(topHeight * hsvImage.cols);
  const double bottomPixels = static_cast<double>(bottomHeight * hsvImage.cols);
  const float warmRatio = static_cast<float>(warmPixels) / static_cast<float>(pixelCount);
  const float saturatedWarmRatio = static_cast<float>(highSaturationWarmPixels) /
                                   static_cast<float>(pixelCount);
  const float averageSaturation = static_cast<float>(saturationSum / (255.0 * pixelCount));
  const float averageValue = static_cast<float>(valueSum / (255.0 * pixelCount));
  const float lowerDarkRatio = static_cast<float>(lowerDarkPixels / bottomPixels);
  const float verticalBrightnessContrast = static_cast<float>(
      std::abs((topValueSum / topPixels) - (bottomValueSum / bottomPixels)) / 255.0);

  feature.push_back(warmRatio);
  feature.push_back(saturatedWarmRatio);
  feature.push_back(averageSaturation);
  feature.push_back(averageValue);
  feature.push_back(lowerDarkRatio);
  feature.push_back(verticalBrightnessContrast);

  return true;
}

bool extractSunsetFeature(const cv::Mat &image, std::vector<float> &feature) {
  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage) || colorImage.rows < 2 || colorImage.cols < 1) {
    return false;
  }

  feature.clear();
  feature.reserve(sunsetFeatureLength);
  if (!appendTopHalfHSVHistogram(colorImage, feature)) {
    return false;
  }

  std::vector<float> colorFeature;
  if (!extractRGChromaticityHistogram(colorImage, colorFeature)) {
    return false;
  }
  feature.insert(feature.end(), colorFeature.begin(), colorFeature.end());

  return appendSunsetStats(colorImage, feature);
}

/*
 * Appends normalized statistics for saturated yellow regions.
 */
static bool appendBananaStats(const cv::Mat &colorImage, std::vector<float> &feature) {
  cv::Mat hsvImage;
  cv::cvtColor(colorImage, hsvImage, cv::COLOR_BGR2HSV);

  cv::Mat yellowMask = cv::Mat::zeros(hsvImage.rows, hsvImage.cols, CV_8U);
  int yellowPixels = 0;
  double xSum = 0.0;
  double ySum = 0.0;
  double x2Sum = 0.0;
  double y2Sum = 0.0;
  double saturationSum = 0.0;
  double valueSum = 0.0;

  for (int row = 0; row < hsvImage.rows; ++row) {
    for (int col = 0; col < hsvImage.cols; ++col) {
      const cv::Vec3b pixel = hsvImage.at<cv::Vec3b>(row, col);
      const int hue = pixel[0];
      const int saturation = pixel[1];
      const int value = pixel[2];

      const bool yellow = hue >= 18 && hue <= 42 && saturation >= 55 && value >= 70;
      if (!yellow) {
        continue;
      }

      yellowMask.at<uchar>(row, col) = 255;
      ++yellowPixels;
      const double normalizedX = col / static_cast<double>(std::max(1, hsvImage.cols - 1));
      const double normalizedY = row / static_cast<double>(std::max(1, hsvImage.rows - 1));
      xSum += normalizedX;
      ySum += normalizedY;
      x2Sum += normalizedX * normalizedX;
      y2Sum += normalizedY * normalizedY;
      saturationSum += saturation;
      valueSum += value;
    }
  }

  const double imageArea = static_cast<double>(hsvImage.rows * hsvImage.cols);
  const double yellowRatio = yellowPixels / imageArea;
  double centerX = 0.5;
  double centerY = 0.5;
  double varianceX = 0.0;
  double varianceY = 0.0;
  double averageSaturation = 0.0;
  double averageValue = 0.0;
  double largestBlobRatio = 0.0;
  double blobAspect = 0.0;

  if (yellowPixels > 0) {
    centerX = xSum / yellowPixels;
    centerY = ySum / yellowPixels;
    varianceX = std::max(0.0, x2Sum / yellowPixels - centerX * centerX);
    varianceY = std::max(0.0, y2Sum / yellowPixels - centerY * centerY);
    averageSaturation = saturationSum / (255.0 * yellowPixels);
    averageValue = valueSum / (255.0 * yellowPixels);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int componentCount = cv::connectedComponentsWithStats(yellowMask,
                                                                labels,
                                                                stats,
                                                                centroids,
                                                                8,
                                                                CV_32S);
    int largestArea = 0;
    int largestWidth = 0;
    int largestHeight = 0;
    for (int component = 1; component < componentCount; ++component) {
      const int area = stats.at<int>(component, cv::CC_STAT_AREA);
      if (area > largestArea) {
        largestArea = area;
        largestWidth = stats.at<int>(component, cv::CC_STAT_WIDTH);
        largestHeight = stats.at<int>(component, cv::CC_STAT_HEIGHT);
      }
    }
    largestBlobRatio = largestArea / imageArea;
    if (largestHeight > 0) {
      blobAspect = std::min(largestWidth / static_cast<double>(largestHeight),
                            largestHeight / static_cast<double>(largestWidth));
    }
  }

  feature.push_back(static_cast<float>(yellowRatio));
  feature.push_back(static_cast<float>(largestBlobRatio));
  feature.push_back(static_cast<float>(centerX));
  feature.push_back(static_cast<float>(centerY));
  feature.push_back(static_cast<float>(varianceX));
  feature.push_back(static_cast<float>(varianceY));
  feature.push_back(static_cast<float>(averageSaturation));
  feature.push_back(static_cast<float>(averageValue * (1.0 - blobAspect)));

  return true;
}

bool extractBananaFeature(const cv::Mat &image, std::vector<float> &feature) {
  cv::Mat colorImage;
  if (!makeBGRImage(image, colorImage)) {
    return false;
  }

  feature.clear();
  feature.reserve(bananaFeatureLength);

  std::vector<float> colorFeature;
  if (!extractRGChromaticityHistogram(colorImage, colorFeature)) {
    return false;
  }
  feature.insert(feature.end(), colorFeature.begin(), colorFeature.end());

  return appendBananaStats(colorImage, feature);
}

bool computeImageFeature(const fs::path &imagePath,
                         const std::string &featureType,
                         std::vector<float> &feature,
                         std::string &errorMessage) {
  if (!isSupportedFeatureType(featureType)) {
    errorMessage = "unsupported feature type: " + featureType;
    return false;
  }

  const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_UNCHANGED);
  if (image.empty()) {
    errorMessage = "unable to read image: " + imagePath.string();
    return false;
  }

  const std::string normalizedFeatureType = toLower(featureType);
  bool success = false;
  if (normalizedFeatureType == "baseline") {
    success = extractBaseline7x7(image, feature);
  } else if (normalizedFeatureType == "histogram" ||
             normalizedFeatureType == "rg" ||
             normalizedFeatureType == "rgchromaticity") {
    success = extractRGChromaticityHistogram(image, feature);
  } else if (normalizedFeatureType == "multihistogram" ||
             normalizedFeatureType == "multi" ||
             normalizedFeatureType == "topbottom") {
    success = extractTopBottomRGBHistograms(image, feature);
  } else if (normalizedFeatureType == "texturecolor" ||
             normalizedFeatureType == "colortexture") {
    success = extractColorTextureHistograms(image, feature);
  } else if (normalizedFeatureType == "sunset") {
    success = extractSunsetFeature(image, feature);
  } else if (normalizedFeatureType == "banana") {
    success = extractBananaFeature(image, feature);
  }

  if (!success) {
    errorMessage = "unable to compute " + featureType + " feature: " + imagePath.string();
    return false;
  }

  return true;
}

double sumSquaredDifference(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }

  double distance = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    distance += diff * diff;
  }

  return distance;
}

double histogramIntersectionDistance(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }

  double sumA = 0.0;
  double sumB = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sumA += static_cast<double>(a[i]);
    sumB += static_cast<double>(b[i]);
  }

  if (sumA <= 0.0 || sumB <= 0.0) {
    return INFINITY;
  }

  double intersection = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double normalizedA = static_cast<double>(a[i]) / sumA;
    const double normalizedB = static_cast<double>(b[i]) / sumB;
    intersection += std::min(normalizedA, normalizedB);
  }

  const double distance = 1.0 - intersection;
  return std::max(0.0, distance);
}

/*
 * Computes histogram intersection distance for a slice of two feature vectors.
 */
static double histogramIntersectionDistanceRange(const std::vector<float> &a,
                                                 const std::vector<float> &b,
                                                 size_t start,
                                                 size_t length) {
  double sumA = 0.0;
  double sumB = 0.0;
  for (size_t i = start; i < start + length; ++i) {
    sumA += static_cast<double>(a[i]);
    sumB += static_cast<double>(b[i]);
  }

  if (sumA <= 0.0 || sumB <= 0.0) {
    return INFINITY;
  }

  double intersection = 0.0;
  for (size_t i = start; i < start + length; ++i) {
    const double normalizedA = static_cast<double>(a[i]) / sumA;
    const double normalizedB = static_cast<double>(b[i]) / sumB;
    intersection += std::min(normalizedA, normalizedB);
  }

  return std::max(0.0, 1.0 - intersection);
}

double topBottomHistogramIntersectionDistance(const std::vector<float> &a,
                                              const std::vector<float> &b) {
  if (a.size() != b.size() || a.size() != rgbHistogramLength * 2) {
    return INFINITY;
  }

  const double topDistance = histogramIntersectionDistanceRange(a, b, 0, rgbHistogramLength);
  const double bottomDistance = histogramIntersectionDistanceRange(a,
                                                                   b,
                                                                   rgbHistogramLength,
                                                                   rgbHistogramLength);
  return 0.5 * topDistance + 0.5 * bottomDistance;
}

double colorTextureHistogramIntersectionDistance(const std::vector<float> &a,
                                                 const std::vector<float> &b) {
  if (a.size() != b.size() || a.size() != colorTextureFeatureLength) {
    return INFINITY;
  }

  const double colorDistance = histogramIntersectionDistanceRange(a, b, 0, rgHistogramLength);
  const double textureDistance = histogramIntersectionDistanceRange(a,
                                                                    b,
                                                                    rgHistogramLength,
                                                                    textureHistogramBins);
  return 0.5 * colorDistance + 0.5 * textureDistance;
}

/*
 * Computes average absolute difference for a slice of feature vectors.
 */
static double averageAbsoluteDistanceRange(const std::vector<float> &a,
                                           const std::vector<float> &b,
                                           size_t start,
                                           size_t length) {
  double distance = 0.0;
  for (size_t i = start; i < start + length; ++i) {
    distance += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
  }
  return distance / static_cast<double>(length);
}

double sunsetDistance(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.size() != sunsetFeatureLength) {
    return INFINITY;
  }

  const size_t skyStart = 0;
  const size_t colorStart = sunsetSkyHistogramLength;
  const size_t statsStart = sunsetSkyHistogramLength + rgHistogramLength;

  const double skyDistance = histogramIntersectionDistanceRange(a,
                                                                b,
                                                                skyStart,
                                                                sunsetSkyHistogramLength);
  const double colorDistance = histogramIntersectionDistanceRange(a,
                                                                  b,
                                                                  colorStart,
                                                                  rgHistogramLength);
  const double statsDistance = averageAbsoluteDistanceRange(a, b, statsStart, sunsetStatsLength);

  return 0.25 * skyDistance + 0.05 * colorDistance + 0.70 * statsDistance;
}

double bananaDistance(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size() || a.size() != bananaFeatureLength) {
    return INFINITY;
  }

  const size_t colorStart = 0;
  const size_t statsStart = rgHistogramLength;
  const double colorDistance = histogramIntersectionDistanceRange(a,
                                                                  b,
                                                                  colorStart,
                                                                  rgHistogramLength);
  const double statsDistance = averageAbsoluteDistanceRange(a,
                                                            b,
                                                            statsStart,
                                                            bananaStatsLength);

  const double targetYellowRatio = a[statsStart];
  const double candidateYellowRatio = b[statsStart];
  const double missingYellowPenalty = targetYellowRatio > 0.02 && candidateYellowRatio < 0.01
                                          ? 0.35
                                          : 0.0;

  return missingYellowPenalty + 0.25 * colorDistance + 0.75 * statsDistance;
}

double computeFeatureDistance(const std::vector<float> &a,
                              const std::vector<float> &b,
                              const std::string &distanceMetric) {
  const std::string normalizedDistanceMetric = toLower(distanceMetric);
  if (normalizedDistanceMetric == "ssd") {
    return sumSquaredDifference(a, b);
  }
  if (normalizedDistanceMetric == "histint" ||
      normalizedDistanceMetric == "histogram_intersection") {
    return histogramIntersectionDistance(a, b);
  }
  if (normalizedDistanceMetric == "multihistint" ||
      normalizedDistanceMetric == "topbottom_histint") {
    return topBottomHistogramIntersectionDistance(a, b);
  }
  if (normalizedDistanceMetric == "texturecolor" ||
      normalizedDistanceMetric == "colortexture" ||
      normalizedDistanceMetric == "texturecolor_histint") {
    return colorTextureHistogramIntersectionDistance(a, b);
  }
  if (normalizedDistanceMetric == "sunset") {
    return sunsetDistance(a, b);
  }
  if (normalizedDistanceMetric == "banana") {
    return bananaDistance(a, b);
  }
  return INFINITY;
}

bool isSupportedFeatureType(const std::string &featureType) {
  const std::string normalizedFeatureType = toLower(featureType);
  return normalizedFeatureType == "baseline" ||
         normalizedFeatureType == "histogram" ||
         normalizedFeatureType == "rg" ||
         normalizedFeatureType == "rgchromaticity" ||
         normalizedFeatureType == "multihistogram" ||
         normalizedFeatureType == "multi" ||
         normalizedFeatureType == "topbottom" ||
         normalizedFeatureType == "texturecolor" ||
         normalizedFeatureType == "colortexture" ||
         normalizedFeatureType == "sunset" ||
         normalizedFeatureType == "banana";
}

bool isSupportedDistanceMetric(const std::string &distanceMetric) {
  const std::string normalizedDistanceMetric = toLower(distanceMetric);
  return normalizedDistanceMetric == "ssd" ||
         normalizedDistanceMetric == "histint" ||
         normalizedDistanceMetric == "histogram_intersection" ||
         normalizedDistanceMetric == "multihistint" ||
         normalizedDistanceMetric == "topbottom_histint" ||
         normalizedDistanceMetric == "texturecolor" ||
         normalizedDistanceMetric == "colortexture" ||
         normalizedDistanceMetric == "texturecolor_histint" ||
         normalizedDistanceMetric == "sunset" ||
         normalizedDistanceMetric == "banana";
}

} // namespace cbir
