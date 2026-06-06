/*
 * File: feature_search.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Searches an offline CSV feature database for the images closest to a target
 * image. The target feature is computed at query time, stored database features
 * are loaded from CSV, and results are sorted by the selected distance metric.
 */

#include "csv_util.h"
#include "image_features.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * Stores one CSV feature row and its distance from the target image.
 */
struct Match {
  std::string filename;
  double distance;
};

/*
 * Prints command-line usage for the CSV-backed search program.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <target_image> <feature_type> <distance_metric> <feature_csv> <N>\n"
            << "Supported feature_type: baseline, histogram, multihistogram, texturecolor, sunset, banana\n"
            << "Supported distance_metric: ssd, histint, multihistint, texturecolor, sunset, banana\n";
}

/*
 * Parses a positive integer from text.
 */
static bool parsePositiveInt(const std::string &text, int &value) {
  try {
    size_t used = 0;
    value = std::stoi(text, &used);
    return used == text.size() && value > 0;
  } catch (...) {
    return false;
  }
}

/*
 * Copies a string into a mutable char vector for the CSV helper API.
 */
static std::vector<char> makeMutableCString(const std::string &text) {
  std::vector<char> buffer(text.begin(), text.end());
  buffer.push_back('\0');
  return buffer;
}

/*
 * Frees filename buffers allocated by read_image_data_csv.
 */
static void releaseCsvFilenames(std::vector<char *> &filenames) {
  for (char *filename : filenames) {
    delete[] filename;
  }
  filenames.clear();
}

/*
 * Runs the CSV-backed feature search pipeline.
 */
int main(int argc, char *argv[]) {
  if (argc != 6) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path targetImage = argv[1];
  const std::string featureType = argv[2];
  const std::string distanceMetric = argv[3];
  const std::string csvFilename = argv[4];
  int requestedMatches = 0;

  if (!cbir::isSupportedFeatureType(featureType) ||
      !cbir::isSupportedDistanceMetric(distanceMetric) ||
      !parsePositiveInt(argv[5], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }

  std::vector<float> targetFeature;
  std::string errorMessage;
  if (!cbir::computeImageFeature(targetImage, featureType, targetFeature, errorMessage)) {
    std::cerr << "Error: " << errorMessage << "\n";
    return 1;
  }

  std::vector<char *> filenames;
  std::vector<std::vector<float>> data;
  std::vector<char> csvBuffer = makeMutableCString(csvFilename);
  if (read_image_data_csv(csvBuffer.data(), filenames, data, 0) != 0) {
    releaseCsvFilenames(filenames);
    return 1;
  }

  std::vector<Match> matches;
  for (size_t i = 0; i < filenames.size() && i < data.size(); ++i) {
    matches.push_back({filenames[i],
                       cbir::computeFeatureDistance(targetFeature,
                                                    data[i],
                                                    distanceMetric)});
  }

  std::sort(matches.begin(), matches.end(), [](const Match &lhs, const Match &rhs) {
    if (lhs.distance != rhs.distance) {
      return lhs.distance < rhs.distance;
    }
    return lhs.filename < rhs.filename;
  });

  const int outputCount = std::min(requestedMatches, static_cast<int>(matches.size()));
  for (int i = 0; i < outputCount; ++i) {
    std::cout << matches[i].filename << " "
              << std::fixed << std::setprecision(4) << matches[i].distance << "\n";
  }

  releaseCsvFilenames(filenames);
  return 0;
}
