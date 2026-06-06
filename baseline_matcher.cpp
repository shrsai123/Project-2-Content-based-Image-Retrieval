/*
 * File: baseline_matcher.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Command-line content based image retrieval program. It extracts the target
 * feature, computes features for every image in the database directory, sorts
 * by the selected distance metric, and prints the top N matches in ascending
 * distance order.
 */

#include "image_features.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * Stores one database image and its distance from the target image.
 */
struct Match {
  fs::path filename;
  double distance;
};

/*
 * Prints command-line usage for the direct image matcher.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <target_image> <image_database_dir> <feature_type> <distance_metric> <N>\n"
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
 * Computes distances from the target feature to each valid database image.
 */
static std::vector<Match> computeMatches(const std::vector<float> &targetFeature,
                                         const fs::path &databaseDirectory,
                                         const std::string &featureType,
                                         const std::string &distanceMetric) {
  std::vector<Match> matches;
  const std::vector<fs::path> imageFiles = cbir::listImageFiles(databaseDirectory);

  for (const fs::path &imageFile : imageFiles) {
    std::vector<float> databaseFeature;
    std::string errorMessage;
    if (!cbir::computeImageFeature(imageFile, featureType, databaseFeature, errorMessage)) {
      std::cerr << "Warning: " << errorMessage << "\n";
      continue;
    }

    matches.push_back({imageFile,
                       cbir::computeFeatureDistance(targetFeature,
                                                    databaseFeature,
                                                    distanceMetric)});
  }

  std::sort(matches.begin(), matches.end(), [](const Match &lhs, const Match &rhs) {
    if (lhs.distance != rhs.distance) {
      return lhs.distance < rhs.distance;
    }
    return lhs.filename.string() < rhs.filename.string();
  });

  return matches;
}

/*
 * Runs the direct CBIR pipeline.
 */
int main(int argc, char *argv[]) {
  if (argc != 6) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path targetImage = argv[1];
  const fs::path databaseDirectory = argv[2];
  const std::string featureType = argv[3];
  const std::string distanceMetric = argv[4];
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

  std::vector<Match> matches = computeMatches(targetFeature,
                                              databaseDirectory,
                                              featureType,
                                              distanceMetric);
  if (matches.empty()) {
    std::cerr << "Error: no readable database images found in " << databaseDirectory << "\n";
    return 1;
  }

  const int outputCount = std::min(requestedMatches, static_cast<int>(matches.size()));
  for (int i = 0; i < outputCount; ++i) {
    std::cout << matches[i].filename.string() << " "
              << std::fixed << std::setprecision(4) << matches[i].distance << "\n";
  }

  return 0;
}
