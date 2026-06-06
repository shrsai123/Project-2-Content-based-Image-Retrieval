/*
 * File: feature_index.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Builds an offline CSV feature database for image retrieval. Each supported
 * image in the input directory is loaded, converted to the selected feature
 * vector, and written with its filename to the output CSV file.
 */

#include "csv_util.h"
#include "image_features.h"

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * Prints command-line usage for the feature indexing program.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <image_database_dir> <feature_type> <output_csv>\n"
            << "Supported feature_type: baseline, histogram, multihistogram, texturecolor, sunset, banana\n";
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
 * Writes all readable image features from the database directory to a CSV file.
 */
int main(int argc, char *argv[]) {
  if (argc != 4 || !cbir::isSupportedFeatureType(argv[2])) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path databaseDirectory = argv[1];
  const std::string featureType = argv[2];
  const std::string csvFilename = argv[3];
  const std::vector<fs::path> imageFiles = cbir::listImageFiles(databaseDirectory);

  if (imageFiles.empty()) {
    std::cerr << "Error: no readable image files found in " << databaseDirectory << "\n";
    return 1;
  }

  int writtenCount = 0;
  for (const fs::path &imageFile : imageFiles) {
    std::vector<float> feature;
    std::string errorMessage;
    if (!cbir::computeImageFeature(imageFile, featureType, feature, errorMessage)) {
      std::cerr << "Warning: " << errorMessage << "\n";
      continue;
    }

    std::vector<char> csvBuffer = makeMutableCString(csvFilename);
    std::vector<char> imageBuffer = makeMutableCString(imageFile.string());
    append_image_data_csv(csvBuffer.data(), imageBuffer.data(), feature, writtenCount == 0);
    ++writtenCount;
  }

  std::cout << "Wrote " << writtenCount << " feature rows to " << csvFilename << "\n";
  return writtenCount > 0 ? 0 : 1;
}
