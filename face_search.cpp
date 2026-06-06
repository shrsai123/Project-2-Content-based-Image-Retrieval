/*
 * File: face_search.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Retrieves images using face-detector features. If the target image contains
 * faces, images with similar face count, face size, and face placement rank
 * best. If the target has no faces, images without detected faces rank best.
 */

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"
#include "opencv2/objdetect.hpp"

namespace fs = std::filesystem;

/*
 * Stores compact face-detector features for one image.
 */
struct FaceFeature {
  int count = 0;
  double largestAreaRatio = 0.0;
  double totalAreaRatio = 0.0;
  double largestCenterX = 0.5;
  double largestCenterY = 0.5;
};

/*
 * Stores one ranked retrieval result.
 */
struct Match {
  fs::path filename;
  double distance;
};

/*
 * Prints command-line usage for the face matcher.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <target_image> <image_database_dir> <cascade_xml> <N>\n";
}

/*
 * Returns true when a path has an image extension supported by this project.
 */
static bool isImageFile(const fs::path &path) {
  std::string extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return extension == ".jpg" || extension == ".jpeg" || extension == ".png" ||
         extension == ".bmp" || extension == ".tif" || extension == ".tiff";
}

/*
 * Recursively lists supported image files under a directory.
 */
static std::vector<fs::path> listImages(const fs::path &directory) {
  std::vector<fs::path> images;
  for (const fs::directory_entry &entry : fs::recursive_directory_iterator(directory)) {
    if (entry.is_regular_file() && isImageFile(entry.path())) {
      images.push_back(entry.path());
    }
  }
  std::sort(images.begin(), images.end());
  return images;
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
 * Detects faces and computes count, size, and location features.
 */
static bool computeFaceFeature(const fs::path &imagePath,
                               cv::CascadeClassifier &faceCascade,
                               FaceFeature &feature) {
  const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
  if (image.empty()) {
    std::cerr << "Warning: unable to read " << imagePath << "\n";
    return false;
  }

  cv::Mat gray;
  cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  cv::equalizeHist(gray, gray);

  std::vector<cv::Rect> faces;
  faceCascade.detectMultiScale(gray, faces, 1.1, 4, 0, cv::Size(24, 24));

  feature = FaceFeature{};
  feature.count = static_cast<int>(faces.size());
  if (faces.empty()) {
    return true;
  }

  const double imageArea = static_cast<double>(image.rows * image.cols);
  cv::Rect largestFace = faces[0];
  double totalArea = 0.0;
  for (const cv::Rect &face : faces) {
    const double area = static_cast<double>(face.area());
    totalArea += area;
    if (area > largestFace.area()) {
      largestFace = face;
    }
  }

  feature.largestAreaRatio = largestFace.area() / imageArea;
  feature.totalAreaRatio = totalArea / imageArea;
  feature.largestCenterX = (largestFace.x + largestFace.width * 0.5) / image.cols;
  feature.largestCenterY = (largestFace.y + largestFace.height * 0.5) / image.rows;
  return true;
}

/*
 * Computes a custom face distance between two face feature vectors.
 */
static double faceDistance(const FaceFeature &target, const FaceFeature &candidate) {
  if (target.count == 0) {
    return candidate.count == 0 ? 0.0 : 1.0 + 0.2 * candidate.count;
  }

  const double countDistance = std::abs(target.count - candidate.count) /
                               static_cast<double>(std::max(target.count, 1));
  const double largestAreaDistance = std::abs(target.largestAreaRatio -
                                             candidate.largestAreaRatio);
  const double totalAreaDistance = std::abs(target.totalAreaRatio -
                                           candidate.totalAreaRatio);
  const double centerDistance = std::sqrt(
      std::pow(target.largestCenterX - candidate.largestCenterX, 2.0) +
      std::pow(target.largestCenterY - candidate.largestCenterY, 2.0));

  const double missingFacePenalty = candidate.count == 0 ? 2.0 : 0.0;
  return missingFacePenalty +
         0.40 * countDistance +
         0.25 * largestAreaDistance +
         0.20 * totalAreaDistance +
         0.15 * centerDistance;
}

/*
 * Runs face-aware retrieval.
 */
int main(int argc, char *argv[]) {
  if (argc != 5) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path targetImage = argv[1];
  const fs::path databaseDirectory = argv[2];
  const fs::path cascadePath = argv[3];
  int requestedMatches = 0;

  if (!parsePositiveInt(argv[4], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }

  cv::CascadeClassifier faceCascade;
  if (!faceCascade.load(cascadePath.string())) {
    std::cerr << "Error: unable to load cascade " << cascadePath << "\n";
    return 1;
  }

  FaceFeature targetFeature;
  if (!computeFaceFeature(targetImage, faceCascade, targetFeature)) {
    return 1;
  }

  std::vector<Match> matches;
  for (const fs::path &imagePath : listImages(databaseDirectory)) {
    FaceFeature candidateFeature;
    if (!computeFaceFeature(imagePath, faceCascade, candidateFeature)) {
      continue;
    }
    matches.push_back({imagePath, faceDistance(targetFeature, candidateFeature)});
  }

  std::sort(matches.begin(), matches.end(), [](const Match &lhs, const Match &rhs) {
    if (lhs.distance != rhs.distance) {
      return lhs.distance < rhs.distance;
    }
    return lhs.filename.string() < rhs.filename.string();
  });

  const int outputCount = std::min(requestedMatches, static_cast<int>(matches.size()));
  for (int i = 0; i < outputCount; ++i) {
    std::cout << matches[i].filename.string() << " "
              << std::fixed << std::setprecision(4) << matches[i].distance << "\n";
  }

  return 0;
}
