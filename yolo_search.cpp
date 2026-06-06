/*
 * File: yolo_search.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Searches images using YOLO object detector feature vectors saved as CSV.
 * Each image is represented by one confidence value per object class. The query
 * image's vector is read from the same CSV, then database images are ranked by
 * weighted Jaccard, cosine, or sum-squared distance.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * Stores one image filename and its YOLO object confidence vector.
 */
struct ObjectFeature {
  std::string filename;
  std::vector<double> values;
};

/*
 * Stores one ranked retrieval result.
 */
struct Match {
  std::string filename;
  double distance;
};

/*
 * Prints command-line usage for object-set retrieval.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <object_csv> <target_filename> <distance_metric> <N>\n"
            << "Supported distance_metric: jaccard, cosine, ssd\n";
}

/*
 * Converts a string to lowercase for case-insensitive comparisons.
 */
static std::string toLower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value;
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
 * Returns the filename part of a path-like CSV entry.
 */
static std::string basenameOf(const std::string &filename) {
  return fs::path(filename).filename().string();
}

/*
 * Splits a simple comma-separated row into fields.
 */
static std::vector<std::string> splitCsvRow(const std::string &line) {
  std::vector<std::string> fields;
  std::stringstream stream(line);
  std::string field;

  while (std::getline(stream, field, ',')) {
    fields.push_back(field);
  }

  return fields;
}

/*
 * Parses one object-feature CSV row.
 */
static bool parseObjectFeatureRow(const std::string &line, ObjectFeature &feature) {
  const std::vector<std::string> fields = splitCsvRow(line);
  if (fields.size() < 2) {
    return false;
  }

  feature.filename = fields[0];
  feature.values.clear();
  feature.values.reserve(fields.size() - 1);

  for (size_t i = 1; i < fields.size(); ++i) {
    try {
      feature.values.push_back(std::stod(fields[i]));
    } catch (...) {
      return false;
    }
  }

  return !feature.filename.empty() && !feature.values.empty();
}

/*
 * Loads YOLO object confidence vectors from a CSV file.
 */
static bool loadObjectFeatures(const fs::path &csvPath, std::vector<ObjectFeature> &features) {
  std::ifstream input(csvPath);
  if (!input.is_open()) {
    std::cerr << "Error: unable to open object CSV " << csvPath << "\n";
    return false;
  }

  features.clear();
  std::string line;
  int lineNumber = 0;

  while (std::getline(input, line)) {
    ++lineNumber;
    if (line.empty()) {
      continue;
    }

    ObjectFeature feature;
    if (!parseObjectFeatureRow(line, feature)) {
      if (lineNumber == 1) {
        continue; // header row
      }
      std::cerr << "Warning: skipping malformed row " << lineNumber << "\n";
      continue;
    }

    features.push_back(feature);
  }

  return !features.empty();
}

/*
 * Finds the target feature by exact filename or basename.
 */
static const ObjectFeature *findTargetFeature(const std::vector<ObjectFeature> &features,
                                              const std::string &targetFilename) {
  const std::string targetBasename = basenameOf(targetFilename);

  for (const ObjectFeature &feature : features) {
    if (feature.filename == targetFilename || basenameOf(feature.filename) == targetBasename) {
      return &feature;
    }
  }

  return nullptr;
}

/*
 * Computes weighted Jaccard distance over object confidence vectors.
 */
static double weightedJaccardDistance(const std::vector<double> &a,
                                      const std::vector<double> &b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }

  double intersection = 0.0;
  double unionValue = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    intersection += std::min(a[i], b[i]);
    unionValue += std::max(a[i], b[i]);
  }

  if (unionValue <= 0.0) {
    return 0.0;
  }

  return 1.0 - (intersection / unionValue);
}

/*
 * Computes cosine distance over object confidence vectors.
 */
static double cosineDistance(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }

  double dotProduct = 0.0;
  double normA = 0.0;
  double normB = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dotProduct += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  if (normA <= 0.0 || normB <= 0.0) {
    return 1.0;
  }

  const double similarity = dotProduct / (std::sqrt(normA) * std::sqrt(normB));
  return std::max(0.0, 1.0 - std::max(-1.0, std::min(1.0, similarity)));
}

/*
 * Computes sum-squared distance over object confidence vectors.
 */
static double sumSquaredDistance(const std::vector<double> &a, const std::vector<double> &b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }

  double distance = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double diff = a[i] - b[i];
    distance += diff * diff;
  }

  return distance;
}

/*
 * Computes the selected object-vector distance.
 */
static double computeDistance(const std::vector<double> &a,
                              const std::vector<double> &b,
                              const std::string &metric) {
  const std::string normalizedMetric = toLower(metric);
  if (normalizedMetric == "jaccard" || normalizedMetric == "weighted_jaccard") {
    return weightedJaccardDistance(a, b);
  }
  if (normalizedMetric == "cosine" || normalizedMetric == "cos") {
    return cosineDistance(a, b);
  }
  if (normalizedMetric == "ssd") {
    return sumSquaredDistance(a, b);
  }
  return INFINITY;
}

/*
 * Validates the distance metric requested on the command line.
 */
static bool isSupportedDistanceMetric(const std::string &metric) {
  const std::string normalizedMetric = toLower(metric);
  return normalizedMetric == "jaccard" ||
         normalizedMetric == "weighted_jaccard" ||
         normalizedMetric == "cosine" ||
         normalizedMetric == "cos" ||
         normalizedMetric == "ssd";
}

/*
 * Runs object-set retrieval.
 */
int main(int argc, char *argv[]) {
  if (argc != 5) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path csvPath = argv[1];
  const std::string targetFilename = argv[2];
  const std::string metric = argv[3];
  int requestedMatches = 0;

  if (!isSupportedDistanceMetric(metric) || !parsePositiveInt(argv[4], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }

  std::vector<ObjectFeature> features;
  if (!loadObjectFeatures(csvPath, features)) {
    std::cerr << "Error: no object features loaded\n";
    return 1;
  }

  const ObjectFeature *target = findTargetFeature(features, targetFilename);
  if (target == nullptr) {
    std::cerr << "Error: target filename " << targetFilename << " not found in CSV\n";
    return 1;
  }

  std::vector<Match> matches;
  for (const ObjectFeature &feature : features) {
    matches.push_back({feature.filename, computeDistance(target->values, feature.values, metric)});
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
              << std::fixed << std::setprecision(6) << matches[i].distance << "\n";
  }

  return 0;
}
