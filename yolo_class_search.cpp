/*
 * File: yolo_class_search.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Searches a YOLO object-confidence CSV for images that contain a requested
 * object class, such as banana, teddy_bear, or fire_hydrant. The program ranks
 * images by detector confidence for that class in descending order.
 */

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * Stores one image and its confidence for the requested object class.
 */
struct ClassMatch {
  std::string filename;
  double confidence;
};

/*
 * Prints command-line usage for the object-class finder.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <object_csv> <class_name> <N> [min_confidence=0.0]\n"
            << "Example: " << programName
            << " yolo_olympus_features_cpp.csv banana 20 0.15\n";
}

/*
 * Splits a comma-separated row into fields.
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
 * Normalizes class names so spaces, hyphens, and underscores compare the same.
 */
static std::string normalizeClassName(std::string value) {
  std::string normalized;
  for (unsigned char ch : value) {
    if (ch == ' ' || ch == '-' || ch == '_') {
      continue;
    }
    normalized.push_back(static_cast<char>(std::tolower(ch)));
  }
  return normalized;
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
 * Finds the requested class column in the CSV header row.
 */
static int findClassColumn(const std::vector<std::string> &header,
                           const std::string &className) {
  const std::string targetClass = normalizeClassName(className);
  for (size_t i = 1; i < header.size(); ++i) {
    if (normalizeClassName(header[i]) == targetClass) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

/*
 * Runs object-class search over a YOLO CSV.
 */
int main(int argc, char *argv[]) {
  if (argc < 4 || argc > 5) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path csvPath = argv[1];
  const std::string className = argv[2];
  int requestedMatches = 0;
  double minConfidence = 0.0;

  if (!parsePositiveInt(argv[3], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }

  if (argc == 5) {
    minConfidence = std::stod(argv[4]);
  }

  std::ifstream input(csvPath);
  if (!input.is_open()) {
    std::cerr << "Error: unable to open object CSV " << csvPath << "\n";
    return 1;
  }

  std::string line;
  if (!std::getline(input, line)) {
    std::cerr << "Error: empty object CSV\n";
    return 1;
  }

  const std::vector<std::string> header = splitCsvRow(line);
  const int classColumn = findClassColumn(header, className);
  if (classColumn < 0) {
    std::cerr << "Error: class " << className << " not found in CSV header\n";
    return 1;
  }

  std::vector<ClassMatch> matches;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }

    const std::vector<std::string> fields = splitCsvRow(line);
    if (static_cast<int>(fields.size()) <= classColumn) {
      continue;
    }

    const double confidence = std::stod(fields[classColumn]);
    if (confidence >= minConfidence) {
      matches.push_back({fields[0], confidence});
    }
  }

  std::sort(matches.begin(), matches.end(), [](const ClassMatch &lhs, const ClassMatch &rhs) {
    if (lhs.confidence != rhs.confidence) {
      return lhs.confidence > rhs.confidence;
    }
    return lhs.filename < rhs.filename;
  });

  const int outputCount = std::min(requestedMatches, static_cast<int>(matches.size()));
  for (int i = 0; i < outputCount; ++i) {
    std::cout << matches[i].filename << " "
              << std::fixed << std::setprecision(6) << matches[i].confidence << "\n";
  }

  return 0;
}
