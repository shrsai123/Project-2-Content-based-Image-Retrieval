/*
 * File: dnn_search.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Searches pre-computed ResNet18 embedding vectors stored in a CSV file. The
 * target vector is read from the same CSV file as the database vectors, then
 * all images are ranked by either cosine distance or sum-squared distance.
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
 * Stores one image filename and its ResNet18 embedding vector.
 */
struct Embedding {
  std::string filename;
  std::vector<double> values;
};

/*
 * Stores one search result and its distance from the target embedding.
 */
struct Match {
  std::string filename;
  double distance;
};

/*
 * Prints command-line usage for the DNN embedding search program.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <embedding_csv> <target_filename> <distance_metric> <N>\n"
            << "Supported distance_metric: cosine, ssd\n";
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
 * Converts a string to lowercase for case-insensitive metric comparisons.
 */
static std::string toLower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value;
}

/*
 * Returns the filename part of a path-like CSV entry.
 */
static std::string basenameOf(const std::string &filename) {
  return fs::path(filename).filename().string();
}

/*
 * Reads one CSV row into an embedding record.
 */
static bool parseEmbeddingRow(const std::string &line, Embedding &embedding) {
  std::stringstream rowStream(line);
  std::string field;

  if (!std::getline(rowStream, field, ',')) {
    return false;
  }

  embedding.filename = field;
  embedding.values.clear();

  while (std::getline(rowStream, field, ',')) {
    try {
      embedding.values.push_back(std::stod(field));
    } catch (...) {
      return false;
    }
  }

  return !embedding.filename.empty() && !embedding.values.empty();
}

/*
 * Loads all embedding vectors from a CSV file.
 */
static bool loadEmbeddings(const fs::path &csvPath, std::vector<Embedding> &embeddings) {
  std::ifstream input(csvPath);
  if (!input.is_open()) {
    std::cerr << "Error: unable to open embedding CSV " << csvPath << "\n";
    return false;
  }

  embeddings.clear();
  std::string line;
  int lineNumber = 0;
  while (std::getline(input, line)) {
    ++lineNumber;
    if (line.empty()) {
      continue;
    }

    Embedding embedding;
    if (!parseEmbeddingRow(line, embedding)) {
      std::cerr << "Warning: skipping malformed CSV row " << lineNumber << "\n";
      continue;
    }

    if (embedding.values.size() != 512) {
      std::cerr << "Warning: " << embedding.filename << " has "
                << embedding.values.size() << " values instead of 512\n";
    }

    embeddings.push_back(embedding);
  }

  return !embeddings.empty();
}

/*
 * Finds the target embedding by exact filename or basename.
 */
static const Embedding *findTargetEmbedding(const std::vector<Embedding> &embeddings,
                                            const std::string &targetFilename) {
  const std::string targetBasename = basenameOf(targetFilename);

  for (const Embedding &embedding : embeddings) {
    if (embedding.filename == targetFilename || basenameOf(embedding.filename) == targetBasename) {
      return &embedding;
    }
  }

  return nullptr;
}

/*
 * Computes hand-written sum of squared differences between two vectors.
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
 * Computes cosine distance, 1 minus the cosine similarity of two vectors.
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
    return INFINITY;
  }

  const double cosineSimilarity = dotProduct / (std::sqrt(normA) * std::sqrt(normB));
  const double clampedSimilarity = std::max(-1.0, std::min(1.0, cosineSimilarity));
  return std::max(0.0, 1.0 - clampedSimilarity);
}

/*
 * Computes the selected distance metric between two embedding vectors.
 */
static double computeDistance(const std::vector<double> &a,
                              const std::vector<double> &b,
                              const std::string &distanceMetric) {
  const std::string metric = toLower(distanceMetric);
  if (metric == "cosine" || metric == "cos") {
    return cosineDistance(a, b);
  }
  if (metric == "ssd") {
    return sumSquaredDistance(a, b);
  }
  return INFINITY;
}

/*
 * Validates the distance metric requested on the command line.
 */
static bool isSupportedDistanceMetric(const std::string &distanceMetric) {
  const std::string metric = toLower(distanceMetric);
  return metric == "cosine" || metric == "cos" || metric == "ssd";
}

/*
 * Runs DNN embedding search.
 */
int main(int argc, char *argv[]) {
  if (argc != 5) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path csvPath = argv[1];
  const std::string targetFilename = argv[2];
  const std::string distanceMetric = argv[3];
  int requestedMatches = 0;

  if (!isSupportedDistanceMetric(distanceMetric) ||
      !parsePositiveInt(argv[4], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }

  std::vector<Embedding> embeddings;
  if (!loadEmbeddings(csvPath, embeddings)) {
    std::cerr << "Error: no embeddings loaded\n";
    return 1;
  }

  const Embedding *target = findTargetEmbedding(embeddings, targetFilename);
  if (target == nullptr) {
    std::cerr << "Error: target filename " << targetFilename << " not found in CSV\n";
    return 1;
  }

  std::vector<Match> matches;
  for (const Embedding &embedding : embeddings) {
    matches.push_back({embedding.filename,
                       computeDistance(target->values, embedding.values, distanceMetric)});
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
