/*
 * File: cbir_gui.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Provides an OpenCV HighGUI interface for the CBIR system. The program shows
 * a target image, computes matches using the existing C++ feature pipeline, and
 * displays the top results as thumbnails. Keyboard controls let the user switch
 * between methods without rerunning a command manually.
 */

#include "image_features.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "opencv2/highgui.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

namespace fs = std::filesystem;

/*
 * Stores one retrieval method and the matching metric it uses.
 */
struct Method {
  std::string name;
  std::string featureType;
  std::string distanceMetric;
  char key;
};

/*
 * Stores one database match and its distance.
 */
struct Match {
  fs::path filename;
  double distance;
};

const std::vector<Method> methods = {
    {"Baseline 7x7 + SSD", "baseline", "ssd", 'b'},
    {"Color Histogram + Intersection", "histogram", "histint", 'h'},
    {"Top/Bottom Multi-Histogram", "multihistogram", "multihistint", 'm'},
    {"Texture + Color", "texturecolor", "texturecolor", 't'},
    {"Custom Sunset/Sky", "sunset", "sunset", 's'},
    {"Custom Banana/Yellow Blob", "banana", "banana", 'y'},
};

/*
 * Prints command-line usage for the GUI.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <target_image> <image_database_dir> [N=5] [method_key=t]\n"
            << "Method keys: b baseline, h histogram, m multi-histogram, "
            << "t texture+color, s sunset, y banana\n";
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
 * Finds a method index from a keyboard shortcut.
 */
static int methodIndexForKey(char key, int fallbackIndex) {
  for (size_t i = 0; i < methods.size(); ++i) {
    if (methods[i].key == key) {
      return static_cast<int>(i);
    }
  }
  return fallbackIndex;
}

/*
 * Computes sorted matches for one method.
 */
static std::vector<Match> computeMatches(const fs::path &targetImage,
                                         const fs::path &databaseDirectory,
                                         const Method &method) {
  std::vector<float> targetFeature;
  std::string errorMessage;
  if (!cbir::computeImageFeature(targetImage, method.featureType, targetFeature, errorMessage)) {
    throw std::runtime_error(errorMessage);
  }

  std::vector<Match> matches;
  for (const fs::path &imageFile : cbir::listImageFiles(databaseDirectory)) {
    std::vector<float> databaseFeature;
    if (!cbir::computeImageFeature(imageFile, method.featureType, databaseFeature, errorMessage)) {
      std::cerr << "Warning: " << errorMessage << "\n";
      continue;
    }

    matches.push_back({imageFile,
                       cbir::computeFeatureDistance(targetFeature,
                                                    databaseFeature,
                                                    method.distanceMetric)});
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
 * Draws text with a white backing rectangle for readability.
 */
static void drawLabel(cv::Mat &image,
                      const std::string &text,
                      const cv::Point &origin,
                      double scale = 0.48) {
  int baseline = 0;
  const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, &baseline);
  cv::rectangle(image,
                cv::Rect(origin.x - 3, origin.y - size.height - 4, size.width + 6, size.height + 8),
                cv::Scalar(255, 255, 255),
                cv::FILLED);
  cv::putText(image,
              text,
              origin,
              cv::FONT_HERSHEY_SIMPLEX,
              scale,
              cv::Scalar(0, 0, 0),
              1,
              cv::LINE_AA);
}

/*
 * Creates a fixed-size thumbnail tile with labels.
 */
static cv::Mat makeTile(const fs::path &imagePath,
                        const std::string &title,
                        const std::string &subtitle,
                        const cv::Size &tileSize) {
  constexpr int labelHeight = 42;
  cv::Mat tile(tileSize.height + labelHeight, tileSize.width, CV_8UC3, cv::Scalar(245, 245, 245));

  cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
  if (image.empty()) {
    drawLabel(tile, "Unable to load image", cv::Point(10, 32), 0.55);
    return tile;
  }

  const double scale = std::min(static_cast<double>(tileSize.width) / image.cols,
                                static_cast<double>(tileSize.height) / image.rows);
  const int width = std::max(1, static_cast<int>(image.cols * scale));
  const int height = std::max(1, static_cast<int>(image.rows * scale));

  cv::Mat resized;
  cv::resize(image, resized, cv::Size(width, height), 0, 0, cv::INTER_AREA);
  const int x = (tileSize.width - width) / 2;
  const int y = (tileSize.height - height) / 2;
  resized.copyTo(tile(cv::Rect(x, y, width, height)));

  drawLabel(tile, title, cv::Point(8, tileSize.height + 16), 0.42);
  drawLabel(tile, subtitle, cv::Point(8, tileSize.height + 36), 0.38);
  return tile;
}

/*
 * Builds the full GUI montage for a method and its matches.
 */
static cv::Mat buildDisplay(const fs::path &targetImage,
                            const Method &method,
                            const std::vector<Match> &matches,
                            int requestedMatches) {
  const cv::Size tileSize(210, 150);
  const int columns = 3;
  const int visibleMatches = std::min(requestedMatches, static_cast<int>(matches.size()));
  const int tileCount = visibleMatches + 1;
  const int rows = (tileCount + columns - 1) / columns;
  const int headerHeight = 82;
  const int gap = 12;
  const int tileWidth = tileSize.width;
  const int tileHeight = tileSize.height + 42;
  const int canvasWidth = columns * tileWidth + (columns + 1) * gap;
  const int canvasHeight = headerHeight + rows * tileHeight + (rows + 1) * gap;

  cv::Mat canvas(canvasHeight, canvasWidth, CV_8UC3, cv::Scalar(232, 235, 238));
  drawLabel(canvas, "CBIR OpenCV GUI", cv::Point(16, 28), 0.72);
  drawLabel(canvas, "Method: " + method.name, cv::Point(16, 56), 0.52);
  drawLabel(canvas,
            "Keys: b/h/m/t/s/y switch method, +/- change N, q or Esc quit",
            cv::Point(16, 78),
            0.44);

  std::vector<cv::Mat> tiles;
  tiles.push_back(makeTile(targetImage, "Target", targetImage.filename().string(), tileSize));

  for (int i = 0; i < visibleMatches; ++i) {
    std::ostringstream distanceText;
    distanceText << "d=" << std::fixed << std::setprecision(4) << matches[i].distance;
    tiles.push_back(makeTile(matches[i].filename,
                             std::to_string(i + 1) + ". " + matches[i].filename.filename().string(),
                             distanceText.str(),
                             tileSize));
  }

  for (size_t i = 0; i < tiles.size(); ++i) {
    const int row = static_cast<int>(i) / columns;
    const int col = static_cast<int>(i) % columns;
    const int x = gap + col * (tileWidth + gap);
    const int y = headerHeight + gap + row * (tileHeight + gap);
    tiles[i].copyTo(canvas(cv::Rect(x, y, tileWidth, tileHeight)));
  }

  return canvas;
}

/*
 * Runs the interactive OpenCV GUI.
 */
int main(int argc, char *argv[]) {
  if (argc < 3 || argc > 5) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path targetImage = argv[1];
  const fs::path databaseDirectory = argv[2];
  int requestedMatches = 5;
  int currentMethod = methodIndexForKey('t', 0);

  if (argc >= 4 && !parsePositiveInt(argv[3], requestedMatches)) {
    printUsage(argv[0]);
    return 1;
  }
  if (argc == 5) {
    currentMethod = methodIndexForKey(argv[4][0], currentMethod);
  }

  const std::string windowName = "CBIR OpenCV GUI";
  cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);

  std::vector<Match> matches;
  bool needsRefresh = true;
  for (;;) {
    if (needsRefresh) {
      try {
        matches = computeMatches(targetImage, databaseDirectory, methods[currentMethod]);
      } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
      }

      cv::imshow(windowName,
                 buildDisplay(targetImage,
                              methods[currentMethod],
                              matches,
                              requestedMatches));
      needsRefresh = false;
    }

    const int key = cv::waitKey(0);
    if (key == 27 || key == 'q' || key == 'Q') {
      break;
    }
    if (key == '+' || key == '=') {
      requestedMatches = std::min(requestedMatches + 1, 20);
      needsRefresh = true;
    } else if (key == '-' || key == '_') {
      requestedMatches = std::max(requestedMatches - 1, 1);
      needsRefresh = true;
    } else {
      const int nextMethod = methodIndexForKey(static_cast<char>(std::tolower(key)),
                                               currentMethod);
      if (nextMethod != currentMethod) {
        currentMethod = nextMethod;
        needsRefresh = true;
      }
    }
  }

  return 0;
}
