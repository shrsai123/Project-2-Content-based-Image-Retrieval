/*
 * File: yolo_extract.cpp
 * Author: Shreyas Raman
 *
 * Summary:
 * Runs a YOLOv8 ONNX object detector on a directory of images and writes a CSV
 * feature file. Each row contains the image filename followed by one confidence
 * value per COCO object class. The value is the maximum post-NMS detection
 * confidence for that class in the image.
 */

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "opencv2/core.hpp"
#include "opencv2/dnn.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc.hpp"

namespace fs = std::filesystem;

constexpr int yoloInputSize = 640;
constexpr int cocoClassCount = 80;

const std::vector<std::string> cocoClasses = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic_light", "fire_hydrant", "stop_sign", "parking_meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove",
    "skateboard", "surfboard", "tennis_racket", "bottle", "wine_glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot_dog", "pizza", "donut", "cake", "chair", "couch",
    "potted_plant", "bed", "dining_table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell_phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy_bear",
    "hair_drier", "toothbrush"};

/*
 * Stores letterbox resize metadata for converting detections back to image
 * coordinates.
 */
struct LetterboxInfo {
  double scale;
  int padX;
  int padY;
};

/*
 * Prints command-line usage for the C++ YOLO extractor.
 */
static void printUsage(const char *programName) {
  std::cerr << "Usage: " << programName
            << " <image_dir> <output_csv> <yolov8n.onnx> [confidence=0.25] [nms=0.45]\n";
}

/*
 * Returns true when a path has an image extension supported by this extractor.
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
 * Creates a 640x640 letterboxed image while preserving the original aspect ratio.
 */
static cv::Mat letterboxImage(const cv::Mat &image, LetterboxInfo &info) {
  const double scale = std::min(static_cast<double>(yoloInputSize) / image.cols,
                                static_cast<double>(yoloInputSize) / image.rows);
  const int resizedWidth = static_cast<int>(std::round(image.cols * scale));
  const int resizedHeight = static_cast<int>(std::round(image.rows * scale));

  cv::Mat resized;
  cv::resize(image, resized, cv::Size(resizedWidth, resizedHeight));

  cv::Mat output(yoloInputSize, yoloInputSize, CV_8UC3, cv::Scalar(114, 114, 114));
  const int padX = (yoloInputSize - resizedWidth) / 2;
  const int padY = (yoloInputSize - resizedHeight) / 2;
  resized.copyTo(output(cv::Rect(padX, padY, resizedWidth, resizedHeight)));

  info = {scale, padX, padY};
  return output;
}

/*
 * Converts an OpenCV DNN YOLOv8 output tensor into a [rows x attributes] matrix.
 */
static cv::Mat flattenYoloOutput(const cv::Mat &output) {
  const int dimensions = output.dims;
  const int *sizes = output.size.p;

  if (dimensions == 3 && sizes[1] == cocoClassCount + 4) {
    cv::Mat channelsByAnchors(sizes[1], sizes[2], CV_32F, const_cast<float *>(output.ptr<float>()));
    return channelsByAnchors.t();
  }

  if (dimensions == 3 && sizes[2] == cocoClassCount + 4) {
    return cv::Mat(sizes[1], sizes[2], CV_32F, const_cast<float *>(output.ptr<float>()));
  }

  if (dimensions == 2 && output.cols == cocoClassCount + 4) {
    return output;
  }

  return cv::Mat();
}

/*
 * Runs YOLO on one image and returns an 80-value max-confidence vector.
 */
static std::vector<float> detectObjects(cv::dnn::Net &network,
                                        const fs::path &imagePath,
                                        float confidenceThreshold,
                                        float nmsThreshold) {
  std::vector<float> objectVector(cocoClassCount, 0.0f);

  cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
  if (image.empty()) {
    std::cerr << "Warning: unable to read " << imagePath << "\n";
    return objectVector;
  }

  LetterboxInfo letterbox;
  cv::Mat inputImage = letterboxImage(image, letterbox);
  cv::Mat blob = cv::dnn::blobFromImage(inputImage,
                                        1.0 / 255.0,
                                        cv::Size(yoloInputSize, yoloInputSize),
                                        cv::Scalar(),
                                        true,
                                        false);

  network.setInput(blob);
  cv::Mat rawOutput = network.forward();
  cv::Mat detections = flattenYoloOutput(rawOutput);
  if (detections.empty()) {
    std::cerr << "Warning: unsupported YOLO output shape for " << imagePath << "\n";
    return objectVector;
  }

  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  std::vector<int> classIds;

  for (int row = 0; row < detections.rows; ++row) {
    const float *values = detections.ptr<float>(row);
    int bestClass = -1;
    float bestScore = 0.0f;

    for (int classIndex = 0; classIndex < cocoClassCount; ++classIndex) {
      const float score = values[4 + classIndex];
      if (score > bestScore) {
        bestScore = score;
        bestClass = classIndex;
      }
    }

    if (bestClass < 0 || bestScore < confidenceThreshold) {
      continue;
    }

    const float centerX = values[0];
    const float centerY = values[1];
    const float width = values[2];
    const float height = values[3];

    const int left = static_cast<int>((centerX - 0.5f * width - letterbox.padX) / letterbox.scale);
    const int top = static_cast<int>((centerY - 0.5f * height - letterbox.padY) / letterbox.scale);
    const int boxWidth = static_cast<int>(width / letterbox.scale);
    const int boxHeight = static_cast<int>(height / letterbox.scale);

    boxes.push_back(cv::Rect(left, top, boxWidth, boxHeight));
    scores.push_back(bestScore);
    classIds.push_back(bestClass);
  }

  std::vector<int> keptIndices;
  cv::dnn::NMSBoxes(boxes, scores, confidenceThreshold, nmsThreshold, keptIndices);

  for (int index : keptIndices) {
    const int classId = classIds[index];
    objectVector[classId] = std::max(objectVector[classId], scores[index]);
  }

  return objectVector;
}

/*
 * Writes a header row containing all COCO class names.
 */
static void writeCsvHeader(std::ofstream &output) {
  output << "filename";
  for (const std::string &className : cocoClasses) {
    output << "," << className;
  }
  output << "\n";
}

/*
 * Writes one image's object confidence vector to the CSV file.
 */
static void writeCsvRow(std::ofstream &output,
                        const std::string &filename,
                        const std::vector<float> &objectVector) {
  output << filename;
  output << std::fixed << std::setprecision(6);
  for (float value : objectVector) {
    output << "," << value;
  }
  output << "\n";
}

/*
 * Runs C++ YOLO feature extraction.
 */
int main(int argc, char *argv[]) {
  if (argc < 4 || argc > 6) {
    printUsage(argv[0]);
    return 1;
  }

  const fs::path imageDirectory = argv[1];
  const fs::path outputCsv = argv[2];
  const fs::path modelPath = argv[3];
  const float confidenceThreshold = argc >= 5 ? std::stof(argv[4]) : 0.25f;
  const float nmsThreshold = argc >= 6 ? std::stof(argv[5]) : 0.45f;

  if (!fs::is_directory(imageDirectory)) {
    std::cerr << "Error: image directory not found: " << imageDirectory << "\n";
    return 1;
  }

  if (!fs::is_regular_file(modelPath)) {
    std::cerr << "Error: ONNX model not found: " << modelPath << "\n";
    return 1;
  }

  const std::vector<fs::path> images = listImages(imageDirectory);
  if (images.empty()) {
    std::cerr << "Error: no images found in " << imageDirectory << "\n";
    return 1;
  }

  cv::dnn::Net network = cv::dnn::readNetFromONNX(modelPath.string());
  network.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
  network.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

  std::ofstream output(outputCsv);
  if (!output.is_open()) {
    std::cerr << "Error: unable to open output CSV " << outputCsv << "\n";
    return 1;
  }

  writeCsvHeader(output);
  for (size_t i = 0; i < images.size(); ++i) {
    const fs::path relativePath = fs::relative(images[i], imageDirectory);
    const std::vector<float> objectVector = detectObjects(network,
                                                          images[i],
                                                          confidenceThreshold,
                                                          nmsThreshold);
    writeCsvRow(output, relativePath.generic_string(), objectVector);
    std::cout << "[" << (i + 1) << "/" << images.size() << "] "
              << relativePath.generic_string() << "\n";
  }

  return 0;
}
