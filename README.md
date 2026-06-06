# Project 2: Content-Based Image Retrieval

This project implements a C++ Content-Based Image Retrieval (CBIR) system using OpenCV. Given a target image, an image database, a feature extraction method, a distance metric, and the number of matches to return, the system ranks database images from most similar to least similar.

The project includes classic image features, custom matching methods, DNN embedding search, YOLO object-based retrieval, face-aware retrieval, and a simple C++ OpenCV GUI.

## Project Structure

- `baseline_matcher.cpp` - main direct image matching program
- `image_features.cpp`, `image_features.h` - feature extraction and distance metrics
- `feature_index.cpp` - writes feature vectors for a database to CSV
- `feature_search.cpp` - searches using precomputed feature CSV files
- `dnn_search.cpp` - searches ResNet18 embedding vectors from CSV
- `yolo_extract.cpp` - extracts YOLO object features with OpenCV DNN
- `yolo_search.cpp` - retrieves images with similar detected object sets
- `yolo_class_search.cpp` - finds images containing a selected YOLO object class
- `face_search.cpp` - retrieves face-aware matches using a Haar face detector
- `cbir_gui.cpp` - C++ OpenCV GUI viewer
- `csv_util.cpp`, `csv_util.h` - CSV read/write helper code

## Requirements

- C++17 compiler, tested with `g++`
- OpenCV with these modules: `core`, `imgcodecs`, `imgproc`, `highgui`, `videoio`, `objdetect`, and `dnn`
- Olympus image database extracted to `olympus\olympus`
- `ResNet18_olym.csv` for the DNN embedding task
- `yolov8n.onnx` for the YOLO extension

## OpenCV Setup

This repo is now set up to build against OpenCV through local paths inside this project folder:

```text
Project-2-Content-based-Image-Retrieval
|-- opencv
|-- build
|-- baseline_matcher.cpp
|-- image_features.cpp
`-- ...
```

The `opencv` and `build` entries can be real folders or Windows directory junctions that point to an existing OpenCV source/build. The Makefile uses only these local repo paths, so the build commands do not need to reference another project folder.

Before running OpenCV executables, set the DLL path from this repo:

```powershell
$env:PATH = "$PWD\build\bin;$env:PATH"
```

If you see:

```text
fatal error: opencv2/core.hpp: No such file or directory
```

check that this file exists:

```powershell
.\opencv\modules\core\include\opencv2\core.hpp
```

Also check that OpenCV libraries exist in:

```powershell
.\build\lib
```

## Build

If `make` is available, build everything with:

```powershell
make
```

The Makefile builds:

```text
baseline_matcher.exe
feature_index.exe
feature_search.exe
dnn_search.exe
yolo_search.exe
yolo_class_search.exe
yolo_extract_cpp.exe
face_search.exe
cbir_gui.exe
```

If `make` is not available, build the main matcher manually:

```powershell
g++ -std=c++17 -Wall -Wextra -O2 `
  -I".\build" `
  -I".\opencv\modules\core\include" `
  -I".\opencv\modules\imgcodecs\include" `
  -I".\opencv\modules\imgproc\include" `
  baseline_matcher.cpp image_features.cpp `
  -o baseline_matcher.exe `
  -L".\build\lib" `
  -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100
```

Build the DNN embedding search program:

```powershell
g++ -std=c++17 -Wall -Wextra -O2 dnn_search.cpp -o dnn_search.exe
```

Build the YOLO object feature extractor:

```powershell
g++ -std=c++17 -Wall -Wextra -O2 `
  -I".\build" `
  -I".\opencv\modules\core\include" `
  -I".\opencv\modules\dnn\include" `
  -I".\opencv\modules\imgcodecs\include" `
  -I".\opencv\modules\imgproc\include" `
  yolo_extract.cpp `
  -o yolo_extract_cpp.exe `
  -L".\build\lib" `
  -lopencv_dnn4100 -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100
```

## Main Program Usage

```powershell
.\baseline_matcher.exe <target_image> <database_folder> <feature_type> <distance_metric> <N>
```

Example:

```powershell
.\baseline_matcher.exe olympus\olympus\pic.1016.jpg olympus\olympus baseline ssd 3
```

The output is an ordered list of the top `N` matches in ascending distance order. Smaller distance means more similar.

## Supported Classic Features

| Feature type | Distance metric | Description |
| --- | --- | --- |
| `baseline` | `ssd` | 7x7 center patch with sum-of-squared difference |
| `histogram` | `histint` | Whole-image color histogram with histogram intersection |
| `multihistogram` | `multihistint` | Multiple spatial color histograms |
| `texturecolor` | `texturecolor` | Whole-image color histogram plus Sobel texture histogram |
| `sunset` | `sunset` | Custom sunset feature |
| `banana` | `banana` | Custom banana/yellow-object feature |

## Required Task Commands

### Task 1: Baseline Matching

```powershell
.\baseline_matcher.exe olympus\olympus\pic.1016.jpg olympus\olympus baseline ssd 3
```

Observed top 3:

```text
pic.1016.jpg 0.0000
pic.0986.jpg 17255.0000
pic.0641.jpg 23262.0000
```

Result image: `baseline_pic_1016_top3.jpg`

### Task 2: Color Histogram

```powershell
.\baseline_matcher.exe olympus\olympus\pic.0164.jpg olympus\olympus histogram histint 3
```

Observed top 3:

```text
pic.0164.jpg 0.0000
pic.0080.jpg 0.3086
pic.1032.jpg 0.3724
```

Result image: `task2_top3_color_hist_pic0164.jpg`

### Task 3: Multi-Histogram Matching

```powershell
.\baseline_matcher.exe olympus\olympus\pic.0274.jpg olympus\olympus multihistogram multihistint 3
```

Observed top 3:

```text
pic.0274.jpg 0.0000
pic.0273.jpg 0.3473
pic.1031.jpg 0.3751
```

Result image: `task3_top3_multihist_pic0274.jpg`

### Task 4: Texture and Color

```powershell
.\baseline_matcher.exe olympus\olympus\pic.0535.jpg olympus\olympus texturecolor texturecolor 3
```

Observed top 3:

```text
pic.0535.jpg 0.0000
pic.0733.jpg 0.0979
pic.0745.jpg 0.1325
```

Comparison image: `pic_0535_task2_task3_task4_comparison_fixed.jpg`

### Task 5: DNN Embeddings

This task uses `ResNet18_olym.csv`, where each row contains an image filename followed by a 512-dimensional ResNet18 embedding.

```powershell
.\dnn_search.exe ResNet18_olym.csv pic.0893.jpg cosine 3
.\dnn_search.exe ResNet18_olym.csv pic.0164.jpg cosine 3
```

Observed top 3 for `pic.0893.jpg`:

```text
pic.0893.jpg 0.000000
pic.0897.jpg 0.151768
pic.0136.jpg 0.176157
```

Observed top 3 for `pic.0164.jpg`:

```text
pic.0164.jpg 0.000000
pic.1032.jpg 0.212189
pic.0213.jpg 0.212836
```

Result image: `dnn_resnet18_required_top3.jpg`

### Task 6: DNN vs Classic Features

Example comparison queries:

```powershell
.\dnn_search.exe ResNet18_olym.csv pic.1072.jpg cosine 5
.\baseline_matcher.exe olympus\olympus\pic.1072.jpg olympus\olympus texturecolor texturecolor 5

.\dnn_search.exe ResNet18_olym.csv pic.0948.jpg cosine 5
.\baseline_matcher.exe olympus\olympus\pic.0948.jpg olympus\olympus texturecolor texturecolor 5

.\dnn_search.exe ResNet18_olym.csv pic.0734.jpg cosine 5
.\baseline_matcher.exe olympus\olympus\pic.0734.jpg olympus\olympus texturecolor texturecolor 5
```

Result image: `dnn_vs_classic_comparison_1072_0948_0734.jpg`

### Task 7: Custom Design

This project includes two custom searches:

- `sunset`: designed for sunset-like color and brightness structure
- `banana`: designed for yellow object/blob similarity

Run:

```powershell
.\baseline_matcher.exe sunset.jpg olympus\olympus sunset sunset 5
.\baseline_matcher.exe banana.jpg olympus\olympus banana banana 5
```

Observed top 5 for `sunset.jpg`:

```text
pic.0400.jpg 0.1302
pic.0058.jpg 0.1394
pic.0460.jpg 0.1430
pic.0083.jpg 0.1470
pic.0948.jpg 0.1496
```

Observed top 5 for `banana.jpg`:

```text
pic.0462.jpg 0.0737
pic.0466.jpg 0.0884
pic.0407.jpg 0.0940
pic.0710.jpg 0.0954
pic.0055.jpg 0.1026
```

Result image: `custom_sunset_banana_task7_results.jpg`

## Offline Feature Indexing

To compute feature vectors once and save them:

```powershell
.\feature_index.exe olympus\olympus histogram histogram_features.csv
.\feature_index.exe olympus\olympus multihistogram multihistogram_features.csv
.\feature_index.exe olympus\olympus texturecolor texturecolor_features.csv
```

To search using a saved feature file:

```powershell
.\feature_search.exe olympus\olympus\pic.0164.jpg histogram histint histogram_features.csv 5
```

## Extensions

### Extension 1: YOLO Object-Set Retrieval

Extract YOLO object features:

```powershell
.\yolo_extract_cpp.exe olympus\olympus yolo_olympus_features_cpp.csv yolov8n.onnx 0.20 0.45
```

Search for images with similar object sets:

```powershell
.\yolo_search.exe yolo_olympus_features_cpp.csv pic.0893.jpg jaccard 10
```

Supported metrics: `jaccard`, `cosine`, `ssd`

### Extension 2: YOLO Object-Class Finder

Find images that contain a selected object class:

```powershell
.\yolo_class_search.exe yolo_olympus_features_cpp.csv banana 20 0.15
.\yolo_class_search.exe yolo_olympus_features_cpp.csv fire_hydrant 20 0.15
.\yolo_class_search.exe yolo_olympus_features_cpp.csv teddy_bear 20 0.15
```

Arguments:

```text
.\yolo_class_search.exe <object_csv> <class_name> <N> <minimum_confidence>
```

### Extension 3: Face-Aware Retrieval

Run face-aware retrieval with OpenCV Haar cascades:

```powershell
.\face_search.exe olympus\olympus\pic.0533.jpg olympus\olympus ".\opencv\data\haarcascades\haarcascade_frontalface_default.xml" 10
```

Observed top 5:

```text
pic.0533.jpg 0.0000
pic.0161.jpg 0.0112
pic.0799.jpg 0.0131
pic.0759.jpg 0.0145
pic.0584.jpg 0.0156
```

### Extension 4: C++ OpenCV GUI

Run the GUI:

```powershell
.\cbir_gui.exe olympus\olympus\pic.0535.jpg olympus\olympus 5 t
```

GUI keys:

```text
b = baseline
h = histogram
m = multi-histogram
t = texture + color
s = sunset
y = banana
+ = increase number of matches
- = decrease number of matches
q or Esc = quit
```

## Generated Report Images

- `baseline_pic_1016_top3.jpg`
- `task2_top3_color_hist_pic0164.jpg`
- `task3_top3_multihist_pic0274.jpg`
- `pic_0535_task2_task3_task4_comparison_fixed.jpg`
- `dnn_resnet18_required_top3.jpg`
- `dnn_vs_classic_comparison_1072_0948_0734.jpg`
- `custom_sunset_banana_task7_results.jpg`
- `extension_examples_yolo_face.jpg`

## Notes

- Smaller distances mean more similar images.
- Histogram intersection is converted to a distance so that lower values are better.
- The target image appears as the first result with distance `0` when the target is also in the database.
- The DNN task does not compute features directly from the image. It reads the target embedding from `ResNet18_olym.csv`.
- YOLO retrieval requires `yolov8n.onnx` and the generated object feature CSV.

## Acknowledgements

This project uses OpenCV for image loading, processing, GUI display, face detection, and DNN model inference. The DNN embedding CSV uses ResNet18 features pre-trained on ImageNet. The YOLO extension uses a YOLOv8 model converted to ONNX format.
