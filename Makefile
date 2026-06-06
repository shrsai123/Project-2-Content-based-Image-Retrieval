# File: Makefile
# Author: Shreyas Raman
#
# Summary:
# Builds the content based image retrieval executables. By default it expects
# OpenCV to be available inside this repository:
#   ./opencv  - OpenCV source tree
#   ./build   - OpenCV build/install tree

CXX ?= g++
OPENCV_SOURCE ?= ./opencv
OPENCV_BUILD ?= ./build
OPENCV_LIB ?= $(OPENCV_BUILD)/lib

CXXFLAGS ?= -std=c++17 -Wall -Wextra -O2
CPPFLAGS += -I$(OPENCV_BUILD) -I$(OPENCV_SOURCE)/modules/core/include -I$(OPENCV_SOURCE)/modules/imgcodecs/include -I$(OPENCV_SOURCE)/modules/imgproc/include
LDLIBS += -L$(OPENCV_LIB) -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100

.PHONY: all clean

all: baseline_matcher.exe feature_index.exe feature_search.exe dnn_search.exe yolo_search.exe yolo_class_search.exe yolo_extract_cpp.exe face_search.exe cbir_gui.exe

baseline_matcher.exe: baseline_matcher.cpp image_features.cpp image_features.h
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) baseline_matcher.cpp image_features.cpp -o $@ $(LDLIBS)

feature_index.exe: feature_index.cpp image_features.cpp image_features.h csv_util.cpp csv_util.h
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) feature_index.cpp image_features.cpp csv_util.cpp -o $@ $(LDLIBS)

feature_search.exe: feature_search.cpp image_features.cpp image_features.h csv_util.cpp csv_util.h
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) feature_search.cpp image_features.cpp csv_util.cpp -o $@ $(LDLIBS)

dnn_search.exe: dnn_search.cpp
	$(CXX) $(CXXFLAGS) dnn_search.cpp -o $@

yolo_search.exe: yolo_search.cpp
	$(CXX) $(CXXFLAGS) yolo_search.cpp -o $@

yolo_class_search.exe: yolo_class_search.cpp
	$(CXX) $(CXXFLAGS) yolo_class_search.cpp -o $@

yolo_extract_cpp.exe: yolo_extract.cpp
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) yolo_extract.cpp -o $@ -L$(OPENCV_LIB) -lopencv_dnn4100 -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100

face_search.exe: face_search.cpp
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) face_search.cpp -o $@ -L$(OPENCV_LIB) -lopencv_objdetect4100 -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100

cbir_gui.exe: cbir_gui.cpp image_features.cpp image_features.h
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -I$(OPENCV_SOURCE)/modules/highgui/include -I$(OPENCV_SOURCE)/modules/videoio/include cbir_gui.cpp image_features.cpp -o $@ -L$(OPENCV_LIB) -lopencv_highgui4100 -lopencv_videoio4100 -lopencv_imgcodecs4100 -lopencv_imgproc4100 -lopencv_core4100

clean:
	del /Q baseline_matcher.exe feature_index.exe feature_search.exe dnn_search.exe yolo_search.exe yolo_class_search.exe yolo_extract_cpp.exe face_search.exe cbir_gui.exe 2>NUL
