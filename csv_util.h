/*
 * File: csv_util.h
 * Author: Bruce A. Maxwell
 *
 * Summary:
 * Declares helper functions for reading and writing image feature vectors in a
 * simple CSV format. Each row stores an image filename in the first column and
 * numeric feature values in the remaining columns.
 */

#ifndef CVS_UTIL_H
#define CVS_UTIL_H

#include <vector>

/*
 * Appends one image filename and its feature vector to a CSV file.
 *
 * If reset_file is true, the CSV file is recreated before writing this row.
 * Returns non-zero if the file cannot be written.
 */
int append_image_data_csv( char *filename, char *image_filename, std::vector<float> &image_data, int reset_file = 0 );


/*
 * Reads image filenames and feature vectors from a CSV file.
 *
 * The first column is copied into filenames and all remaining columns are
 * copied into data. If echo_file is true, the loaded feature values are printed.
 * Returns non-zero if the CSV file cannot be read.
 */
int read_image_data_csv( char *filename, std::vector<char *> &filenames, std::vector<std::vector<float>> &data, int echo_file = 0 );

#endif
