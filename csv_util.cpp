/*
 * File: csv_util.cpp
 * Author: Bruce A. Maxwell
 *
 * Summary:
 * Implements helper functions for reading and writing CSV files that store
 * image filenames in the first column and numeric feature values in the
 * remaining columns.
 */

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

/*
 * Reads one string field from a CSV file into os.
 *
 * Returns true when the field ends at the end of a line or the end of the file.
 */
int getstring( FILE *fp, char os[] ) {
  int p = 0;
  int eol = 0;
  
  for(;;) {
    char ch = fgetc( fp );
    if( ch == ',' ) {
      break;
    }
    else if( ch == '\n' || ch == EOF ) {
      eol = 1;
      break;
    }
    // printf("%c", ch ); // uncomment for debugging
    os[p] = ch;
    p++;
  }
  // printf("\n"); // uncomment for debugging
  os[p] = '\0';

  return(eol); // return true if eol
}

/*
 * Reads one integer field from a CSV file into v.
 *
 * Returns true when the field ends at the end of a line or the end of the file.
 */
int getint(FILE *fp, int *v) {
  char s[256];
  int p = 0;
  int eol = 0;

  for(;;) {
    char ch = fgetc( fp );
    if( ch == ',') {
      break;
    }
    else if(ch == '\n' || ch == EOF) {
      eol = 1;
      break;
    }
      
    s[p] = ch;
    p++;
  }
  s[p] = '\0'; // terminator
  *v = atoi(s);

  return(eol); // return true if eol
}

/*
 * Reads one floating point field from a CSV file into v.
 *
 * Returns true when the field ends at the end of a line or the end of the file.
 */
int getfloat(FILE *fp, float *v) {
  char s[256];
  int p = 0;
  int eol = 0;

  for(;;) {
    char ch = fgetc( fp );
    if( ch == ',') {
      break;
    }
    else if(ch == '\n' || ch == EOF) {
      eol = 1;
      break;
    }
      
    s[p] = ch;
    p++;
  }
  s[p] = '\0'; // terminator
  *v = atof(s);

  return(eol); // return true if eol
}

/*
  Given a filename, and image filename, and the image features, by
  default the function will append a line of data to the CSV format
  file.  If reset_file is true, then it will open the file in 'write'
  mode and clear the existing contents.

  The image filename is written to the first position in the row of
  data. The values in image_data are all written to the file as
  floats.

  The function returns a non-zero value in case of an error.
 */
int append_image_data_csv( char *filename, char *image_filename, std::vector<float> &image_data, int reset_file ) {
  char buffer[256];
  char mode[8];
  FILE *fp;

  strcpy(mode, "a");

  if( reset_file ) {
    strcpy( mode, "w" );
  }
  
  fp = fopen( filename, mode );
  if(!fp) {
    printf("Unable to open output file %s\n", filename );
    exit(-1);
  }

  // write the filename and the feature vector to the CSV file
  strcpy(buffer, image_filename);
  std::fwrite(buffer, sizeof(char), strlen(buffer), fp );
  for(size_t i=0;i<image_data.size();i++) {
    char tmp[256];
    sprintf(tmp, ",%.10f", image_data[i] );
    std::fwrite(tmp, sizeof(char), strlen(tmp), fp );
  }
      
  std::fwrite("\n", sizeof(char), 1, fp); // EOL

  fclose(fp);
  
  return(0);
}

/*
  Given a file with the format of a string as the first column and
  floating point numbers as the remaining columns, this function
  returns the filenames as a std::vector of character arrays, and the
  remaining data as a 2D std::vector<float>.

  filenames will contain all of the image file names.
  data will contain the features calculated from each image.

  If echo_file is true, it prints out the contents of the file as read
  into memory.

  The function returns a non-zero value if something goes wrong.
 */
int read_image_data_csv( char *filename, std::vector<char *> &filenames, std::vector<std::vector<float>> &data, int echo_file ) {
  FILE *fp;
  float fval;
  char img_file[256];

  fp = fopen(filename, "r");
  if( !fp ) {
    printf("Unable to open feature file\n");
    return(-1);
  }

  printf("Reading %s\n", filename);
  for(;;) {
    std::vector<float> dvec;
    
    
    // read the filename
    if( getstring( fp, img_file ) ) {
      break;
    }
    // printf("Evaluting %s\n", filename);

    // read the whole feature file into memory
    for(;;) {
      // get next feature
      float eol = getfloat( fp, &fval );
      dvec.push_back( fval );
      if( eol ) break;
    }
    // printf("read %lu features\n", dvec.size() );

    data.push_back(dvec);

    char *fname = new char[strlen(img_file)+1];
    strcpy(fname, img_file);
    filenames.push_back( fname );
  }
  fclose(fp);
  printf("Finished reading CSV file\n");

  if(echo_file) {
    for(size_t i=0;i<data.size();i++) {
      for(size_t j=0;j<data[i].size();j++) {
	printf("%.4f  ", data[i][j] );
      }
      printf("\n");
    }
    printf("\n");
  }

  return(0);
}
