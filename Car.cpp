#include <fstream>
#include <iostream>
#include <stdlib.h>
#include <string>
#include <thread>
#include <omp.h>


#define RGB_COMPONENT_COLOR 255

static const auto THREADS = std::thread::hardware_concurrency();

struct PPMPixel {
  int red;
  int green;
  int blue;
};

typedef struct {
  int x, y, all;
  PPMPixel *data;
} PPMImage;

void readPPM(const char *filename, PPMImage &img){
    std::ifstream file(filename);
    if (file) {
        std::string s;
        int rgb_comp_color;
        file >> s;
        if (s != "P3") {
            std::cout << "error in format" << std::endl;
            exit(9);
        }
        file >> img.x >> img.y;
        file >> rgb_comp_color;
        img.all = img.x * img.y;
        std::cout << s << std::endl;
        std::cout << "x=" << img.x << " y=" << img.y << " all=" << img.all
                  << std::endl;
        img.data = new PPMPixel[img.all];
        for (int i = 0; i < img.all; i++) {
            file >> img.data[i].red >> img.data[i].green >> img.data[i].blue;
        }
    } else {
        std::cout << "the file:" << filename << "was not found" << std::endl;
    }
    file.close();
}

void changePPM(PPMImage &img, int shift){
    #pragma omp for
    for (int i = 0; i < img.y; ++i){
        int shifted_red[shift];
        int shifted_green[shift];
        int shifted_blue[shift];
        int line_shift = img.x*i;
        for (int j = 0; j < shift; ++j){
            shifted_red[j] = img.data[line_shift + img.x-shift+j].red;
            shifted_green[j] = img.data[line_shift + img.x-shift+j].green;
            shifted_blue[j] = img.data[line_shift + img.x-shift+j].blue;
        }

        for (int j = img.x - shift - 1; j >=  0; --j){
            img.data[line_shift + j + shift].red = img.data[line_shift + j].red;
            img.data[line_shift + j + shift].green = img.data[line_shift + j].green;
            img.data[line_shift + j + shift].blue = img.data[line_shift + j].blue;
        }

        for (int j = 0; j < shift; ++j){
            img.data[line_shift + j].red = shifted_red[j];
            img.data[line_shift + j].green = shifted_green[j];
            img.data[line_shift + j].blue = shifted_blue[j];
        }
    }
}

void writePPM(const char *filename, PPMImage &img) {
    std::ofstream file(filename, std::ofstream::out);
    file << "P3" << std::endl;
    file << img.x << " " << img.y << " " << std::endl;
    file << RGB_COMPONENT_COLOR << std::endl;
    for (int i = 0; i < img.all; i++) {
        file << img.data[i].red << " " << img.data[i].green << " "
             << img.data[i].blue << (((i + 1) % img.x == 0) ? "\n" : " ");
    }
    file.close();
}


int main(int argc, char *argv[]) {
    PPMImage image;
    readPPM("car.ppm", image);
    int max_threads = omp_get_max_threads();
    for (int num_threads = 1; num_threads < max_threads + 1; ++num_threads){
        double start = omp_get_wtime();
        omp_set_num_threads(num_threads);
        #pragma omp parallel
        {
            for (int i = 0; i < 10000; ++i){
                changePPM(image, 1);
            }
        }   
        double end = omp_get_wtime();
        std::cout << "Time: " << (end - start) << " s\n";
    }
    writePPM("new_car.ppm", image);
    return 0;
}
