#include <stdio.h>
#define NN_IMPLEMENTATION
#include "nn.h"
#define OLIVEC_IMPLEMENTATION
#include "olive.c"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include <time.h>


#define IMG_WIDTH   800
#define IMG_HEIGHT  600

uint32_t img_pixels[IMG_WIDTH*IMG_HEIGHT];
const char *img_file_path = "nn.png";

size_t arch[] = {2,2,1};


int main()
{
    srand(69);

    NN nn = NN_alloc(arch,ARRAY_LEN(arch));
    NN g = NN_alloc(arch,ARRAY_LEN(arch));;

    nn_rand(nn,0,1);
    nn_rand(g,0,1);

    NN_PRINT(nn);

    Olivec_Canvas img = olivec_canvas(img_pixels,IMG_WIDTH,IMG_HEIGHT,IMG_WIDTH);

    olivec_fill(img,0xFF0000FF);

    


    if(!stbi_write_png(img_file_path,img.width,img.height,4,img.pixels,img.stride*sizeof(uint32_t)))
    {
        printf("ERROR:could not save file %s\n",img_file_path);
        return 1;
    }
    printf("Saved NN to %s\n",img_file_path);

    return 0;
}