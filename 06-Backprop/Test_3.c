#include <stdio.h>
#define NN_IMPLEMENTATION
#include "nn.h"
#include <time.h>



float td[] = {
    0,0,0,
    0,1,1,
    1,0,1,
    1,1,0,
};



int main()
{
    srand(69);

    #if 1
    size_t stride = 3;
    size_t n = sizeof(td)/sizeof(td[0])/stride;
    Mat ti ={
        .rows = n,
        .cols = 2,
        .stride = stride,
        .es = td,
    };
    Mat to ={
        .rows = n,
        .cols = 1,
        .stride = stride,
        .es = td +2,
    };

    #endif
    
    size_t arch[] = {2,2,1};
    NN nn = NN_alloc(arch,ARRAY_LEN(arch));
    NN g = NN_alloc(arch,ARRAY_LEN(arch));
    nn_rand(nn,0,1);

    
    float rate = 1e-2;

    printf("cost:%f\n",nn_cost(nn,ti,to));

    #if 1
    for (size_t i = 0; i < 1e5; i++)
    {
        #if 1
        float eps = 1e-3;
        nn_finete_diff(nn,g,eps,ti,to);    
        #else
        nn_backprop(nn, g, ti, to);
        #endif
        nn_learn(nn,g,rate);
        printf("%zu cost:%f\n",i,nn_cost(nn,ti,to));
    }
    #endif
    
    #if 1
    for (size_t i = 0; i < 2; i++)
    {
        for (size_t j = 0; j < 2; j++)
        {
            MAT_AT(NN_INPUT(nn),0,0) = i;
            MAT_AT(NN_INPUT(nn),0,1) = j;
            nn_forward(nn);
            printf("%zu ^ %zu = %f\n",i,j,MAT_AT(NN_OUTPUT(nn),0,0));
        }
        
    }
    
    NN_PRINT(nn);
    #endif

    return 0;
}