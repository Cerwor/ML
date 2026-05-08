#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>



typedef float sample[3];

//OR-Gate
sample OR_train[] ={
    {0,0,0},
    {0,1,1},
    {1,0,1},
    {1,1,1},
};

//AND-Gate
sample ANG_train[] ={
    {0,0,0},
    {1,0,0},
    {0,1,0},
    {1,1,1},
};

//NADN-Gate
sample NAND_train[] ={
    {0,0,1},
    {1,0,1},
    {0,1,1},
    {1,1,0},
};

//XOR-Gate
float XOR_Gate[][3] = {
    {0,0,0},
    {1,0,1},
    {0,1,1},
    {1,1,0},
};

sample *train = OR_train;

#define train_XOR_Gate_count  (sizeof(XOR_Gate)/sizeof(XOR_Gate[0]))

#define train_count 4
// #define train_count  (sizeof(train)/sizeof(train[0]))



float rand_float(void){
    return (float)rand()/(float)RAND_MAX;
}


float sigmoidf(float x){
    return 1.f / (1.f + expf(-x));
}



float cost(float w1,float w2,float b){
    float result = 0.0f;
    for (size_t i = 0; i < train_count; i++)
    {
        float x1 = train[i][0];
        float x2 = train[i][1];
        float y = sigmoidf(x1 * w1 +  x2 * w2 + b);
        float d = y - train[i][2];
        result += d * d;
    }
    result /= train_count;
    return result;
}


void Gradient_Descent(float *w1,float *w2,float *b)
{
    float eps = 1e-3;
    float rate = 1e-3;
    float aimcost = 0.01f;
    float w1_new = *w1;
    float w2_new = *w2;
    float b_new = *b;

    while (cost(*w1,*w2,*b) >= aimcost)
    {
        float dcost_w1 = (cost(*w1 + eps, *w2, *b) - cost(*w1, *w2, *b)) / eps;
        float dcost_w2 = (cost(*w1, *w2 + eps, *b) - cost(*w1, *w2, *b)) / eps;
        float dcost_b = (cost(*w1, *w2, *b + eps) - cost(*w1, *w2, *b)) / eps;
        w1_new = *w1 - rate * dcost_w1;
        w2_new = *w2 - rate * dcost_w2;
        b_new = *b - rate * dcost_b;
        if (cost(w1_new,w2_new,b_new) < cost(*w1,*w2,*b))
        {
            *w1 = w1_new;
            *w2 = w2_new;
            *b = b_new;
        }
        // printf("w1:%f,w2:%f,b:%f\n",*w1,*w2,*b);
    }
    printf("----------------------\n");
    printf("w1:%f,w2:%f,b:%f\n",*w1,*w2,*b);
    printf("cost:%f\n",cost(*w1,*w2,*b));
}

int main() {

    srand(69);

    float w1 = rand_float();
    float w2 = rand_float();
    float b = rand_float();
    printf("w1:%f,w2:%f,b:%f\n",w1,w2,b);

    Gradient_Descent(&w1,&w2,&b);

    for (size_t i = 0; i < 2; i++)
    {
        for (size_t j = 0; j < 2; j++)
        {
            printf("%zu | %zu = %f\n",i,j,sigmoidf(i * w1 +  j * w2 + b));
        }
        
    }
    
   
    return 0;
}