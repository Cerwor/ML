#include <stdio.h>
#include <stdlib.h>
#include <time.h>

//训练数据
float train[][2]={
    {0,2},
    {1,4},
    {2,6},
    {3,8},
    {4,10},
};

#define train_count (sizeof(train)/sizeof(train[0]))


float rand_float(void)
{
    return (float)rand()/(float)RAND_MAX;
}

//均值平方差损失函数
float cost(float w,float b)
{
    float result = 0.0f;
    for (size_t i = 0; i < train_count; i++)
    {   
        float x = train[i][0];
        //计算结果
        float y = x * w + b;
        //计算偏差
        float d = y - train[i][1];
        //累计偏差
        result += d*d;
    }
    result /= train_count;
    return result;
}

void Gradient_Descent(float w, float b)
{
    float aim_cost=0.0001f;
    float eps = 1e-3;
    float rate = 1e-3;
    float w_new = w;
    float b_new = b;

    while (cost(w,b) > aim_cost)
    {
        //分别对w,b求偏导
        float dcost_w = ((cost(w + eps,b) - cost(w,b)))/eps;
        float dcost_b = ((cost(w,b + eps) - cost(w,b)))/eps;
        //梯度下降
        w_new = w - rate * dcost_w;
        b_new = b - rate * dcost_b;
        if (cost(w_new,b) <= cost(w,b)) 
        {
            w = w_new;
            printf("New_W:%f\n",w);
        }
        if (cost(w,b_new) <= cost(w,b))
        {
            b = b_new;
            printf("New_B:%f\n",b);
        }
    }
    
    printf("CurCost:%f\n",cost(w,b));
}


int main()
{
    //srand(time(0));
    srand(348);
    //初始化权重
    float w = rand_float() * 10.0f;
    float b = rand_float() * 5.0f;
    printf("CurW:%f,CurB\n",w,b);

    Gradient_Descent(w,b);

    return 0;
}
