#ifndef __NN_H
#define __NN_H


#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>


//若未定义NN_MALLOC则默认使用malloc
#ifndef NN_MALLOC
#define NN_MALLOC    malloc
#endif  //NN_MALLOC
//若未定义NN_ASSERT则默认使用assert
#ifndef NN_ASSERT
#define NN_ASSERT assert
#endif  //NN_ASSERT



typedef struct{
    size_t rows;    //行
    size_t cols;    //列
    size_t stride;  //步长
    float *es;      //指向矩阵开头的指针
} Mat;

//m矩阵的第i行第j列元素
#define MAT_AT(m,i,j)       (m).es[(i)*(m).stride + (j)]


//浮点随机数
float rand_float(void);
//矩阵内存分配
Mat mat_alloc(size_t rows,size_t cols);
//矩阵随机化
void mat_rand(Mat dst,float low,float high);
//获取矩阵的某一行
Mat mat_row(Mat dst,size_t row);
//复制矩阵
void mat_copy(Mat dst,Mat src);
//矩阵填充
void mat_fill(Mat dst,float x);
//矩阵点乘
void mat_dot(Mat dst,Mat a,Mat b);
//矩阵相加
void mat_sum(Mat dst,Mat a);
//矩阵打印
void mat_print(Mat dst,const char *name);
//自动写入矩阵名
#define MAT_PRINT(m)    mat_print(m,#m);
//sigmoid激活函数
void mat_sig(Mat dst);



//sigmoid激活函数
float sigmoidf(float x);


#endif  //NN_H(H Part)











#ifdef NN_IMPLEMENTATION


float rand_float(void)
{
    return (float)rand()/(float)RAND_MAX;
}

float sigmoidf(float x)
{
    return 1.f / (1.f + expf(-x));
}


Mat mat_alloc(size_t rows,size_t cols)
{
    Mat m;

    m.rows = rows;
    m.cols = cols;
    m.stride = cols;
    m.es = (float*)NN_MALLOC(sizeof(*m.es) * rows * cols);
    NN_ASSERT(m.es != NULL);
    return m;
}


void mat_rand(Mat dst,float low,float high)
{
    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j) = rand_float() * (high - low) + low;
        }
    }
}


void mat_fill(Mat dst,float x)
{
    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j) = x;
        }
    }
}


void mat_dot(Mat dst,Mat a,Mat b)
{
    NN_ASSERT(a.cols == b.rows);
    size_t n =a.cols;
    NN_ASSERT(dst.rows == a.rows);
    NN_ASSERT(dst.cols == b.cols);

    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j) = 0;
            for (size_t k = 0; k < n; k++)
            {
                MAT_AT(dst,i,j) += MAT_AT(a,i,k) * MAT_AT(b,k,j);
            }
        }
    }
}

Mat mat_row(Mat dst,size_t row)
{
    return (Mat){
        .rows = 1,
        .cols = dst.cols,
        .stride = dst.stride,
        .es = &MAT_AT(dst,row,0)
    };
}

void mat_copy(Mat dst,Mat src)
{
    assert(dst.rows == src.rows);
    assert(dst.cols == src.cols);
    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j) = MAT_AT(src,i,j);
        }
    }
    
}

void mat_sum(Mat dst,Mat a)
{
    NN_ASSERT(dst.rows == a.rows);
    NN_ASSERT(dst.cols == a.cols);

    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j) += MAT_AT(a,i,j);
        }
    }
}


void mat_sig(Mat dst)
{
    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            MAT_AT(dst,i,j)  = sigmoidf(MAT_AT(dst,i,j));
        }
    }
}


void mat_print(Mat dst,const char *name)
{
    printf("%s = [\n",name);
    for (size_t i = 0; i < dst.rows; i++)
    {
        for (size_t j = 0; j < dst.cols; j++)
        {
            printf("    %f ",MAT_AT(dst,i,j));
        }
        printf("\n");
    }
    printf("]\n");
}


#endif  //NN_IMPLEMENTATION(C Part)
