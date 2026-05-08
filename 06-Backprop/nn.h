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


typedef struct Test_3{
    size_t count;       //网络层连接数
    Mat *ws;            //权重矩阵数组
    Mat *bs;            //偏置矩阵数组
    Mat *as;            //激活值(包含输入层)
}NN;

#define ARRAY_LEN(xs)   sizeof((xs))/sizeof((xs)[0])

#define NN_INPUT(nn)    (nn).as[0]
#define NN_OUTPUT(nn)   (nn).as[(nn).count]

//网络内存分配
NN NN_alloc(size_t *arch,size_t arch_count);
//网络信息打印
void nn_print(NN nn,const char *name);
#define NN_PRINT(nn)    nn_print(nn,#nn);
//网络初始化
void nn_rand(NN nn,float low,float high);
//网络参数置零
void nn_zero(NN nn);
//前向传播
void nn_forward(NN nn);
//损失函数
float nn_cost(NN nn,Mat input,Mat output);
//有限差分
void nn_finete_diff(NN nn,NN g,float eps,Mat input,Mat output);
//梯度下降
void nn_backprop(NN nn, NN g, Mat input, Mat output);
//参数更新
void nn_learn(NN nn,NN g,float rate);




//m矩阵的第i行第j列元素
#define MAT_AT(m,i,j)       (m).es[(i)*(m).stride + (j)]


//浮点随机数
float rand_float(void);
//矩阵内存分配
Mat mat_alloc(size_t rows,size_t cols);
//矩阵内存释放
void mat_free(Mat dst);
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
void mat_print(Mat dst,const char *name,size_t padding);
//自动写入矩阵名
#define MAT_PRINT(dst)    mat_print(dst,#dst,0);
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

void mat_free(Mat dst)
{
    free(dst.es);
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
    NN_ASSERT(dst.rows == src.rows);
    NN_ASSERT(dst.cols == src.cols);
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


void mat_print(Mat dst,const char *name,size_t padding)
{
    printf("%*s%s = [\n",(int)padding,"",name);
    for (size_t i = 0; i < dst.rows; i++)
    {
        printf("%*s     ",(int)padding,"");
        for (size_t j = 0; j < dst.cols; j++)
        {
            printf("%f ",MAT_AT(dst,i,j));
        }
        printf("\n");
    }
    printf("%*s]\n",(int)padding,"");
}

//*arch:神经网络结构、arch_count:神经网络层数   (仅为全连接结构)
NN NN_alloc(size_t *arch,size_t arch_count)
{
    NN_ASSERT(arch_count > 0);
    NN nn;
    nn.count = arch_count - 1;      //减去输入层这一层

    nn.ws = NN_MALLOC(sizeof(*nn.ws)*nn.count);    //在堆上分配内存储存ws数组
    NN_ASSERT(nn.ws != NULL);
    nn.bs = NN_MALLOC(sizeof(*nn.bs)*nn.count);    //在堆上分配内存储存bs数组
    NN_ASSERT(nn.bs != NULL);
    nn.as = NN_MALLOC(sizeof(*nn.as)*(nn.count + 1));  //在堆上分配内存储存as数组
    NN_ASSERT(nn.as != NULL);

    nn.as[0] = mat_alloc(1,arch[0]);            //创建输入矩阵并分配到nn.as[0]
    for (size_t i = 1; i < arch_count; i++)     //为每一层的ws、bs、as分配内存
    {
        nn.ws[i-1] = mat_alloc(nn.as[i-1].cols,arch[i]);
        nn.bs[i-1] = mat_alloc(1,arch[i]);
        nn.as[i]   = mat_alloc(1,arch[i]);
    }
    
    return nn;
}


void nn_print(NN nn,const char *name)
{
    char buf[256];
    printf("%s = [\n",name);
    for (size_t i = 0; i < nn.count; i++)
    {
        snprintf(buf,sizeof(buf),"ws%zu",i);
        mat_print(nn.ws[i],buf,4);
        snprintf(buf,sizeof(buf),"bs%zu",i);
        mat_print(nn.bs[i],buf,4);
    }
    printf("]\n");
}

void nn_zero(NN nn)
{
    for (size_t i = 0; i < nn.count; i++)
    {
        mat_fill(nn.ws[i], 0.0f);
        mat_fill(nn.bs[i], 0.0f);
        mat_fill(nn.as[i], 0.0f);
    }
    mat_fill(nn.as[nn.count], 0.0f);
}

void nn_rand(NN nn,float low,float high)
{
    for (size_t i = 0; i < nn.count; i++)
    {
        mat_rand(nn.ws[i],low,high);
        mat_rand(nn.bs[i],low,high);
    }
}

void nn_forward(NN nn)
{
    for (size_t i = 0; i < nn.count; i++)
    {
        mat_dot(nn.as[i+1],nn.as[i],nn.ws[i]);
        mat_sum(nn.as[i+1],nn.bs[i]);
        mat_sig(nn.as[i+1]);
    }
}


float nn_cost(NN nn,Mat input,Mat output)
{
    NN_ASSERT(input.rows == output.rows);
    NN_ASSERT(output.cols == NN_OUTPUT(nn).cols);
    size_t n = input.rows;          //获取样本训练数量
    float c = 0;

    for (size_t i = 0; i < n; i++)
    {
        Mat x = mat_row(input,i);   //创建x矩阵获取训练输入
        Mat y = mat_row(output,i);  //创建y矩阵获取训练输出
        mat_copy(NN_INPUT(nn),x);   //将训练输入放到nn框架的nn.as[0]里
        nn_forward(nn);             //进行前向传播

        size_t q = output.cols;     //获取输出维度便于进行均值平方差计算
        for (size_t j = 0; j < q; j++)
        {
            float d = MAT_AT(NN_OUTPUT(nn),0,j) - MAT_AT(y,0,j);
            c += d*d;
        }
    }
    return c/n;
}

void nn_finete_diff(NN nn,NN g,float eps,Mat input,Mat output)
{
    float saved;
    float c = nn_cost(nn,input,output);

    for (size_t i = 0; i < nn.count; i++)
    {
        for (size_t j = 0; j < nn.ws[i].rows; j++)
        {
            for (size_t k = 0; k < nn.ws[i].cols; k++)
            {
                saved =  MAT_AT(nn.ws[i],j,k);      //保存当前参数
                MAT_AT(nn.ws[i],j,k) += eps;        //差分
                MAT_AT(g.ws[i],j,k) = (nn_cost(nn,input,output) - c)/eps;   //计算差分并保存梯度
                MAT_AT(nn.ws[i],j,k) = saved;       //恢复参数
            }
        }

        for (size_t j = 0; j < nn.bs[i].rows; j++)
        {
            for (size_t k = 0; k < nn.bs[i].cols; k++)
            {
                saved =  MAT_AT(nn.bs[i],j,k);      //保存当前参数
                MAT_AT(nn.bs[i],j,k) += eps;        //差分
                MAT_AT(g.bs[i],j,k) = (nn_cost(nn,input,output) - c)/eps;   //计算差分并保存梯度
                MAT_AT(nn.bs[i],j,k) = saved;       //恢复参数
            }
        }
    }
}

void nn_backprop(NN nn, NN g, Mat input, Mat output)
{
    NN_ASSERT(input.rows == output.rows);
    NN_ASSERT(NN_OUTPUT(nn).cols == output.cols);
    size_t n = input.rows;

    nn_zero(g);

    //  i   -   current sample
    //  l   -   current layer
    //  j   -   current activation
    //  k   -   previous activation
    for (size_t i = 0; i < n; i++)
    {
        mat_copy(NN_INPUT(nn),mat_row(input,i));
        nn_forward(nn);

        for (size_t j = 0; j <= nn.count; j++)
        {
            mat_fill(g.as[j],0.0f);
        }

        for (size_t j = 0; j < output.cols; j++)
        {
            MAT_AT(NN_OUTPUT(g),0,j) = MAT_AT(NN_OUTPUT(nn),0,j) - MAT_AT(output,i,j);
        }

        for (size_t l = nn.count; l > 0; l--)
        {
            for (size_t j = 0; j < nn.as[l].cols; j++)
            {
                float a = MAT_AT(nn.as[l],0,j);
                float da = MAT_AT(g.as[l],0,j);

                MAT_AT(g.bs[l-1],0,j) += 2 * da * a *(1-a);
                for (size_t k = 0; k < nn.as[l-1].cols; k++)
                {
                    //  j   -   weight matrix col
                    //  k   -   weight matrix row
                    float pa = MAT_AT(nn.as[l-1],0,k);
                    float w = MAT_AT(nn.ws[l-1],k,j);
                    MAT_AT(g.ws[l-1],k,j) += 2 * da * a * (1-a) * pa; 
                    MAT_AT(g.as[l-1],0,k) += 2 * da * a * (1-a) * w;
                }
            }
            
        }
    }


    for (size_t i = 0; i < g.count; i++)
    {
        for (size_t j = 0; j < g.ws[i].rows; j++)
        {
            for (size_t k = 0; k < g.ws[i].cols; k++)
            {
                MAT_AT(g.ws[i],j,k) /= n;
            }
        }

        for (size_t j = 0; j < g.bs[i].rows; j++)
        {
            for (size_t k = 0; k < g.bs[i].cols; k++)
            {
                MAT_AT(g.bs[i],j,k) /= n;
            }
        }
    }
    
}

void nn_learn(NN nn,NN g,float rate)
{
    for (size_t i = 0; i < nn.count; i++)
    {
        for (size_t j = 0; j < nn.ws[i].rows; j++)
        {
            for (size_t k = 0; k < nn.ws[i].cols; k++)
            {
                MAT_AT(nn.ws[i],j,k) -= rate*MAT_AT(g.ws[i],j,k);
            }
        }

        for (size_t j = 0; j < nn.bs[i].rows; j++)
        {
            for (size_t k = 0; k < nn.bs[i].cols; k++)
            {
                MAT_AT(nn.bs[i],j,k) -= rate*MAT_AT(g.bs[i],j,k);
            }
        }
    }
}

#endif  //NN_IMPLEMENTATION(C Part)
