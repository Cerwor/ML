#include <stdio.h>
#define NN_IMPLEMENTATION
#include "nn.h"
#include <time.h>

typedef struct Test_3{
    Mat Input;
    Mat w1,b1,a1;
    Mat w2,b2,Output;
}XOR;

void forward_xor(XOR *m)
{
    mat_dot(m->a1,m->Input,m->w1);
    mat_sum(m->a1,m->b1);
    mat_sig(m->a1);

    mat_dot(m->Output,m->a1,m->w2);
    mat_sum(m->Output,m->b2);
    mat_sig(m->Output); 

}

XOR xor_alloc(void)
{
    XOR xor;

    xor.Input = mat_alloc(1,2);

    xor.w1 = mat_alloc(2,2);
    xor.b1 = mat_alloc(1,2);
    xor.a1 = mat_alloc(1,2);

    xor.w2 = mat_alloc(2,1);
    xor.b2 = mat_alloc(1,1);
    xor.Output = mat_alloc(1,1);

    return xor;
}


float cost(XOR m,Mat ti,Mat to)
{
    assert(ti.rows == to.rows);
    assert(to.cols == m.Output.cols);
    size_t n = ti.rows;
    float c = 0;
    

    for (size_t i = 0; i < n; i++)
    {
        Mat X = mat_row(ti,i);
        Mat Y = mat_row(to,i);

        mat_copy(m.Input,X);
        forward_xor(&m);

        size_t q = to.cols;
        for (size_t j = 0; j < q; j++)
        {
            float d =  MAT_AT(m.Output,0,j) - MAT_AT(Y,0,j);
            c += d*d;
        }
           
    }
    return c/n;
}


void finite_diff(XOR m,XOR g,float eps,Mat ti,Mat to)
{
    float saved;
    float c = cost(m,ti,to);


    for (size_t i = 0; i < m.w1.rows; i++)
    {
        for (size_t j = 0; j < m.w1.cols; j++)
        {
            saved = MAT_AT(m.w1,i,j);
            MAT_AT(m.w1,i,j) += eps;
            MAT_AT(g.w1,i,j) = (cost(m,ti,to) - c)/eps;
            MAT_AT(m.w1,i,j) = saved;
        }
    }

    for (size_t i = 0; i < m.b1.rows; i++)
    {
        for (size_t j = 0; j < m.b1.cols; j++)
        {
            saved = MAT_AT(m.b1,i,j);
            MAT_AT(m.b1,i,j) += eps;
            MAT_AT(g.b1,i,j) = (cost(m,ti,to) - c)/eps;
            MAT_AT(m.b1,i,j) = saved;
        }
    }

    for (size_t i = 0; i < m.w2.rows; i++)
    {
        for (size_t j = 0; j < m.w2.cols; j++)
        {
            saved = MAT_AT(m.w2,i,j);
            MAT_AT(m.w2,i,j) += eps;
            MAT_AT(g.w2,i,j) = (cost(m,ti,to) - c)/eps;
            MAT_AT(m.w2,i,j) = saved;
        }
    }

    for (size_t i = 0; i < m.b2.rows; i++)
    {
        for (size_t j = 0; j < m.b2.cols; j++)
        {
            saved = MAT_AT(m.b2,i,j);
            MAT_AT(m.b2,i,j) += eps;
            MAT_AT(g.b2,i,j) = (cost(m,ti,to) - c)/eps;
            MAT_AT(m.b2,i,j) = saved;
        }
    }

}


void xor_learn(XOR m,XOR g,float rate)
{
    for (size_t i = 0; i < m.w1.rows; i++){
        for (size_t j = 0; j < m.w1.cols; j++){
            MAT_AT(m.w1,i,j) -= rate * MAT_AT(g.w1,i,j);
        }
    }

    for (size_t i = 0; i < m.b1.rows; i++){
        for (size_t j = 0; j < m.b1.cols; j++){
            MAT_AT(m.b1,i,j) -= rate * MAT_AT(g.b1,i,j);
        }
    }

    for (size_t i = 0; i < m.w2.rows; i++){
        for (size_t j = 0; j < m.w2.cols; j++){
            MAT_AT(m.w2,i,j) -= rate * MAT_AT(g.w2,i,j);
        }
    }

    for (size_t i = 0; i < m.b2.rows; i++){
        for (size_t j = 0; j < m.b2.cols; j++){
            MAT_AT(m.b2,i,j) -= rate * MAT_AT(g.b2,i,j);
        }
    }
}


float td[]={
    0,0,0,
    0,1,1,
    1,0,1,
    1,1,0,
};



int main()
{
    srand(time(0));

    size_t stride = 3;
    size_t n = sizeof(td)/sizeof(td[0])/stride;
    Mat ti = {
        .rows = n,
        .cols = 2,
        .stride = stride,
        .es = td,
    };
    Mat to = {
        .rows = n,
        .cols = 1,
        .stride = stride,
        .es = td + 2,
    };

    XOR xor = xor_alloc();
    XOR g = xor_alloc();

    float eps = 1e-1;
    float rate = 1e-1;
    

    mat_rand(xor.w1,0,1);
    mat_rand(xor.b1,0,1);
    mat_rand(xor.w2,0,1);
    mat_rand(xor.b2,0,1);

    printf("before cost = %f\n",cost(xor,ti,to));

    for (size_t i = 0; i < 1000000; i++)
    {
        finite_diff(xor,g,eps,ti,to);
        xor_learn(xor,g,rate);
        printf("%zu: cost = %f\n",i,cost(xor,ti,to));
    }
    
    printf("--------------------------------------\n");

    #if 1
    for (size_t i = 0; i < 2; i++)
    {
        for (size_t j = 0; j < 2; j++)
        {
            MAT_AT(xor.Input,0,0) = i;
            MAT_AT(xor.Input,0,1) = j;
            forward_xor(&xor);
            float y = *xor.Output.es;
            printf("%zu ^ %zu = %f\n",i,j,y);
        }
        
    }
    #endif
    


    return 0;
}