
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <stdio.h>
#include <stdint.h>

#define BLOCK_SIZE 256
#define BLOCK_NUM 1024
#define ITERATION_NUM 1000 

struct Result {
    uint32_t p;
    int flag;
};

__device__ uint32_t gpu_gcd(uint32_t a, uint32_t b);
__global__ void init_memory(uint32_t* x_d, uint32_t* y_d);
__global__ void rsa32_kernel(uint32_t* x_d, uint32_t* y_d, uint32_t N, Result* result_d);

unsigned int rsa32(unsigned int N);


__global__ void rsa32_kernel(uint32_t* x_d, uint32_t* y_d, uint32_t N, Result* result ) {
    
    int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    uint32_t x = x_d[threadId];
    uint32_t y = y_d[threadId];
    uint32_t start_x =x;
    uint32_t start_y = y;
    
    uint32_t acc = 1;
    for (int i = 0; i < ITERATION_NUM; i++) {
        x= (uint32_t)((unsigned long long)x * x + 1) % N;
        y= (uint32_t)((unsigned long long)y * y + 1) % N;
        y= (uint32_t)((unsigned long long)y * y + 1) % N;

        uint32_t diff = (x > y) ? (x - y) : (y - x);

        acc = (uint32_t)(((unsigned long long)acc * diff) % N);
    }

    uint32_t g = gpu_gcd(acc, N);
    
    if (g > 1) {
        if (g == N) {
            uint32_t temp_x = start_x;
            uint32_t temp_y = start_y;
            for (int i = 0; i < 1000; i++) {
                temp_x = (uint32_t)((unsigned long long)temp_x * temp_x + 1) % N;
                temp_y = (uint32_t)((unsigned long long)temp_y * temp_y + 1) % N;
                temp_y = (uint32_t)((unsigned long long)temp_y * temp_y + 1) % N;

                uint32_t diff = (temp_x > temp_y) ? (temp_x - temp_y) : (temp_y - temp_x);
                uint32_t g_back = gpu_gcd(diff, N);

                if (g_back > 1 && g_back < N) {
                    if (atomicCAS(&(result[0].flag), 0, 1) == 0) {
                        result[0].p = g_back;
                    }
                }
            }
        }
        else {
            if (atomicCAS(&(result[0].flag), 0, 1) == 0) {
                result[0].p = g;
            }
        }
    }

    x_d[threadId] = x;
    y_d[threadId] = y;
}
__device__ uint32_t gpu_gcd(uint32_t a, uint32_t b) {
    #pragma unroll 4 
    while (b != 0) {
        a %= b;
        if (a == 0) return b;
        b %= a;
    }
    return a;
}
__global__ void init_memory(uint32_t* x_d, uint32_t* y_d) {
    int id = threadIdx.x + blockIdx.x *blockDim.x;
    x_d[id] = id+2;
    y_d[id] = id+2;
}

unsigned int rsa32(unsigned int N) {
    Result* result_d;
    Result* result=new Result();
    uint32_t* x_d;
    uint32_t* y_d;
    
    cudaMalloc((void**)&x_d, sizeof(uint32_t) * BLOCK_NUM * BLOCK_SIZE);
    cudaMalloc((void**)&y_d, sizeof(uint32_t) * BLOCK_NUM * BLOCK_SIZE);
    cudaMalloc((void**)&result_d, sizeof(Result));

    cudaMemset(result_d, 0, sizeof(Result));
    init_memory << <BLOCK_NUM, BLOCK_SIZE >> > (x_d, y_d);

    cudaDeviceSynchronize();
    int iterations = 0;
    int flag = 0;
    while (flag == 0) {
        rsa32_kernel << <BLOCK_NUM, BLOCK_SIZE >> >(x_d, y_d, N, result_d);
        cudaDeviceSynchronize();
        cudaMemcpy(result, result_d, sizeof(Result), cudaMemcpyDeviceToHost);
        printf("Flag:%u\n",result->flag);
        printf("Deneme % d devam ediyor... Hala ariyorum.\n", iterations);
        iterations++;
        if (result[0].flag == 1) {
            flag = 1;
        }
    }

    cudaFree(x_d);
    cudaFree(y_d);
    cudaFree(result_d);
    
    unsigned int p= result->p;
    delete result;
    return p;
}

int main() {
    unsigned int N = 4292477389; // 3457*1241677

    std::cout << "Started RSA-32 breaking: " << N << std::endl;

    unsigned int p = rsa32(N);

    if (p > 0) {
        std::cout << "Found." << std::endl;
        std::cout << "P: " << p << std::endl;
        std::cout << "Q: " << N / p << std::endl;
    }
    else {
        std::cout << "Couldn't find. P:" <<p<< std::endl;
    }

    return 0;
}

