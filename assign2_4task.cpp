#include <iostream>
#include <cuda_runtime.h>

__global__ void bitonic_sort_step(int* dev_values, int j, int k) {
    unsigned int i = threadIdx.x + blockDim.x * blockIdx.x;
    unsigned int ixj = i ^ j;
    if (ixj > i) {
        if ((i & k) == 0) {
            if (dev_values[i] > dev_values[ixj]) {
                int temp = dev_values[i];
                dev_values[i] = dev_values[ixj];
                dev_values[ixj] = temp;
            }
        } else {
            if (dev_values[i] < dev_values[ixj]) {
                int temp = dev_values[i];
                dev_values[i] = dev_values[ixj];
                dev_values[ixj] = temp;
            }
        }
    }
}

void run_sort(int size) {
    int *arr = new int[size];
    for(int i=0; i<size; i++) arr[i] = rand() % 1000;
    
    int *d_arr;
    cudaMalloc(&d_arr, size * sizeof(int));
    cudaMemcpy(d_arr, arr, size * sizeof(int), cudaMemcpyHostToDevice);

    for (int k = 2; k <= size; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            bitonic_sort_step<<<(size+255)/256, 256>>>(d_arr, j, k);
        }
    }

    cudaMemcpy(arr, d_arr, size * sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "CUDA Sort Size " << size << " finished." << std::endl;
    
    cudaFree(d_arr);
    delete[] arr;
}

int main() {
    run_sort(10000); // [cite: 50]
    run_sort(131072); // Ближайшая степень 2 к 100000 [cite: 50]
    return 0;
}
