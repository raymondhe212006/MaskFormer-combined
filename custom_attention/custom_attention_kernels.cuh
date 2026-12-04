#pragma once
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <optional>
#include <vector>

#define TILE 32

// for non contiguous memory
struct Strides {
    long long b;
    long long h;
    long long qkv;
    long long hd;
};

struct MaskStrides {
    long long b;
    long long q;
    long long k;
};

//make head dim visible before launch and allow different precision
template <typename T, int head_dim>
__global__ void attention_forward(
    const T* q, 
    const T* k, 
    const T* v, 
    const bool* mask, 
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    MaskStrides m_stride,
    int num_queries, 
    int num_keys, 
    int num_heads, 
    float scale, 
    T* out, 
    float* lse
) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head

    long long offset = b * num_heads + h;

    // q+= offset * num_queries * head_dim;
    // k+= offset * num_keys * head_dim;
    // v+= offset * num_keys * head_dim;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;

    out+= offset * num_queries * head_dim;
    lse+= offset * num_queries;

    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    //gauranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    // query mask calc
    bool valid = row < num_queries;
    if (valid && q_valid) {
        valid = q_valid[row];
    }

    // put into local mem
    float local_q[head_dim];

    if (valid) {
        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // local_q[i] = static_cast<float>(q[row * head_dim + i]) * scale;

            // strided 
            local_q[i] = static_cast<float>(q[row * q_stride.qkv + i * q_stride.hd]) * scale;
        }
    }

    __shared__ float shared_keys[TILE * head_dim];
    __shared__ float shared_values[TILE * head_dim];

    float acc[head_dim] = {0.f};
    float denom = 0.f;
    float max_score = -INFINITY;

    for (int i = 0; i < num_keys; i+=TILE) {

        // cooperatively load 
        int size = min(TILE, num_keys - i) * head_dim;
        
        // loading (contiguously (old))
        for (int j = threadIdx.x; j< size; j+= blockDim.x){
            // shared_keys[j] = static_cast<float>(k[i* head_dim + j]);
            // shared_values[j] = static_cast<float>(v[i* head_dim + j]);

            int key_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_keys[j] = static_cast<float>(k[i * k_stride.qkv + key_ind * k_stride.qkv + head_dim_ind * k_stride.hd]);
            shared_values[j] = static_cast<float>(v[i* v_stride.qkv + key_ind * v_stride.qkv + head_dim_ind * v_stride.hd]);
        }
        __syncthreads();


        // Each thread processes keys
        if (valid) {
            // no work if no query
            int keys = size/head_dim;
            for(int j = 0; j< keys; j++){
                // skip masked keys
                if(kv_valid && !kv_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)row * m_stride.q + (i + j) * m_stride.k]){
                    continue;
                }
                
                float score = 0.f;

                for(int k = 0; k<head_dim; k++){
                    score += local_q[k] * shared_keys[j * head_dim + k];
                }

                // refactoring softmax to avoid overflow
                float new_max = fmaxf(max_score, score);

                // correct exp
                float correction = expf(max_score - new_max);
                float weight = expf(score - new_max);
                max_score = new_max;
                
                // accumulate softmax scores
                denom = denom * correction + weight;

                for(int k = 0; k<head_dim; k++){
                    acc[k] = acc[k] * correction + weight * shared_values[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    // Normalize and write final attention output
    if (row < num_queries) {
        for (int i=0; i<head_dim; i++){
            if (denom > 0.f) {
                out[row *head_dim + i] = static_cast<T>(acc[i] /denom);
            } 
            else {
                out[row * head_dim+ i] = static_cast<T>(0.f);
            }
        }
        
        // save log sum exp so backwards doesn't have to calculate denom again
        if (denom > 0.f) {
            lse[row] = (max_score + logf(denom)) * 1.4426950408889634f;
        } else {
            lse[row] = -INFINITY;
        }
    }

}

template <typename T, int head_dim>
__global__ void attention_backward_softmax_slow(
    T* A, 
    T* dA,
    Strides dA_stride,
    int num_queries,
    int num_heads,
    float* out
){
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    if (row >= num_queries){
        return;
    }

    //dA not guaranteed to be contiguous
    dA += b * dA_stride.b + h * dA_stride.h;

    long long offset = b * num_heads + h;

    A += offset * num_queries * head_dim;

    out += offset * num_queries;

    float sum = 0.f;

    for(int i =0 ; i<head_dim; i++){
        sum += static_cast<float>(A[row * head_dim + i]) * static_cast<float>(dA[row * dA_stride.qkv + i * dA_stride.hd]);
    }

    out[row] = sum;
}

// shifting group size based on head dim
__host__ __device__ constexpr int get_group_size(int head_dim) {
    return head_dim >= 32 ? 32 :
           head_dim >= 16 ? 16 :
           head_dim >= 8 ? 8 :
           head_dim >= 4 ? 4 :
           head_dim >= 2 ? 2 : 
           1;
}

template <typename T, int head_dim>
__global__ void attention_backward_softmax(
    T* A, 
    T* dA,
    Strides dA_stride,
    int num_queries,
    int num_heads,
    float* out  // D: (B, H, num_queries)
){

    // have lanes in a warp access contiguous memory
    // need custom group bc head dim might change
    constexpr int warp_group = get_group_size(head_dim);

    int lane = threadIdx.x % warp_group;
    int warp = threadIdx.x / warp_group;
    int row = blockDim.x / warp_group * blockIdx.x + warp; 

    int h = blockIdx.y;
    int b = blockIdx.z;

    unsigned int mask = __ballot_sync(0xffffffff, row < num_queries);

    if (row >= num_queries){
        return;
    }

    //dA not guaranteed to be contiguous
    dA += b * dA_stride.b + h * dA_stride.h;

    long long offset = b * num_heads + h;

    A += offset * num_queries * head_dim;

    out += offset * num_queries;

    float sum = 0.f;

    // better memory access pattern
    for(int i = lane ; i<head_dim; i+=warp_group){
        sum += static_cast<float>(A[row * head_dim + i]) * static_cast<float>(dA[row * dA_stride.qkv + i * dA_stride.hd]);
    }

    // same as cuda lecture, sum propogates to first lane
    for (int i = warp_group/ 2; i > 0; i /= 2) {
        sum += __shfl_down_sync(mask, sum, i, warp_group);
    }

    //only first lane writes final sum
    if(lane == 0){
        out[row] = sum;
    }
    
}


template <typename T, int head_dim>
__global__ void attention_backward_dq_badmem(
    const T* q,
    const T* k,
    const T* v,
    const T* dA,
    const float* D, // D: (B, H, num_queries)
    const float* lse, // lse: (B, H, num_queries)
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    Strides dA_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* out
){
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head
    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;
    dA += b * dA_stride.b + h * dA_stride.h;

    lse+= offset * num_queries;
    D += offset * num_queries;
    out += offset * num_queries * head_dim;

    // same as forward
    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    //gauranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    // query mask calc
    bool valid = row < num_queries;
    if (valid && q_valid) {
        valid = q_valid[row];
    }

    // skip fully masked queries 
    if (valid) {
        valid = lse[row] != -INFINITY;
    }

    // put into local mem
    float local_q[head_dim];
    float local_dA[head_dim];
    float local_lse;
    float local_D;

    if (valid) {
        // cache locally
        local_lse = lse[row];
        local_D = D[row];

        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // strided 
            local_q[i] = static_cast<float>(q[row * q_stride.qkv + i * q_stride.hd]) * scale;
            local_dA[i] = static_cast<float>(dA[row * dA_stride.qkv + i * dA_stride.hd]);
        }
    }

    __shared__ float shared_keys[TILE * head_dim];
    __shared__ float shared_values[TILE * head_dim];

    float acc[head_dim] = {0.f};

    for (int i = 0; i < num_keys; i+=TILE) {
        // cooperatively load 
        int size = min(TILE, num_keys - i) * head_dim;
        
        // loading
        for (int j = threadIdx.x; j< size; j+= blockDim.x){
            int key_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_keys[j] = static_cast<float>(k[i * k_stride.qkv + key_ind * k_stride.qkv + head_dim_ind * k_stride.hd]);
            shared_values[j] = static_cast<float>(v[i* v_stride.qkv + key_ind * v_stride.qkv + head_dim_ind * v_stride.hd]);
        }
        __syncthreads();


        // similar to forward 
        if (valid) {
            int keys = size / head_dim;
            for(int j = 0; j< keys; j++){

                // skip masked keys
                if(kv_valid && !kv_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)row * m_stride.q + (i + j) * m_stride.k]){
                    continue;
                }
                
                // standard backward prop of softmax (mostly ML stuff): goal is get dS short for dLdS
                float S = 0.f;
                float dP = 0.f;

                for(int k = 0; k<head_dim; k++){
                    S += local_q[k] * shared_keys[j * head_dim + k];
                    dP += local_dA[k] * shared_values[j * head_dim + k];
                }

                float P = exp2f(S * 1.4426950408889634f - local_lse);
                float dS = P * (dP - local_D);

                for(int k = 0; k<head_dim; k++){
                    acc[k] += shared_keys[j * head_dim + k] * dS * scale;
                }

            }
        }
        __syncthreads();
    }

    // add gradients
    if (row < num_queries) {
        for (int i=0; i<head_dim; i++){
            out[row * head_dim + i] = static_cast<T>(acc[i]);
        }
    }
}

template <typename T, int head_dim>
__global__ void attention_backward_dq(
    const T* q,
    const T* k,
    const T* v,
    const T* dA,
    float* D, // D: (B, H, num_queries)
    const float* lse, // lse: (B, H, num_queries)
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    Strides dA_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* out
){
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head
    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;
    dA += b * dA_stride.b + h * dA_stride.h;

    lse+= offset * num_queries;
    D += offset * num_queries;
    out += offset * num_queries * head_dim;

    // same as forward
    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    //gauranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }

    // query mask calc
    bool valid = row < num_queries;
    if (valid && q_valid) {
        valid = q_valid[row];
    }

    // skip fully masked queries 
    if (valid) {
        valid = lse[row] != -INFINITY;
    }

    // put into local mem
    float local_q[head_dim];
    float local_dA[head_dim];
    float local_lse;

    if (valid) {
        // cache locally
        local_lse = lse[row];

        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // strided 
            local_q[i] = static_cast<float>(q[row * q_stride.qkv + i * q_stride.hd]) * scale;
            local_dA[i] = static_cast<float>(dA[row * dA_stride.qkv + i * dA_stride.hd]);
        }
    }

    __shared__ float shared_keys[TILE * head_dim];
    __shared__ float shared_values[TILE * head_dim];

    // old was acc += P * (dP - D) * k;
    float accPdP[head_dim]= {0.f};
    float accP[head_dim]= {0.f};
    //multiply accD to accP after loop
    float accD = 0.f;

    for (int i = 0; i < num_keys; i+=TILE) {
        // cooperatively load 
        int size = min(TILE, num_keys - i) * head_dim;
        
        // loading
        for (int j = threadIdx.x; j< size; j+= blockDim.x){
            int key_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_keys[j] = static_cast<float>(k[i * k_stride.qkv + key_ind * k_stride.qkv + head_dim_ind * k_stride.hd]);
            shared_values[j] = static_cast<float>(v[i* v_stride.qkv + key_ind * v_stride.qkv + head_dim_ind * v_stride.hd]);
        }
        __syncthreads();


        // similar to forward 
        if (valid) {
            int keys = size / head_dim;
            for(int j = 0; j< keys; j++){

                // skip masked keys
                if(kv_valid && !kv_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)row * m_stride.q + (i + j) * m_stride.k]){
                    continue;
                }
                
                // standard backward prop of softmax (mostly ML stuff): goal is get dS short for dLdS
                float S = 0.f;
                float dP = 0.f;

                for(int k = 0; k<head_dim; k++){
                    S += local_q[k] * shared_keys[j * head_dim + k];
                    dP += local_dA[k] * shared_values[j * head_dim + k];
                }

                float P = exp2f(S * 1.4426950408889634f - local_lse);

                accD += P * dP;
                for(int k = 0; k<head_dim; k++){
                    accPdP[k] += P * dP * shared_keys[j * head_dim + k];
                    accP[k] += P * shared_keys[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    // add gradients
    if (row < num_queries) {
        for (int i=0; i<head_dim; i++){
            out[row * head_dim + i] = static_cast<T>((accPdP[i] - accP[i] * accD) * scale);
        }

        // write result to global mem
        D[row] = accD;
    }
}



template <typename T, int head_dim>
__global__ void attention_backward_dkv(
    const T* q,
    const T* k,
    const T* v,
    const T* dA,
    const float* D, // D: (B, H, num_queries)
    const float* lse, // lse: (B, H, num_queries)
    const bool* mask,
    const bool* q_valid,
    const bool* kv_valid,
    Strides q_stride,
    Strides k_stride,
    Strides v_stride,
    Strides dA_stride,
    MaskStrides m_stride,
    int num_queries,
    int num_keys,
    int num_heads,
    float scale,
    T* dk,
    T* dv
){
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;

    // calculate right memory accounting for batch and head
    long long offset = b * num_heads + h;

    // non contiguous mem
    q+= b * q_stride.b + h * q_stride.h;
    k+= b * k_stride.b + h * k_stride.h;
    v+= b * v_stride.b + h * v_stride.h;
    dA += b * dA_stride.b + h * dA_stride.h;

    lse+= offset * num_queries;
    D += offset * num_queries;
    dk += offset * num_keys * head_dim;
    dv += offset * num_keys * head_dim;

    // same as forward
    if(mask) {
        mask += (long long)b * m_stride.b;
    }
    //gauranteed contiguous
    if(q_valid) {
        q_valid += (long long)b * num_queries;
    }
    if(kv_valid) {
        kv_valid += (long long)b * num_keys;
    }


    //key mask calc
    bool valid = col < num_keys;

    if(valid && kv_valid){
        valid = kv_valid[col];
    }

    // put into local mem
    float local_k[head_dim];
    float local_v[head_dim];

    if (valid) {
        // scale calculated for us
        for (int i = 0; i < head_dim; i++) {
            // strided 
            local_k[i] = static_cast<float>(k[col * k_stride.qkv + i * k_stride.hd]);
            local_v[i] = static_cast<float>(v[col * v_stride.qkv + i * v_stride.hd]);
        }
    }

    __shared__ float shared_q[TILE * head_dim];
    __shared__ float shared_dA[TILE * head_dim];
    __shared__ float shared_lse[TILE];
    __shared__ float shared_D[TILE];

    float acc_dk[head_dim] = {0.f};
    float acc_dv[head_dim] = {0.f};

    for(int i =0 ; i<num_queries; i+=TILE){
        // cooperatively load 
        int size = min(TILE, num_queries - i);
        
        // loading 
        for (int j = threadIdx.x; j< size * head_dim; j+= blockDim.x){
            int q_ind = j / head_dim;
            int head_dim_ind = j % head_dim;

            shared_q[j] = static_cast<float>(q[i * q_stride.qkv + q_ind * q_stride.qkv + head_dim_ind * q_stride.hd]) * scale;
            shared_dA[j] = static_cast<float>(dA[i* dA_stride.qkv + q_ind * dA_stride.qkv + head_dim_ind * dA_stride.hd]);
            
        }
        for (int j = threadIdx.x; j<size; j+= blockDim.x){
            shared_lse[j] = static_cast<float>(lse[i+j]);
            shared_D[j] = static_cast<float>(D[i+j]);
        }
        __syncthreads();

        if (valid) {
            int queries = size;
            for(int j = 0; j< queries; j++){
                // skip masked queries
                if(q_valid && !q_valid[i+j]) {
                    continue;
                }

                // skip masked query key pairs
                if(mask && !mask[(long long)(i + j) * m_stride.q + col * m_stride.k]){
                    continue;
                }

                // skipped full masked queries
                if(shared_lse[j] == -INFINITY){
                    continue;
                }
                
                // standard backward prop of softmax (mostly ML stuff): goal is get dS short for dLdS
                float S = 0.f;
                float dP = 0.f;

                for(int k = 0; k < head_dim; k++){
                    S += local_k[k] * shared_q[j * head_dim + k];
                    dP += local_v[k] * shared_dA[j * head_dim + k];
                }

                float P = exp2f(S * 1.4426950408889634f -  shared_lse[j]);
                float dS = P * (dP - shared_D[j]);
                
                // add to accum
                for(int k = 0; k<head_dim; k++){
                    acc_dk[k] += shared_q[j * head_dim + k] * dS;
                    acc_dv[k] += P * shared_dA[j * head_dim + k];
                }
            }
        }
        __syncthreads();
    }

    if (col < num_keys) {
        for (int i=0; i<head_dim; i++){
            dk[col * head_dim + i] = static_cast<T>(acc_dk[i]);
            dv[col * head_dim + i] = static_cast<T>(acc_dv[i]);
        }
    }
}
