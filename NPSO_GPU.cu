#include <bits/stdc++.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

using namespace std;

#define rep(i,a,b,x) for(int i=a;i<=b;i+=x)
#define CUDA_CHECK(call) { cudaError_t err = call; if(err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); exit(1); } }

// Constants
int N = 100;
const double c1 = 1, c2 = 1;
double w = 1.01;
int T = 100;
const double para_disw = 1.0 / 400.0;
int n, m;

// Host data
vector<vector<int>> E;
vector<vector<int>> P;
vector<vector<int>> Pb;
vector<int> Pg;
vector<double> Q;
vector<double> Qb;
double Qg = 0;
vector<vector<double>> V;
vector<double> k;
vector<vector<long long>> dk;
vector<vector<long long>> lk;

// Device pointers
int *d_E_flat, *d_E_offsets;
int *d_P, *d_Pb, *d_Pg;
double *d_V;
double *d_k;
long long *d_dk, *d_lk;
double *d_Q;
curandState *d_randStates;

// Flatten adjacency list for GPU
vector<int> E_flat;
vector<int> E_offsets;

//=============================================================================
// CUDA KERNELS
//=============================================================================

__global__ void initCurand(curandState *states, unsigned long seed, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        curand_init(seed, idx, 0, &states[idx]);
    }
}

// Custom atomicAdd for long long (not natively supported on all architectures)
__device__ long long atomicAddLL(long long* address, long long val) {
    unsigned long long* address_as_ull = (unsigned long long*)address;
    unsigned long long old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, assumed + (unsigned long long)val);
    } while (assumed != old);
    return (long long)old;
}

// Kernel: Calculate dk and lk arrays
__global__ void calcDkLkKernel(int *P, double *k, int *E_flat, int *E_offsets,
                                long long *dk, long long *lk, int n) {
    int u = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (u > n) return;
    
    int comm = P[u];
    atomicAddLL(&dk[comm], (long long)k[u]);  // Changed from atomicAdd
    
    int start = E_offsets[u];
    int end = E_offsets[u + 1];
    
    for (int i = start; i < end; i++) {
        int v = E_flat[i];
        if (P[u] == P[v] && u < v) {
            atomicAddLL(&lk[comm], 1LL);  // Changed from atomicAdd
        }
    }
}

// Kernel: Compute modularity contribution per community
__global__ void modularityKernel(long long *dk, long long *lk, double *partial_Q,
                                  double m_val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > n) return;
    
    double two_m = 2.0 * m_val;
    double term1 = (double)lk[i] / m_val;
    double dk_norm = (double)dk[i] / two_m;
    partial_Q[i] = term1 - dk_norm * dk_norm;
}

// Kernel: Update velocities
__global__ void updateVelocityKernel(double *V, int *P, int *Pb, int *Pg,
                                      double *diffPb, double *diffPg,
                                      curandState *states, double c1, double c2,
                                      double disw, int n, int particle) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > n) return;
    
    int idx = particle * (n + 1) + i;
    curandState localState = states[i];
    
    double r1 = curand_uniform_double(&localState);
    double r2 = curand_uniform_double(&localState);
    
    double w_val = (V[idx] > 0) ? (1.0 - disw) : (1.0 + disw);
    V[idx] = w_val * V[idx] + c1 * r1 * diffPb[i] + c2 * r2 * diffPg[i];
    
    states[i] = localState;
}

// Kernel: Calculate similarity (Jaccard) between two partitions
__global__ void calcSimilarityKernel(int *P1, int *P2, int *cnt1, int *cnt2,
                                      double *result, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > n) return;
    
    int c1 = P1[i];
    int c2 = P2[i];
    
    // Count intersection (simplified - actual implementation needs atomic ops)
    int intersection = 0;
    for (int j = 1; j <= n; j++) {
        if (P1[j] == c1 && P2[j] == c2) {
            intersection++;
        }
    }
    
    result[i] = (double)intersection / (double)(cnt1[c1] + cnt2[c2] - intersection);
}

// Parallel reduction for modularity sum
__global__ void reduceSum(double *input, double *output, int n) {
    extern __shared__ double sdata[];
    
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    
    sdata[tid] = (i <= n) ? input[i] : 0.0;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(output, sdata[0]);
    }
}

//=============================================================================
// HOST FUNCTIONS
//=============================================================================

void flattenAdjacencyList() {
    E_offsets.resize(n + 2);
    E_offsets[0] = 0;
    E_offsets[1] = 0;
    
    for (int u = 1; u <= n; u++) {
        E_offsets[u + 1] = E_offsets[u] + E[u].size();
        for (int v : E[u]) {
            E_flat.push_back(v);
        }
    }
}

void initGPU() {
    flattenAdjacencyList();
    
    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_E_flat, E_flat.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_E_offsets, (n + 2) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_P, N * (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_Pb, N * (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_Pg, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_V, N * (n + 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_k, (n + 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_dk, N * (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_lk, N * (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_Q, (n + 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_randStates, (n + 1) * sizeof(curandState)));
    
    // Copy static data
    CUDA_CHECK(cudaMemcpy(d_E_flat, E_flat.data(), E_flat.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E_offsets, E_offsets.data(), (n + 2) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, k.data(), (n + 1) * sizeof(double), cudaMemcpyHostToDevice));
    
    // Initialize random states
    int blockSize = 256;
    int numBlocks = (n + blockSize) / blockSize;
    initCurand<<<numBlocks, blockSize>>>(d_randStates, time(NULL), n + 1);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void freeGPU() {
    cudaFree(d_E_flat);
    cudaFree(d_E_offsets);
    cudaFree(d_P);
    cudaFree(d_Pb);
    cudaFree(d_Pg);
    cudaFree(d_V);
    cudaFree(d_k);
    cudaFree(d_dk);
    cudaFree(d_lk);
    cudaFree(d_Q);
    cudaFree(d_randStates);
}

double modularityGPU(long long *h_dk, long long *h_lk) {
    int blockSize = 256;
    int numBlocks = (n + blockSize) / blockSize;
    
    long long *d_dk_temp, *d_lk_temp;
    double *d_partial_Q, *d_result;
    
    CUDA_CHECK(cudaMalloc(&d_dk_temp, (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_lk_temp, (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_partial_Q, (n + 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_result, sizeof(double)));
    
    CUDA_CHECK(cudaMemcpy(d_dk_temp, h_dk, (n + 1) * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lk_temp, h_lk, (n + 1) * sizeof(long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_result, 0, sizeof(double)));
    
    modularityKernel<<<numBlocks, blockSize>>>(d_dk_temp, d_lk_temp, d_partial_Q, (double)m, n);
    reduceSum<<<numBlocks, blockSize, blockSize * sizeof(double)>>>(d_partial_Q, d_result, n);
    
    double result;
    CUDA_CHECK(cudaMemcpy(&result, d_result, sizeof(double), cudaMemcpyDeviceToHost));
    
    cudaFree(d_dk_temp);
    cudaFree(d_lk_temp);
    cudaFree(d_partial_Q);
    cudaFree(d_result);
    
    return result;
}

void caldklkGPU(int *h_P, long long *h_dk, long long *h_lk, int particle_idx) {
    int blockSize = 256;
    int numBlocks = (n + blockSize) / blockSize;
    
    int *d_P_temp;
    long long *d_dk_temp, *d_lk_temp;
    
    CUDA_CHECK(cudaMalloc(&d_P_temp, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_dk_temp, (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMalloc(&d_lk_temp, (n + 1) * sizeof(long long)));
    
    CUDA_CHECK(cudaMemcpy(d_P_temp, h_P, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dk_temp, 0, (n + 1) * sizeof(long long)));
    CUDA_CHECK(cudaMemset(d_lk_temp, 0, (n + 1) * sizeof(long long)));
    
    calcDkLkKernel<<<numBlocks, blockSize>>>(d_P_temp, d_k, d_E_flat, d_E_offsets,
                                              d_dk_temp, d_lk_temp, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaMemcpy(h_dk, d_dk_temp, (n + 1) * sizeof(long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_lk, d_lk_temp, (n + 1) * sizeof(long long), cudaMemcpyDeviceToHost));
    
    cudaFree(d_P_temp);
    cudaFree(d_dk_temp);
    cudaFree(d_lk_temp);
}

// Keep original CPU functions for parts that are hard to parallelize
// ... (include LAR_rand, decoding, localSearch, etc. from original code)

random_device rd;
mt19937 gen(rd());

void LAR_rand(vector<vector<int>> &a) {
    rep(u, 1, n, 1) {
        if (!E[u].size()) continue;
        uniform_int_distribution<int> disv(0, E[u].size() - 1);
        int v = E[u][disv(gen)];
        a[u].push_back(v);
        a[v].push_back(u);
    }
}

vector<int> decoding(vector<vector<int>>& a) {
    bool dd[n + 1] = {};
    static vector<int> q;
    vector<int> l(n + 1);
    int cnt = 0;

    rep(i, 1, n, 1)
        if (!dd[i]) {
            ++cnt;
            q.clear();
            q.reserve(n);
            int head = 0;
            q.push_back(i);
            dd[i] = true;
            while (head < q.size()) {
                int u = q[head++];
                l[u] = cnt;
                const auto& neighbors = a[u];
                for (int v : neighbors)
                    if (!dd[v]) {
                        dd[v] = true;
                        q.push_back(v);
                    }
            }
        }
    return l;
}

void caldklk(vector<int> &p, vector<long long> &dk, vector<long long> &lk) {
    caldklkGPU(p.data(), dk.data(), lk.data(), 0);
}

double modularity(vector<long long>& dk, vector<long long>& lk) {
    return modularityGPU(dk.data(), lk.data());
}

void initialization() {
    rep(i, 1, N, 1) {
        vector<vector<int>> a(n + 1);
        LAR_rand(a);
        P[i] = decoding(a);
        dk[i].resize(n + 1, 0);
        lk[i].resize(n + 1, 0);
        caldklk(P[i], dk[i], lk[i]);
        Q[i] = modularity(dk[i], lk[i]);
        Pb[i] = P[i];
        Qb[i] = Q[i];
        if (Qb[i] > Qg) {
            Qg = Qb[i];
            Pg = Pb[i];
        }
    }
}

int main() {
    clock_t tStart = clock();
    
    freopen("/home/vhaohao/hao/nckh/dataset-community/amazon.txt", "r", stdin);
    cin >> n >> m;

    E.resize(n + 1);
    k.resize(n + 1, 0);
    V.resize(N + 1, vector<double>(n + 1, -1));
    P.resize(N + 1);
    Pb.resize(N + 1);
    Q.resize(N + 1, 0);
    Qb.resize(N + 1, 0);
    dk.resize(N + 1);
    lk.resize(N + 1);

    int u, v;
    rep(i, 1, m, 1) {
        cin >> u >> v;
        E[u].push_back(v);
        E[v].push_back(u);
        k[u]++; k[v]++;
    }

    initGPU();
    
    // Run NPSO with GPU acceleration
    initialization();
    // ... rest of NPSO logic
    
    freeGPU();
    
    printf("Time: %.2fs\n", (double)(clock() - tStart) / CLOCKS_PER_SEC);
    return 0;
}