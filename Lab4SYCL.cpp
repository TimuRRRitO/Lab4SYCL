#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cmath>

void vectorAddCPU(const std::vector<float>& A, const std::vector<float>& B,
    std::vector<float>& C, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        C[i] = A[i] + B[i];
    }
}

void task1_vectorAddition(sycl::queue& q) {
    std::cout << "\n=== TASK 1: Parallel Vector Addition ===" << std::endl;

    const size_t N = 100000000;
    std::vector<float> h_A(N), h_B(N), h_C_cpu(N), h_C_gpu(N);

    for (size_t i = 0; i < N; ++i) {
        h_A[i] = static_cast<float>(i);
        h_B[i] = static_cast<float>(i * 2);
    }

    auto cpu_start = std::chrono::high_resolution_clock::now();
    vectorAddCPU(h_A, h_B, h_C_cpu, N);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_time = cpu_end - cpu_start;

    {
        sycl::buffer<float> bufA(h_A.data(), sycl::range<1>(N));
        sycl::buffer<float> bufB(h_B.data(), sycl::range<1>(N));
        sycl::buffer<float> bufC(h_C_gpu.data(), sycl::range<1>(N));

        auto gpu_start = std::chrono::high_resolution_clock::now();

        q.submit([&](sycl::handler& h) {
            auto accA = bufA.get_access<sycl::access::mode::read>(h);
            auto accB = bufB.get_access<sycl::access::mode::read>(h);
            auto accC = bufC.get_access<sycl::access::mode::write>(h);

            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
                accC[idx] = accA[idx] + accB[idx];
                });
            }).wait();

        auto gpu_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> gpu_time = gpu_end - gpu_start;

        std::cout << "CPU time: " << cpu_time.count() << " s" << std::endl;
        std::cout << "GPU time: " << gpu_time.count() << " s" << std::endl;
        std::cout << "Speedup: " << cpu_time.count() / gpu_time.count() << "x" << std::endl;
    }

    bool correct = true;
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(h_C_cpu[i] - h_C_gpu[i]) > 1e-5f) {
            correct = false;
            break;
        }
    }
    std::cout << "Results " << (correct ? "match" : "do not match") << std::endl;
}

void increaseBrightnessCPU(const std::vector<unsigned char>& input,
    std::vector<unsigned char>& output,
    int size, int delta) {
    for (int i = 0; i < size; ++i) {
        int newValue = input[i] + delta;
        output[i] = (newValue > 255) ? 255 : static_cast<unsigned char>(newValue);
    }
}

void task2_brightnessIncrease(sycl::queue& q) {
    std::cout << "\n=== TASK 2: Image Brightness Increase ===" << std::endl;

    const int WIDTH = 8192;
    const int HEIGHT = 8192;
    const int SIZE = WIDTH * HEIGHT;
    const int BRIGHTNESS_DELTA = 50;

    std::vector<unsigned char> h_input(SIZE);
    std::vector<unsigned char> h_output_cpu(SIZE);
    std::vector<unsigned char> h_output_gpu(SIZE);

    std::mt19937 gen(42);
    std::uniform_int_distribution<> dis(0, 205);

    for (int i = 0; i < SIZE; ++i) {
        h_input[i] = static_cast<unsigned char>(dis(gen));
    }

    auto cpu_start = std::chrono::high_resolution_clock::now();
    increaseBrightnessCPU(h_input, h_output_cpu, SIZE, BRIGHTNESS_DELTA);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> cpu_time = cpu_end - cpu_start;

    {
        sycl::buffer<unsigned char> bufInput(h_input.data(), sycl::range<1>(SIZE));
        sycl::buffer<unsigned char> bufOutput(h_output_gpu.data(), sycl::range<1>(SIZE));

        auto gpu_start = std::chrono::high_resolution_clock::now();

        q.submit([&](sycl::handler& h) {
            auto accInput = bufInput.get_access<sycl::access::mode::read>(h);
            auto accOutput = bufOutput.get_access<sycl::access::mode::write>(h);

            h.parallel_for(sycl::range<2>(HEIGHT, WIDTH), [=](sycl::id<2> idx) {
                int row = idx[0];
                int col = idx[1];
                int index = row * WIDTH + col;

                int newValue = accInput[index] + BRIGHTNESS_DELTA;
                accOutput[index] = (newValue > 255) ? 255 : static_cast<unsigned char>(newValue);
                });
            }).wait();

        auto gpu_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> gpu_time = gpu_end - gpu_start;

        std::cout << "CPU time: " << cpu_time.count() << " s" << std::endl;
        std::cout << "GPU time: " << gpu_time.count() << " s" << std::endl;
        std::cout << "Speedup: " << cpu_time.count() / gpu_time.count() << "x" << std::endl;
    }

    bool correct = true;
    for (int i = 0; i < SIZE; ++i) {
        if (h_output_cpu[i] != h_output_gpu[i]) {
            correct = false;
            break;
        }
    }
    std::cout << "Results " << (correct ? "match" : "do not match") << std::endl;
}

int main() {
    try {
        sycl::queue q(sycl::default_selector_v);

        std::cout << "Device: "
            << q.get_device().get_info<sycl::info::device::name>() << std::endl;

        task1_vectorAddition(q);
        task2_brightnessIncrease(q);

        std::cout << "\n=== All tasks completed ===" << std::endl;

    }
    catch (const sycl::exception& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}