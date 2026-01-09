#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/cudaarithm.hpp>


int main() {

    // Try to open webcam (try index 0, then 5 as seen in your previous code)
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cout << "Camera 0 not found, trying camera 5..." << std::endl;
        cap.open(5);
    }
    
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open any webcam." << std::endl;
        return -1;
    }

    cv::Mat frame;
    cv::Mat cpu_edge_result;
    cv::Mat gpu_edge_result_downloaded;

    // --- CUDA Filters (Initialize pointers once to avoid overhead in loop) ---
    // Note: Sizes depend on frame size, we initialize them in the loop if needed or check emptiness
    cv::Ptr<cv::cuda::Filter> gaussianFilter;
    cv::Ptr<cv::cuda::Filter> erodeFilter;
    cv::Ptr<cv::cuda::Filter> dilateFilter;
    cv::Ptr<cv::cuda::CannyEdgeDetector> cannyDetector = cv::cuda::createCannyEdgeDetector(50, 150);

    // GPU Memory Buffers
    cv::cuda::GpuMat d_frame, d_gray, d_equalized, d_blurred, d_morph_temp, d_morph, d_edges;

    std::cout << "Starting processing loop. Press 'q' to exit." << std::endl;

    while (true) {
        cap >> frame;
        if (frame.empty()) {
            std::cerr << "Error: Captured frame is empty!" << std::endl;
            break;
        }

        try {
            // =================================================================================
            // 1. CPU Pipeline
            // =================================================================================
        int64 start_cpu = cv::getTickCount();
        
        cv::Mat gray_cpu, equalized_cpu, blurred_cpu, morph_cpu, edges_cpu;

        // a. Grayscale
        cv::cvtColor(frame, gray_cpu, cv::COLOR_BGR2GRAY);

        // b. Histogram Equalization
        cv::equalizeHist(gray_cpu, equalized_cpu);

        // c. Gaussian Blur
        cv::GaussianBlur(equalized_cpu, blurred_cpu, cv::Size(5, 5), 1.5);

        // d. Morphological Operations (Erosion followed by Dilation = Opening)
        cv::Mat element = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::erode(blurred_cpu, morph_cpu, element);
        cv::dilate(morph_cpu, morph_cpu, element);

        // e. Canny Edge Detection
        cv::Canny(morph_cpu, edges_cpu, 50, 150);

        double time_cpu = (double)(cv::getTickCount() - start_cpu) / cv::getTickFrequency();
        cpu_edge_result = edges_cpu;

        // =================================================================================
        // 2. GPU Pipeline (GPU-only pipeline)
        // =================================================================================
        int64 start_gpu = cv::getTickCount();

        // 2.1 Upload (CPU -> GPU)
        d_frame.upload(frame);

        // 2.2 Preprocessing on GPU
        
        // a. Grayscale
        cv::cuda::cvtColor(d_frame, d_gray, cv::COLOR_BGR2GRAY);

        // b. Histogram Equalization
        cv::cuda::equalizeHist(d_gray, d_equalized);

        // c. Gaussian Blur
        // Create filter only once or if size changes
        if (gaussianFilter.empty()) {
            gaussianFilter = cv::cuda::createGaussianFilter(d_equalized.type(), d_equalized.type(), cv::Size(5, 5), 1.5);
        }
        gaussianFilter->apply(d_equalized, d_blurred);

        // d. Morphological Operations
        if (erodeFilter.empty()) {
            erodeFilter = cv::cuda::createMorphologyFilter(cv::MORPH_ERODE, d_blurred.type(), cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
        }
        erodeFilter->apply(d_blurred, d_morph_temp);

        if (dilateFilter.empty()) {
            dilateFilter = cv::cuda::createMorphologyFilter(cv::MORPH_DILATE, d_morph_temp.type(), cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
        }
        dilateFilter->apply(d_morph_temp, d_morph);

        // e. Canny Edge Detection
        cannyDetector->detect(d_morph, d_edges);

        // 2.3 Download (GPU -> CPU) - Only at the very end for visualization
        d_edges.download(gpu_edge_result_downloaded);

        double time_gpu = (double)(cv::getTickCount() - start_gpu) / cv::getTickFrequency();

        // =================================================================================
        // Visualization
        // =================================================================================
        
        // Draw info on CPU result
        cv::putText(cpu_edge_result, "CPU Pipeline", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255), 2);
        cv::putText(cpu_edge_result, "Time: " + std::to_string(time_cpu * 1000.0) + " ms", cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255), 2);
        cv::putText(cpu_edge_result, "FPS: " + std::to_string(1.0 / time_cpu), cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255), 2);

        // Draw info on GPU result
        cv::putText(gpu_edge_result_downloaded, "GPU Pipeline", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255), 2);
        cv::putText(gpu_edge_result_downloaded, "Time: " + std::to_string(time_gpu * 1000.0) + " ms", cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255), 2);
        cv::putText(gpu_edge_result_downloaded, "FPS: " + std::to_string(1.0 / time_gpu), cv::Point(10, 90), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255), 2);

        cv::imshow("CPU Result", cpu_edge_result);
        cv::imshow("GPU Result", gpu_edge_result_downloaded);

        if (cv::waitKey(1) == 'q') break;
        
        } catch (const cv::Exception& e) {
            std::cerr << "OpenCV Error: " << e.what() << std::endl;
            break;
        } catch (const std::exception& e) {
            std::cerr << "Standard Error: " << e.what() << std::endl;
            break;
        } catch (...) {
            std::cerr << "Unknown Error occurred." << std::endl;
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
