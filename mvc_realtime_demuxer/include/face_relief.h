#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

class DepthEngine;

// Inference reads the same CHW image as the depth head. No face pixels or
// identity data are retained. The worker applies observations in PTS order.
class FaceRelief {
public:
    static constexpr int kPoints = 468;
    struct Point { float x, y, z; };
    // A previous crop can seed a fresh mesh inference when the detector
    // momentarily fails. No previous Z or XY is used as the new observation.
    struct Hint {
        float x = 0, y = 0, side = 0, cs = 1, sn = 0;
    };
    struct Observation {
        Hint roi;
        std::array<Point, kPoints> points{};
        float cx = 0, cy = 0, size = 0, score = 0, ms = 0;
    };
    struct Result {
        float convergence, anchor = 0, score = 0, ms = 0;
        bool tracked = false;
    };

    FaceRelief() = default;
    ~FaceRelief();
    FaceRelief(const FaceRelief&) = delete;
    FaceRelief& operator=(const FaceRelief&) = delete;
    void open(DepthEngine& engine, const std::wstring& model, const std::wstring& ort);
    int model_points() const { return count_; }
    Hint hint(double pts) const;
    Observation observe(const float* chw, int w, int h, float aspect, Hint hint) const;
    Result apply(const Observation& face, std::vector<uint16_t>& depth,
                 int w, int h, double pts, bool reset, float convergence);

private:
    bool run(struct OrtSession* session, std::vector<float>& pixels, int side,
             float* first, size_t nfirst, float* second, size_t nsecond) const;

    const struct OrtApi* api_ = nullptr;
    struct OrtMemoryInfo* memory_ = nullptr;
    struct OrtSession* detector_ = nullptr;
    struct OrtSession* mesh_ = nullptr;
    int count_ = 0;

    // Persistent state belongs only to apply(), never to concurrent observe().
    Hint hint_{};
    double last_pts_ = -1;
    float last_x_ = 0, last_y_ = 0, last_size_ = 0;
    float anchor_ = 0, focus_ = 0, weight_ = 0;
    std::array<float, kPoints> relative_{};
    std::vector<float> zbuffer_;
};
