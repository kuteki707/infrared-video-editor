#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <motioncam/Decoder.hpp>

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

class NativeDecoder {
public:
    explicit NativeDecoder(const std::string& path)
        : mDecoder(std::make_unique<motioncam::Decoder>(path)) {
        mTimestamps = mDecoder->getFrames();
        mContainerMetadataJson = mDecoder->getContainerMetadata().dump();
    }

    void close() {
        std::lock_guard<std::mutex> lock(mMutex);
        mDecoder.reset();
    }

    bool is_open() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mDecoder != nullptr;
    }

    std::string container_metadata_json() const {
        return mContainerMetadataJson;
    }

    std::vector<int64_t> frame_timestamps() const {
        return mTimestamps;
    }

    size_t frame_count() const {
        return mTimestamps.size();
    }

    int audio_sample_rate() const {
        std::lock_guard<std::mutex> lock(mMutex);
        ensure_open();
        try {
            return mDecoder->audioSampleRateHz();
        } catch (...) {
            return 0;
        }
    }

    int audio_channels() const {
        std::lock_guard<std::mutex> lock(mMutex);
        ensure_open();
        try {
            return mDecoder->numAudioChannels();
        } catch (...) {
            return 0;
        }
    }

    std::string load_frame_metadata_json(size_t index) {
        if (index >= mTimestamps.size()) {
            throw std::out_of_range("Frame index out of range");
        }
        nlohmann::json meta;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mMutex);
            ensure_open();
            mDecoder->loadFrameMetadata(mTimestamps[index], meta);
        }
        return meta.dump();
    }

    std::pair<py::array_t<uint16_t>, std::string> load_frame(size_t index) {
        if (index >= mTimestamps.size()) {
            throw std::out_of_range("Frame index out of range");
        }

        std::vector<uint8_t> rawBytes;
        nlohmann::json meta;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mMutex);
            ensure_open();
            mDecoder->loadFrame(mTimestamps[index], rawBytes, meta);
        }

        const int width = meta.at("width").get<int>();
        const int height = meta.at("height").get<int>();
        const size_t expectedBytes =
            static_cast<size_t>(width) * static_cast<size_t>(height) * sizeof(uint16_t);
        if (rawBytes.size() != expectedBytes) {
            throw std::runtime_error("Decoded frame size mismatch");
        }

        py::array_t<uint16_t> arr({height, width});
        std::memcpy(arr.mutable_data(), rawBytes.data(), expectedBytes);
        return {std::move(arr), meta.dump()};
    }

    std::vector<std::pair<int64_t, py::array_t<int16_t>>> load_audio_chunks() {
        std::vector<motioncam::AudioChunk> chunks;
        int channels = 0;
        {
            py::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(mMutex);
            ensure_open();
            try {
                channels = mDecoder->numAudioChannels();
            } catch (...) {
                channels = 0;
            }
            if (channels > 0) {
                mDecoder->loadAudio(chunks);
            }
        }

        std::vector<std::pair<int64_t, py::array_t<int16_t>>> out;
        out.reserve(chunks.size());
        for (const auto& chunk : chunks) {
            const auto& samples = chunk.second;
            if (channels > 1 && (samples.size() % static_cast<size_t>(channels) == 0)) {
                const ssize_t numFrames =
                    static_cast<ssize_t>(samples.size() / static_cast<size_t>(channels));
                py::array_t<int16_t> arr({numFrames, static_cast<ssize_t>(channels)});
                std::memcpy(
                    arr.mutable_data(),
                    samples.data(),
                    samples.size() * sizeof(int16_t));
                out.emplace_back(chunk.first, std::move(arr));
            } else {
                const ssize_t n = static_cast<ssize_t>(samples.size());
                py::array_t<int16_t> arr({n, static_cast<ssize_t>(1)});
                std::memcpy(
                    arr.mutable_data(),
                    samples.data(),
                    samples.size() * sizeof(int16_t));
                out.emplace_back(chunk.first, std::move(arr));
            }
        }
        return out;
    }

private:
    void ensure_open() const {
        if (!mDecoder) {
            throw std::runtime_error("Decoder is closed");
        }
    }

    mutable std::mutex mMutex;
    std::unique_ptr<motioncam::Decoder> mDecoder;
    std::vector<int64_t> mTimestamps;
    std::string mContainerMetadataJson;
};

} // namespace

PYBIND11_MODULE(_mcraw_native, m) {
    m.doc() = "Native C++ MotionCam RAW (.mcraw) decoder bindings";

    py::class_<NativeDecoder>(m, "NativeDecoder")
        .def(py::init<const std::string&>(), py::arg("path"))
        .def("close", &NativeDecoder::close)
        .def("is_open", &NativeDecoder::is_open)
        .def("container_metadata_json", &NativeDecoder::container_metadata_json)
        .def("frame_timestamps", &NativeDecoder::frame_timestamps)
        .def("frame_count", &NativeDecoder::frame_count)
        .def("audio_sample_rate", &NativeDecoder::audio_sample_rate)
        .def("audio_channels", &NativeDecoder::audio_channels)
        .def("load_frame_metadata_json", &NativeDecoder::load_frame_metadata_json, py::arg("index"))
        .def("load_frame", &NativeDecoder::load_frame, py::arg("index"))
        .def("load_audio_chunks", &NativeDecoder::load_audio_chunks);
}
