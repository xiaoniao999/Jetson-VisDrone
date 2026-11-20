#pragma once

#include <filesystem>
#include <fstream>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>

namespace jetson_visdrone {

// Single-writer line log: active file + two retained segments, all capped.
// Rotation happens only between records. CSV headers are repeated in each part.
// limit=0 preserves the finite-run full-log mode. The line assembly buffer is
// independently capped, so a missing newline cannot grow process memory forever.
class LogBuffer : public std::streambuf {
  public:
    LogBuffer(std::filesystem::path path, std::size_t limit, bool csv)
        : path_(std::move(path)), limit_(limit), csv_(csv) {
        open();
    }
    ~LogBuffer() override {
        try {
            sync();
            metadata();
        } catch (...) { /* Explicit flush reports I/O errors. */
        }
    }

  protected:
    std::streamsize xsputn(const char *data, std::streamsize count) override {
        for (std::streamsize i = 0; i < count; ++i) {
            line_.push_back(data[i]);
            if (line_.size() > 256 * 1024)
                throw std::runtime_error("Log record exceeds 256 KiB");
            if (data[i] == '\n')
                commit();
        }
        return count;
    }
    int overflow(int value) override {
        if (traits_type::eq_int_type(value, traits_type::eof()))
            return traits_type::not_eof(value);
        char character = traits_type::to_char_type(value);
        xsputn(&character, 1);
        return value;
    }
    int sync() override {
        file_.flush();
        return 0;
    }

  private:
    void open() {
        file_.open(path_, std::ios::out | std::ios::trunc);
        file_.exceptions(std::ios::badbit | std::ios::failbit);
        bytes_ = 0;
    }
    void metadata() {
        if (!limit_)
            return;
        std::ofstream meta(path_.string() + ".rotation.json");
        meta.exceptions(std::ios::badbit | std::ios::failbit);
        meta << "{\"segment_limit_bytes\":" << limit_
             << ",\"retained_segments\":3,\"rotations\":" << rotations_
             << ",\"data_records_written\":" << records_
             << ",\"total_record_bytes_written\":" << total_bytes_ << "}\n";
    }
    void rotate() {
        file_.close();
        const auto older = path_.string() + ".2";
        const auto recent = path_.string() + ".1";
        std::filesystem::remove(older);
        if (std::filesystem::exists(recent))
            std::filesystem::rename(recent, older);
        std::filesystem::rename(path_, recent);
        open();
        if (csv_) {
            file_ << header_;
            bytes_ += header_.size();
        }
        ++rotations_;
        metadata();
    }
    void commit() {
        const bool first_header = csv_ && header_.empty();
        if (limit_ && line_.size() + (first_header ? 0 : header_.size()) > limit_)
            throw std::runtime_error("Log segment too small for a complete record");
        if (limit_ && bytes_ + line_.size() > limit_)
            rotate();
        file_ << line_;
        bytes_ += line_.size();
        if (first_header)
            header_ = line_;
        else {
            ++records_;
            total_bytes_ += line_.size();
        }
        line_.clear();
    }

    std::filesystem::path path_;
    std::size_t limit_, bytes_ = 0;
    bool csv_;
    std::ofstream file_;
    std::string line_, header_;
    std::uint64_t records_ = 0, rotations_ = 0, total_bytes_ = 0;
};

class LogFile : public std::ostream {
  public:
    LogFile(const std::filesystem::path &path, std::size_t limit = 0, bool csv = true)
        : std::ostream(nullptr), buffer_(path, limit, csv) {
        rdbuf(&buffer_);
        exceptions(std::ios::badbit | std::ios::failbit);
    }

  private:
    LogBuffer buffer_;
};

} // namespace jetson_visdrone
