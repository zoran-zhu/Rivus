#pragma once

#include <cassert>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace rivus {

// Wire-stable RPC v1 error codes: append new enumerators only, never reorder or renumber.
enum class ErrorCode : uint32_t {
    kOk = 0,
    kInvalidArgument = 1,
    kNotFound = 2,
    kOutOfBounds = 3,
    kEpochMismatch = 4,
    kResourceExhausted = 5,
    kTransferFailed = 6,
    kCancelled = 7,
    kTimeout = 8,
    kRpcError = 9,
    kInternal = 10,
};

inline const char* ErrorCodeToString(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::kOk:
            return "OK";
        case ErrorCode::kInvalidArgument:
            return "INVALID_ARGUMENT";
        case ErrorCode::kNotFound:
            return "NOT_FOUND";
        case ErrorCode::kOutOfBounds:
            return "OUT_OF_BOUNDS";
        case ErrorCode::kEpochMismatch:
            return "EPOCH_MISMATCH";
        case ErrorCode::kResourceExhausted:
            return "RESOURCE_EXHAUSTED";
        case ErrorCode::kTransferFailed:
            return "TRANSFER_FAILED";
        case ErrorCode::kCancelled:
            return "CANCELLED";
        case ErrorCode::kTimeout:
            return "TIMEOUT";
        case ErrorCode::kRpcError:
            return "RPC_ERROR";
        case ErrorCode::kInternal:
            return "INTERNAL";
    }
    return "UNKNOWN";
}

class Status {
public:
    Status() = default;
    Status(ErrorCode code, std::string message = {}) : code_(code), message_(std::move(message)) {}

    static Status Ok() { return Status(); }
    static Status Error(ErrorCode code, std::string message = {}) {
        return Status(code, std::move(message));
    }

    bool ok() const noexcept { return code_ == ErrorCode::kOk; }
    explicit operator bool() const noexcept { return ok(); }
    ErrorCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }

private:
    ErrorCode code_ = ErrorCode::kOk;
    std::string message_;
};

template <typename T>
class Expected {
    static_assert(!std::is_same_v<std::decay_t<T>, Status>, "Expected<Status> is not allowed");

public:
    Expected(const T& value) : storage_(value) {}
    Expected(T&& value) : storage_(std::move(value)) {}
    Expected(const Status& status) : storage_(status) { assert(!status.ok()); }
    Expected(Status&& status) : storage_(std::move(status)) {
        assert(!std::get<Status>(storage_).ok());
    }
    Expected(ErrorCode code, std::string message = {})
        : storage_(Status(code, std::move(message))) {
        assert(code != ErrorCode::kOk);
    }

    bool has_value() const noexcept { return std::holds_alternative<T>(storage_); }
    explicit operator bool() const noexcept { return has_value(); }

    T& value() & { return std::get<T>(storage_); }
    const T& value() const& { return std::get<T>(storage_); }
    T&& value() && { return std::get<T>(std::move(storage_)); }

    T& operator*() & { return value(); }
    const T& operator*() const& { return value(); }
    T* operator->() { return &value(); }
    const T* operator->() const { return &value(); }

    const Status& status() const noexcept {
        static const Status kOk = Status::Ok();
        return has_value() ? kOk : std::get<Status>(storage_);
    }
    ErrorCode error() const noexcept {
        return has_value() ? ErrorCode::kOk : std::get<Status>(storage_).code();
    }

private:
    std::variant<T, Status> storage_;
};

}  // namespace rivus
