#pragma once

#include <cstddef>
#include <vector>
#include <cassert>

namespace nn {

    using Scalar = float;

    class Tensor {
        public:
            // constructors and possible overloads
            Tensor() = default;
            Tensor(std::size_t rows, std::size_t cols);
            Tensor(std::size_t rows, std::size_t cols, Scalar fill);

            // values and properties
            std::size_t rows() const noexcept {return rows_;};
            std::size_t cols() const noexcept {return cols_;};
            std::size_t size() const noexcept {return rows_*cols_;};
    
            Scalar&         operator()(std::size_t i, std::size_t j) noexcept
                { return data_[i * cols_ + j]; }
            const Scalar&   operator()(std::size_t i, std::size_t j) const noexcept
                { return data_[i * cols_ + j]; }

            Scalar*         data() noexcept         { return data_.data(); }
            const Scalar*   data() const noexcept   { return data_.data(); }

            void fill(Scalar v) noexcept;

        private:
            std::size_t rows_ = 0;
            std::size_t cols_ = 0;
            std::vector<Scalar> data_;
    };
} // namespace nn
