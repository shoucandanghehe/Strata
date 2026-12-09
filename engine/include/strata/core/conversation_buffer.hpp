#pragma once

#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/kv_chunks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::core {

namespace conversation_buffer_detail {
// Where a segment's bytes come from: the process-wide segment pool (STRATA_PARK_SEGPOOL_MIB, conversation_segment_pool.hpp)
// when one is installed and has a free run for it, else ::operator new as always.  The pool decides by pointer on the way
// back, so allocate and deallocate always agree.
inline void* segment_alloc(size_t bytes) {
    if (SegmentPool* pool = segment_pool())
        if (void* p = pool->allocate(bytes)) return p;
    return ::operator new(bytes);
}
inline void segment_free(void* p, size_t bytes) noexcept {
    if (SegmentPool* pool = segment_pool())
        if (pool->deallocate(p, bytes)) return;
    ::operator delete(p);
}
}   // namespace conversation_buffer_detail

// Snapshot-owned segments, optionally preceded by immutable host KV chunks, or a wholly borrowed buffer.
// Only the private segments use the SegmentPool; shared aliases are pinned, borrowed aliases are not.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)),
          aliases_(std::move(other.aliases_)), alias_bytes_(std::exchange(other.alias_bytes_, 0)),
          alias_chunk_bytes_(std::exchange(other.alias_chunk_bytes_, 0)),
          alias_owner_(std::move(other.alias_owner_)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        aliases_ = std::move(other.aliases_);
        alias_bytes_ = std::exchange(other.alias_bytes_, 0);
        alias_chunk_bytes_ = std::exchange(other.alias_chunk_bytes_, 0);
        alias_owner_ = std::move(other.alias_owner_);
        return *this;
    }

    size_t size() const { return alias_bytes_ + size_; }
    bool empty() const { return size() == 0; }
    size_t segment_count() const { return segments_.size(); }
    size_t shared_size() const { return alias_bytes_; }
    const KvChunkMap::Prefix* shared_owner() const { return alias_owner_.get(); }
    void prepend_shared(std::shared_ptr<const KvChunkMap::Prefix> owner,
                        std::vector<const uint8_t*> chunks, size_t chunk_bytes) {
        alias_bytes_ = chunks.size() * chunk_bytes;
        alias_chunk_bytes_ = chunk_bytes;
        aliases_ = std::move(chunks);
        alias_owner_ = std::move(owner);
    }
    // Replace the whole buffer with chunks in logical order covering exactly `bytes` (the last may be short).
    // The caller keeps them alive. As with a shared prefix, a later write materializes the aliased bytes.
    void borrow_chunks(std::vector<const uint8_t*> chunks, size_t chunk_bytes, size_t bytes) {
        *this = ConversationBuffer{};
        aliases_ = std::move(chunks);
        alias_chunk_bytes_ = chunk_bytes;
        alias_bytes_ = bytes;
    }
    void drop_shared_prefix() {
        std::vector<const uint8_t*>().swap(aliases_);
        alias_bytes_ = alias_chunk_bytes_ = 0;
        alias_owner_.reset();
    }
    size_t bytes() const {
        return private_bytes() + aliases_.capacity() * sizeof(const uint8_t*);
    }
    // Peak for resizing the private tail after dropping its old aliases.
    size_t private_allocation_peak(size_t n) const {
        return owned_allocation_peak(n, private_bytes(), size_, segments_.size(), segments_.capacity(),
                                     segments_.empty() ? 0 : segments_.back().capacity(),
                                     segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size());
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        if (!alias_bytes_) return private_allocation_peak(n);
        // A mutable resize must first own the old logical extent.
        const size_t held = size(), count = held / segment_bytes + (held % segment_bytes != 0);
        size_t total = bytes();
        if (!add(total, held) || count > SIZE_MAX / sizeof(Segment) ||
            !add(total, count * sizeof(Segment))) return SIZE_MAX;
        return owned_allocation_peak(n, total, held, count, count,
                                     held % segment_bytes ? held % segment_bytes : segment_bytes, 0);
    }
private:
    size_t private_bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
    static size_t owned_allocation_peak(size_t n, size_t total, size_t held, size_t count, size_t capacity,
                                        size_t previous, size_t spare) {
        if (n <= held) return total;
        const size_t extra = n - held - std::min(n - held, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes : previous, held != 0, held)))
            return SIZE_MAX;
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > capacity &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
public:
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    void resize_impl(size_t n, const uint8_t* value) {
        materialize();
        if (n > size_) {
            const size_t held = size_;
            const bool growing = held != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                if (value) segments_.back().resize(segments_.back().size() + extend, *value);
                else segments_.back().resize(segments_.back().size() + extend);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                Segment segment;
                segment.reserve(segment_capacity(count, previous, growing, held));
                if (value) segment.resize(count, *value);
                else segment.resize(count);
                segments_.push_back(std::move(segment));
                size_ += count;
                progress_beat();   // #2049: zero-filling 16 MiB of fresh pages is slow when the host is paging
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back().size() >= n) {
                size_ -= segments_.back().size();
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().resize(segments_.back().size() - (size_ - n));
            size_ = n;
        }
    }
    void pop_back() { resize(size() - 1); }
    // resize() without the zero fill of what it adds (the fresh pages are not touched here): only for a caller that
    // writes every added byte before anything reads it (STRATA_PARK_ASYNC's background copy)
    void resize_for_overwrite(size_t n) { resize_impl(n, nullptr); }

    // Allocation ranges include the spare capacity in the final segment.
    template<class Fn> bool visit_allocations(Fn fn) const {
        for (size_t i = 0; i < segments_.size(); ++i)
            if (!fn(segments_[i].data(), segments_[i].capacity(), i)) return false;
        return true;
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        if (offset > size() || count > size() - offset) return false;
        if (count) materialize();
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + (at - offset), p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (alias_bytes_ || other.alias_bytes_) {
            if (size() != other.size()) return false;
            uint8_t left[4096], right[4096];
            for (size_t at = 0; at < size();) {
                const size_t n = std::min(sizeof(left), size() - at);
                if (!read(left, at, n) || !other.read(right, at, n) || std::memcmp(left, right, n)) return false;
                at += n;
            }
            return true;
        }
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    // value-initializes only when asked (resize's explicit fill value): resize_for_overwrite leaves the bytes alone
    template<class T> struct DefaultInit : std::allocator<T> {
        template<class U> struct rebind { using other = DefaultInit<U>; };
        DefaultInit() = default;
        template<class U> DefaultInit(const DefaultInit<U>&) noexcept {}
        T* allocate(size_t n) { return static_cast<T*>(conversation_buffer_detail::segment_alloc(n * sizeof(T))); }
        void deallocate(T* p, size_t n) noexcept { conversation_buffer_detail::segment_free(p, n * sizeof(T)); }
        template<class U> void construct(U* p) { ::new ((void*) p) U; }
        template<class U, class... A> void construct(U* p, A&&... a) { ::new ((void*) p) U(std::forward<A>(a)...); }
    };
    using Segment = std::vector<uint8_t, DefaultInit<uint8_t>>;
    void materialize() {
        if (!alias_bytes_) return;
        ConversationBuffer owned;
        owned.resize_for_overwrite(size());
        const ConversationBuffer& source = *this;
        owned.visit(0, owned.size(), [&](uint8_t* p, size_t n, size_t at) { return source.read(p, at, n); });
        *this = std::move(owned);
    }
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held) {
        if (!growing) return count;
        const size_t geometric = std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2));
        return std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size() || count > self.size() - offset) return false;
        if constexpr (std::is_const_v<Self>) {
            while (count && offset < self.alias_bytes_) {
                const size_t chunk = offset / self.alias_chunk_bytes_, in = offset % self.alias_chunk_bytes_;
                const size_t n = std::min(count, self.alias_chunk_bytes_ - in);
                if (!fn(self.aliases_[chunk] + in, n, offset)) return false;
                offset += n;
                count -= n;
            }
        }
        size_t begin = self.alias_bytes_;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + (offset - begin), n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
    std::vector<const uint8_t*> aliases_;
    size_t alias_bytes_ = 0, alias_chunk_bytes_ = 0;
    std::shared_ptr<const KvChunkMap::Prefix> alias_owner_;
};

// The caller has validated non-overlapping CPU ranges and grown `parked` to
// max(active_bytes, parked_bytes).  No allocation or address change occurs.
// `written` becomes true before the first destination byte is changed.
inline bool conversation_buffer_exchange(ConversationBuffer& parked, uint8_t* active,
                                         size_t active_bytes, size_t parked_bytes,
                                         uint8_t* scratch, size_t block_bytes, bool& written) {
    if (!scratch || !block_bytes || (!active && (active_bytes || parked_bytes)) ||
        parked.shared_size() || parked.size() < std::max(active_bytes, parked_bytes)) return false;
    auto copy = [](void* dst, const void* src, size_t bytes) {
        constexpr size_t step = size_t(1) << 20;
        auto* d = static_cast<uint8_t*>(dst);
        const auto* s = static_cast<const uint8_t*>(src);
        for (size_t at = 0; at < bytes;) {
            const size_t n = std::min(step, bytes - at);
            std::memcpy(d + at, s + at, n);
            at += n;
            progress_beat();
        }
    };
    const size_t common = std::min(active_bytes, parked_bytes);
    for (size_t at = 0; at < common;) {
        const size_t n = std::min(block_bytes, common - at);
        copy(scratch, active + at, n);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                copy(active + pos, p, count);
                copy(p, scratch + (pos - at), count);
                return true;
            })) return false;
        at += n;
    }
    const size_t end = std::max(active_bytes, parked_bytes);
    for (size_t at = common; at < end;) {
        const size_t n = std::min(block_bytes, end - at);
        if (!parked.visit(at, n, [&](uint8_t* p, size_t count, size_t pos) {
                written = true;
                if (active_bytes > parked_bytes) copy(p, active + pos, count);
                else copy(active + pos, p, count);
                return true;
            })) return false;
        at += n;
    }
    return true;
}

} // namespace strata::core
