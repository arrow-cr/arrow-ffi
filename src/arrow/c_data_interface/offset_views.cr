require "arrow-array"
require "./foreign_memory"

module Arrow
  module CDataInterface
    # Bits of a view kept for each length up to 12, as its two 64-bit words: length
    # and first 4 bytes, then the other 8. Longer values use slot 13, which keeps
    # only the first word.
    private VIEW_MASKS = begin
      masks = StaticArray(UInt64, 28).new(UInt64::MAX)
      13.times do |length|
        head = Math.min(length, 4)
        tail = length - head
        masks[length * 2] = head == 4 ? UInt64::MAX : (1_u64 << (32 + head * 8)) - 1
        masks[length * 2 + 1] = tail == 8 ? UInt64::MAX : (1_u64 << (tail * 8)) - 1
      end
      masks[13 * 2 + 1] = 0_u64
      masks
    end

    # Builds the 16-byte views of a string or binary column that arrived as offsets
    # (`Int32`, or `Int64` for the large types) and contiguous data.
    # :nodoc:
    struct OffsetViews(O)
      # Rows handled at a time; those with only long values take a shorter path.
      private CHUNK = 512

      private LONG_SLOT = 13_i64

      @end : Int64

      # `length` must be positive.
      def initialize(
        @offsets : Pointer(O),
        @data : Pointer(UInt8),
        @length : Int32,
        @validity : ValidityBitmap?,
        @views : Pointer(StringView),
      )
        @end = @offsets[@length].to_i64
      end

      # Fills the views and returns the data buffers they refer to, which the caller
      # must release. Raises `SchemaError` for offsets that decrease or are negative.
      def build(source : ImportSource) : Array(AlignedBuffer)
        buffers = [] of AlignedBuffer
        validate_offsets
        if @data.null?
          reject_missing_data
          @views.clear(@length)
          return buffers
        end

        begin
          row = 0
          while row < @length
            window = @offsets[row].to_i64
            stop = window_end(row, window)
            if stop == row
              unless null?(row)
                raise SchemaError.new("Arrow string/binary element length #{@offsets[row + 1].to_i64 - window} exceeds Int32::MAX at index #{row}")
              end
              @views[row] = StringView.new
              row += 1
              next
            end
            if fill(row, stop, window, buffers.size)
              buffers << source.buffer(@data + window, @offsets[stop].to_i64 - window, 1)
            end
            row = stop
          end
          buffers
        rescue ex
          buffers.each(&.release)
          raise ex
        end
      end

      private def null?(row : Int32) : Bool
        @validity.try(&.null?(row)) || false
      end

      private def validate_offsets : Nil
        decreasing = O.zero
        i = 0_i64
        while i < @length
          decreasing |= @offsets[i] > @offsets[i &+ 1] ? O.new(1) : O.zero
          i &+= 1
        end
        return if decreasing == 0 && @offsets[0] >= 0
        row = (0...@length).find { |index| @offsets[index] < 0 || @offsets[index] > @offsets[index + 1] } || 0
        raise SchemaError.new("Invalid Arrow string/binary offsets [#{@offsets[row]}, #{@offsets[row + 1]}) at index #{row}")
      end

      private def reject_missing_data : Nil
        @length.times do |row|
          if @offsets[row] != @offsets[row + 1] && !null?(row)
            raise SchemaError.new("Arrow variable-width array missing data buffer for non-empty element")
          end
        end
      end

      # View offsets are 32-bit. Returns the row after the last one that ends within
      # 2 GiB of `window`.
      private def window_end(row : Int32, window : Int64) : Int32
        return @length if @end - window <= Int32::MAX
        found = ((row + 1)..@length).bsearch { |index| @offsets[index].to_i64 - window > Int32::MAX }
        (found || @length + 1) - 1
      end

      # Fills rows `start...stop` and returns whether any refers to data buffer `index`,
      # which starts at `window`.
      private def fill(start : Int32, stop : Int32, window : Int64, index : Int32) : Bool
        fast = stop
        while fast > start && @offsets[fast &- 1].to_i64 + 12 > @end
          fast &-= 1
        end
        outlined = false
        while start < stop
          chunk_end = Math.min(start &+ CHUNK, stop)
          shortest, longest = lengths(start, chunk_end)
          outlined ||= longest > StringView::INLINE_MAX_LEN
          if shortest > StringView::INLINE_MAX_LEN
            fill_long(start, chunk_end, window, index)
          else
            middle = fast.clamp(start, chunk_end)
            if longest > StringView::INLINE_MAX_LEN
              fill_loading_ahead(start, middle, window, index, mixed: true)
            else
              fill_loading_ahead(start, middle, window, index, mixed: false)
            end
            fill_one_by_one(middle, chunk_end, window, index)
          end
          start = chunk_end
        end
        outlined
      end

      private def lengths(start : Int32, stop : Int32) : {O, O}
        shortest = O::MAX
        longest = O.zero
        offsets = @offsets + start
        count = (stop &- start).to_u64!
        i = 0_u64
        while i < count
          length = offsets[i &+ 1] &- offsets[i]
          shortest = length < shortest ? length : shortest
          longest = length > longest ? length : longest
          i &+= 1
        end
        {shortest, longest}
      end

      private def validity_bits : Pointer(UInt8)
        @validity.try(&.buffer.data_ptr) || Pointer(UInt8).null
      end

      # All ones when row `i` is valid, else zero.
      @[AlwaysInline]
      private def valid_mask(bits : Pointer(UInt8), i : Int64) : UInt64
        return UInt64::MAX if bits.null?
        0_u64 &- ((bits[i >> 3] >> (i & 7)) & 1_u8).to_u64!
      end

      # Second word of the view of a long value.
      @[AlwaysInline]
      private def location(offset : Int64, index : Int32) : UInt64
        (offset.to_u64! << 32) | index.to_u32!
      end

      # Fills rows `start...stop`, all longer than fits inline.
      private def fill_long(start : Int32, stop : Int32, window : Int64, index : Int32) : Nil
        bits = validity_bits
        views = @views.as(Pointer(UInt64))
        i = start.to_i64
        while i < stop
          from = @offsets[i].to_i64!
          length = @offsets[i &+ 1].to_i64! &- from
          prefix = uninitialized UInt32
          Intrinsics.memcpy(pointerof(prefix).as(Void*), (@data + from).as(Void*), 4_u64, false)
          valid = valid_mask(bits, i)
          views[i &* 2] = (length.to_u64! | (prefix.to_u64! << 32)) & valid
          views[i &* 2 &+ 1] = location(from &- window, index) & valid
          i &+= 1
        end
      end

      # Fills rows `start...stop` without branches on their length, which may pass what
      # fits inline only if `mixed`. Loads 12 bytes for each.
      @[AlwaysInline]
      private def fill_loading_ahead(start : Int32, stop : Int32, window : Int64, index : Int32, *, mixed : Bool) : Nil
        masks = pointerof(VIEW_MASKS).as(Pointer(UInt64))
        bits = validity_bits
        views = @views.as(Pointer(UInt64))
        i = start.to_i64
        while i < stop
          from = @offsets[i].to_i64!
          length = @offsets[i &+ 1].to_i64! &- from
          low = uninitialized UInt64
          high = uninitialized UInt32
          Intrinsics.memcpy(pointerof(low).as(Void*), (@data + from).as(Void*), 8_u64, false)
          Intrinsics.memcpy(pointerof(high).as(Void*), (@data + from + 8).as(Void*), 4_u64, false)

          long = mixed && length > StringView::INLINE_MAX_LEN
          slot = long ? LONG_SLOT : length
          valid = valid_mask(bits, i)
          views[i &* 2] = (length.to_u64! | (low << 32)) & masks[slot &* 2] & valid
          inline = ((low >> 32) | (high.to_u64! << 32)) & masks[slot &* 2 &+ 1]
          outline = long ? location(from &- window, index) : 0_u64
          views[i &* 2 &+ 1] = (inline | outline) & valid
          i &+= 1
        end
      end

      private def fill_one_by_one(start : Int32, stop : Int32, window : Int64, index : Int32) : Nil
        start.upto(stop - 1) do |row|
          from = @offsets[row].to_i64
          length = (@offsets[row + 1].to_i64 - from).to_i32
          @views[row] = if null?(row)
                          StringView.new
                        elsif length <= StringView::INLINE_MAX_LEN
                          StringView.make_inline_unchecked(@data + from, length)
                        else
                          StringView.make_outline_unchecked(@data + from, length, index, (from - window).to_i32)
                        end
        end
      end
    end
  end
end
