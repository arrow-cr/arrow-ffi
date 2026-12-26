require "arrow-array"

module Arrow
  module CDataInterface
    # Copies the values of `array` into one buffer with offsets of type `offset_type`, the
    # layout of `Utf8` and `Binary` or their large variants.
    private def export_offset_buffers(
      array : Utf8ViewArray | BinaryViewArray,
      offset_type : O.class,
      pool : MemoryPool,
      arr : Pointer(ArrowCABI::ArrowArray),
    ) : {Pointer(Void*), Array(AlignedBuffer)} forall O
      length = array.length
      owned = [] of AlignedBuffer
      offsets_buf = AlignedBuffer.allocate((length.to_i64 + 1) * sizeof(O), pool: pool, zero: false)
      owned << offsets_buf
      total = write_value_offsets(array, offsets_buf.as_ptr(O))

      # Room for writing short values with stores of a fixed width.
      data = AlignedBuffer.allocate(total + StringView::INLINE_MAX_LEN, pool: pool, zero: false)
      owned << data
      copy_values(array, offsets_buf.as_ptr(O), data.data_ptr)

      bufs = alloc_c_array(Pointer(Void), 3)
      if (validity = array.validity) && validity.bit_offset == 0
        bufs[0] = validity.buffer.data_ptr.as(Void*)
      elsif validity
        repacked = repack_bitmap_to_zero_offset(validity)
        owned << repacked
        bufs[0] = repacked.data_ptr.as(Void*)
      end
      bufs[1] = offsets_buf.data_ptr.as(Void*)
      bufs[2] = data.data_ptr.as(Void*)
      arr.value.n_buffers = 3_i64
      arr.value.buffers = bufs
      {bufs, owned}
    rescue ex
      owned.try(&.each(&.release))
      AlignedLibC.free(bufs.as(Void*)) if bufs
      raise ex
    ensure
      Arrow.keep_alive(offsets_buf, data, array, repacked)
    end

    # Writes where the values begin and end once they follow each other. Null rows have
    # none. Returns the number of bytes of all of them.
    private def write_value_offsets(array : Utf8ViewArray | BinaryViewArray, offsets : Pointer(O)) : Int64 forall O
      views = array.views_ptr
      nulls = array.null_count == 0 ? nil : array.validity
      total = 0_i64
      offsets[0] = O.zero
      array.length.times do |row|
        unless nulls && nulls.null?(row)
          size = views[row].length
          raise ValidationError.new("View at row #{row} has negative length #{size}") if size < 0
          total &+= size
          if total > O::MAX
            raise OverflowError.new("More than #{O::MAX} bytes of values do not fit the offsets of one array; export them with StringLayout::LargeOffsets")
          end
        end
        offsets[row &+ 1] = O.new!(total)
      end
      total
    ensure
      Arrow.keep_alive(array)
    end

    private def copy_values(array : Utf8ViewArray | BinaryViewArray, offsets : Pointer(O), target : Pointer(UInt8)) : Nil forall O
      views = array.views_ptr
      buffers = array.data_buffers
      array.length.times do |row|
        size = offsets[row &+ 1] &- offsets[row]
        next if size == 0
        to = target + offsets[row]
        if size <= StringView::INLINE_MAX_LEN
          to.copy_from((views + row).as(Pointer(UInt8)) + 4, StringView::INLINE_MAX_LEN)
        else
          view = views[row]
          buffer = buffers[view.buffer_index]? if view.buffer_index >= 0
          if buffer.nil? || view.buffer_offset < 0 || view.buffer_offset.to_i64 + size > buffer.byte_length
            raise ValidationError.new("View at row #{row} points outside its data buffers")
          end
          to.copy_from(buffer.data_ptr + view.buffer_offset, size)
        end
      end
    ensure
      Arrow.keep_alive(array)
    end
  end
end
